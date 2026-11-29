"""
scripts/ocr_to_r2.py — Hybrid Unicode + Gemini 2.5 Flash-Lite Vision OCR to Cloudflare R2
=========================================================================================
Generates canonical R2 page JSON (`{"pages": [{"page": 1, "text": "..."}]}`) at
`texts/text_<id>.json` using:
  1) Free PyMuPDF Unicode extraction (when >= 80 Arabic/Urdu letters and no garbled CIDs)
  2) Gemini 2.5 Flash-Lite OCR (145 DPI grayscale JPEG, automatic fallback to gemini-2.5-flash on 404)

Examples:
  python scripts/ocr_to_r2.py --books 19900 --page 10 --no-upload
  python scripts/ocr_to_r2.py --books 19900 19852 19854 --max-pages 35
"""

import argparse
import base64
import json
import os
import re
import sys
import tempfile
import time
import unicodedata
from pathlib import Path
from urllib.parse import urlparse

import boto3
import fitz  # PyMuPDF
import requests
from botocore.config import Config as BotoConfig

DEFAULT_BOOKS = [19900, 19852, 19854]
MAX_PAGES_PER_BOOK = 35
GEMINI_DELAY_SEC = 4.0
METADATA_CANDIDATES = [
    Path("public/books_metadata.json"),
    Path("books_metadata_updated.json"),
    Path("books_metadata.json"),
]
CACHE_DIR = Path("scripts/.ocr_cache")

WATERMARK_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|\bbesturdubooks(?:\.wordpress)?\.(?:com|net|org)?\b|"
    r"\bwordpress\.com\b|\barchive\.org\b|\bpdfbooksfree\.pk\b|\bkitabosunnat\.com\b)",
    re.IGNORECASE,
)
ARABIC_URDU_LETTER_RE = re.compile(
    r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]"
)

OCR_PROMPT = (
    "You are an expert classical Arabic and Urdu Nastaliq book transcriber. "
    "Transcribe ALL Arabic and Urdu body text visible on this book page accurately in reading order. "
    "Rules:\n"
    "- Return plain UTF-8 text ONLY (no markdown code fences, no commentary, no translations).\n"
    "- Keep classical Arabic diacritics if clearly printed; preserve natural paragraph breaks.\n"
    "- Ignore decorative borders, scanning stamps, website URLs, and library watermarks."
)


def load_env(env_path: Path = Path(".env")) -> dict[str, str]:
    values: dict[str, str] = {}
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\s*(?:export\s+)?([A-Z0-9_]+)\s*=\s*(.*)\s*$", line)
            if not m:
                continue
            key = m.group(1)
            val = m.group(2).strip().strip('"').strip("'")
            if val:
                values[key] = val
    for k, v in os.environ.items():
        if v:
            values[k] = v.strip()
    try:
        from google.colab import userdata  # type: ignore

        for name in (
            "GEMINI_API_KEY",
            "VITE_GEMINI_API_KEY",
            "R2_ACCOUNT_ID",
            "CLOUDFLARE_ACCOUNT_ID",
            "R2_ACCESS_KEY_ID",
            "CLOUDFLARE_ACCESS_KEY_ID",
            "R2_SECRET_ACCESS_KEY",
            "CLOUDFLARE_SECRET_ACCESS_KEY",
            "R2_BUCKET_NAME",
            "CLOUDFLARE_BUCKET_NAME",
        ):
            if name not in values:
                try:
                    val = userdata.get(name)
                    if val:
                        values[name] = str(val).strip()
                except Exception:
                    pass
    except ImportError:
        pass
    return values


def require_config(env: dict[str, str]) -> dict[str, str]:
    gemini_key = env.get("GEMINI_API_KEY") or env.get("VITE_GEMINI_API_KEY") or ""
    account_id = env.get("R2_ACCOUNT_ID") or env.get("CLOUDFLARE_ACCOUNT_ID") or ""
    access_key = env.get("R2_ACCESS_KEY_ID") or env.get("CLOUDFLARE_ACCESS_KEY_ID") or ""
    secret_key = env.get("R2_SECRET_ACCESS_KEY") or env.get("CLOUDFLARE_SECRET_ACCESS_KEY") or ""
    bucket = env.get("R2_BUCKET_NAME") or env.get("CLOUDFLARE_BUCKET_NAME") or "books-pdfs"

    missing = []
    if not gemini_key:
        missing.append("GEMINI_API_KEY")
    if not account_id:
        missing.append("R2_ACCOUNT_ID / CLOUDFLARE_ACCOUNT_ID")
    if not access_key:
        missing.append("R2_ACCESS_KEY_ID / CLOUDFLARE_ACCESS_KEY_ID")
    if not secret_key:
        missing.append("R2_SECRET_ACCESS_KEY / CLOUDFLARE_SECRET_ACCESS_KEY")
    if not bucket:
        missing.append("R2_BUCKET_NAME / CLOUDFLARE_BUCKET_NAME")

    if missing:
        raise RuntimeError(f"Missing required .env variables: {', '.join(missing)}")

    return {
        "gemini_key": gemini_key,
        "account_id": account_id,
        "access_key": access_key,
        "secret_key": secret_key,
        "bucket": bucket,
    }


def make_r2_client(cfg: dict[str, str]):
    return boto3.client(
        "s3",
        endpoint_url=f"https://{cfg['account_id']}.r2.cloudflarestorage.com",
        aws_access_key_id=cfg["access_key"],
        aws_secret_access_key=cfg["secret_key"],
        region_name="auto",
        config=BotoConfig(max_pool_connections=8),
    )


def list_r2_pdfs(s3, bucket: str) -> list[str]:
    keys: list[str] = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix="pdfs/"):
        for obj in page.get("Contents", []):
            key = obj.get("Key", "")
            if key.lower().endswith(".pdf"):
                keys.append(key)
    return keys


def find_r2_key_for_book(book: dict, r2_keys: list[str]) -> str | None:
    bid = str(book.get("id", "")).strip()
    key_set = set(r2_keys)

    # 1. Exact pdf_url pointing to R2
    pdf_url = (book.get("pdf_url") or "").split("#")[0].strip()
    if "r2.dev/" in pdf_url.lower() or "r2.cloudflarestorage" in pdf_url.lower():
        path = urlparse(pdf_url).path.lstrip("/")
        if path in key_set:
            return path

    # 2. Canonical ID keys in R2
    for candidate in (f"pdfs/book_{bid}.pdf", f"pdfs/{bid}.pdf", f"pdfs/book_{bid}_v0.pdf"):
        if candidate in key_set:
            return candidate

    # 3. Normalized ASCII title token match in R2 pdfs/
    title_l = (book.get("title") or "").lower()
    is_sharah_book = any(w in title_l for w in ("sharh", "sharah", "tarjama", "talkhees", "qout", "khulasa"))
    tokens = [
        t
        for t in re.findall(r"[a-z0-9]{3,}", title_l)
        if t not in {"urdu", "sharh", "sharah", "kitab", "book", "books", "pdf", "vol", "part"}
    ]
    if len(tokens) >= 2:
        best_key = None
        best_hits = 0
        for k in r2_keys:
            kl = k.lower()
            if not is_sharah_book and any(w in kl for w in ("sharh", "sharah", "talkhees", "qout", "tarjama")):
                continue
            hits = sum(1 for tok in tokens if tok in kl)
            if hits >= len(tokens) and hits > best_hits:
                best_hits = hits
                best_key = k
        if best_key:
            return best_key

    return None


def download_pdf_to_temp(book: dict, s3, bucket: str, r2_keys: list[str]) -> tuple[str, str]:
    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    tmp_path = tmp.name
    tmp.close()

    try:
        r2_key = find_r2_key_for_book(book, r2_keys)
        if r2_key:
            s3.download_file(bucket, r2_key, tmp_path)
            with open(tmp_path, "rb") as f:
                head = f.read(64)
            if b"%PDF-" in head:
                return tmp_path, f"r2://{r2_key}"

        raw_url = (book.get("pdf_url") or "").split("#")[0].strip()
        if not raw_url or "mediafire.com" in raw_url.lower():
            raise RuntimeError("No downloadable non-MediaFire pdf_url found and book not matched in R2")
        if raw_url.startswith("http://"):
            raw_url = "https://" + raw_url[7:]

        res = requests.get(
            raw_url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SmartEMadarsaOCR/1.0"},
            timeout=(20, 180),
            allow_redirects=True,
        )
        if not res.ok:
            raise RuntimeError(f"HTTP {res.status_code} downloading {raw_url}")
        if b"%PDF-" not in res.content[:64]:
            raise RuntimeError(f"Downloaded payload is not a valid PDF ({len(res.content)} bytes) from {raw_url}")
        with open(tmp_path, "wb") as f:
            f.write(res.content)
        return tmp_path, raw_url
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def clean_extracted_text(raw: str) -> str:
    if not raw:
        return ""
    norm = unicodedata.normalize("NFKC", raw)
    cleaned_lines = []
    for line in norm.splitlines():
        s = WATERMARK_RE.sub("", line).strip()
        if s:
            cleaned_lines.append(s)
    return "\n".join(cleaned_lines).strip()


def is_usable_unicode(text: str) -> bool:
    if not text or "(cid:" in text.lower() or "\ufffd" in text:
        return False
    return len(ARABIC_URDU_LETTER_RE.findall(text)) >= 80


def render_page_gray_jpeg(page: fitz.Page, dpi: int = 145, quality: int = 78) -> bytes:
    scale = dpi / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csGRAY, alpha=False)
    return pix.tobytes("jpeg", jpg_quality=quality)


def call_gemini_ocr(jpeg_bytes: bytes, api_key: str) -> str:
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": OCR_PROMPT},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 4096,
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }

    models = ["gemini-2.5-flash-lite", "gemini-2.5-flash"]
    last_err = None
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        for attempt in range(4):
            try:
                res = requests.post(url, json=payload, timeout=90)
                if res.status_code == 404:
                    last_err = f"{model} HTTP 404"
                    break
                if res.status_code in (429, 500, 503):
                    wait_s = 4.0 * (2**attempt)
                    print(f"   ⚠️ {model} HTTP {res.status_code} — retrying in {wait_s:.0f}s...")
                    time.sleep(wait_s)
                    continue
                if not res.ok:
                    msg = res.text[:220].replace("\n", " ")
                    raise RuntimeError(f"{model} HTTP {res.status_code}: {msg}")

                data = res.json()
                parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                raw_txt = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
                raw_txt = re.sub(r"^```(?:text|txt|markdown)?\s*|\s*```$", "", raw_txt, flags=re.IGNORECASE).strip()
                return clean_extracted_text(raw_txt)
            except requests.RequestException as exc:
                last_err = str(exc)
                time.sleep(4.0 * (2**attempt))

    raise RuntimeError(f"Gemini OCR failed: {last_err or 'Unknown error'}")


def load_cache(cache_path: Path) -> dict[str, dict]:
    if not cache_path.exists():
        return {}
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("pages_map"), dict):
            return raw["pages_map"]
        if isinstance(raw, dict) and isinstance(raw.get("pages"), list):
            return {
                str(item["page"]): {"text": item.get("text", ""), "source": "cached"}
                for item in raw["pages"]
                if isinstance(item, dict) and "page" in item
            }
    except Exception:
        pass
    return {}


def save_cache(cache_path: Path, pages_map: dict[str, dict]):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = [
        {"page": int(k), "text": pages_map[k]["text"]}
        for k in sorted(pages_map.keys(), key=lambda x: int(x))
    ]
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({"pages_map": pages_map, "pages": ordered}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, cache_path)


def upload_canonical_json(s3, bucket: str, book_id: int, pages_map: dict[str, dict]) -> tuple[str, int, int]:
    pages_list = [
        {"page": int(k), "text": pages_map[k]["text"]}
        for k in sorted(pages_map.keys(), key=lambda x: int(x))
    ]
    payload = json.dumps({"pages": pages_list}, ensure_ascii=False, indent=2).encode("utf-8")
    r2_key = f"texts/text_{book_id}.json"
    s3.put_object(
        Bucket=bucket,
        Key=r2_key,
        Body=payload,
        ContentType="application/json; charset=utf-8",
        CacheControl="public, max-age=86400",
    )
    non_empty = sum(1 for item in pages_list if item["text"].strip())
    return r2_key, len(payload), non_empty


def process_book(
    book: dict,
    cfg: dict[str, str],
    s3,
    r2_keys: list[str],
    max_pages: int | None,
    single_page: int | None,
    no_upload: bool,
):
    bid = int(book["id"])
    title = (book.get("title") or "").strip()
    cache_path = CACHE_DIR / f"text_{bid}.json"
    pages_map = load_cache(cache_path)

    print(f"\n📘 Book #{bid}: {title[:65]}")
    tmp_pdf, source_desc = download_pdf_to_temp(book, s3, cfg["bucket"], r2_keys)
    print(f"   📥 PDF loaded from: {source_desc}")

    try:
        with fitz.open(tmp_pdf) as doc:
            total_pages = doc.page_count
            if single_page is not None:
                if single_page < 1 or single_page > total_pages:
                    raise ValueError(f"Requested page {single_page} out of range (1..{total_pages})")
                target_pages = [single_page]
            else:
                limit = total_pages if (max_pages is None or max_pages <= 0) else min(total_pages, max_pages)
                target_pages = list(range(1, limit + 1))

            gemini_calls = 0
            for idx, page_num in enumerate(target_pages, start=1):
                key = str(page_num)
                if key in pages_map and pages_map[key].get("text", "").strip():
                    print(f"   ⏭️  Page {page_num}/{target_pages[-1]} (cached: {pages_map[key].get('source', 'cache')})")
                    continue

                page = doc.load_page(page_num - 1)
                unicode_txt = clean_extracted_text(page.get_text("text") or "")
                if is_usable_unicode(unicode_txt):
                    pages_map[key] = {"text": unicode_txt, "source": "unicode"}
                    print(f"   ✅ Page {page_num}/{target_pages[-1]} via Free Unicode ({len(unicode_txt)} chars)")
                else:
                    if gemini_calls > 0:
                        time.sleep(GEMINI_DELAY_SEC)
                    jpeg_bytes = render_page_gray_jpeg(page, dpi=145, quality=78)
                    ocr_txt = call_gemini_ocr(jpeg_bytes, cfg["gemini_key"])
                    gemini_calls += 1
                    pages_map[key] = {"text": ocr_txt, "source": "gemini"}
                    print(f"   🤖 Page {page_num}/{target_pages[-1]} via Gemini Vision ({len(ocr_txt)} chars)")

                if idx % 5 == 0:
                    save_cache(cache_path, pages_map)

            save_cache(cache_path, pages_map)

        if single_page is not None:
            sample = pages_map.get(str(single_page), {}).get("text", "")
            print(f"   📝 Page {single_page} preview:\n{sample[:300]}")

        if not no_upload:
            r2_key, byte_len, non_empty = upload_canonical_json(s3, cfg["bucket"], bid, pages_map)
            print(
                f"   ☁️  Uploaded s3://{cfg['bucket']}/{r2_key} | "
                f"{byte_len / 1024:.1f} KB | non-empty pages: {non_empty}/{len(pages_map)}"
            )
    finally:
        if tmp_pdf and os.path.exists(tmp_pdf):
            try:
                os.remove(tmp_pdf)
            except OSError:
                pass


def main():
    parser = argparse.ArgumentParser(description="Hybrid Unicode + Gemini 2.5 Flash-Lite OCR to Cloudflare R2")
    parser.add_argument("--books", nargs="+", type=int, default=DEFAULT_BOOKS, help="Book IDs to process")
    parser.add_argument(
        "--max-pages",
        type=int,
        default=MAX_PAGES_PER_BOOK,
        help="Pages per book (0 or negative = full book)",
    )
    parser.add_argument("--page", type=int, default=None, help="Run only a single page number (e.g. --page 10)")
    parser.add_argument("--no-upload", action="store_true", help="Skip uploading to R2 (for local 1-page dry test)")
    args, _ = parser.parse_known_args()

    meta_path = next((p for p in METADATA_CANDIDATES if p.exists()), None)
    if meta_path is None:
        raise FileNotFoundError(f"Metadata JSON not found in {[str(p) for p in METADATA_CANDIDATES]}")

    env = load_env()
    cfg = require_config(env)
    s3 = make_r2_client(cfg)
    r2_keys = list_r2_pdfs(s3, cfg["bucket"])
    print(f"📦 R2 bucket '{cfg['bucket']}' accessible ({len(r2_keys)} PDFs indexed under pdfs/)")

    books = json.loads(meta_path.read_text(encoding="utf-8"))
    by_id = {int(b["id"]): b for b in books if b.get("id") is not None}

    max_pages = None if (args.max_pages is not None and args.max_pages <= 0) else args.max_pages
    for bid in args.books:
        book = by_id.get(bid)
        if not book:
            print(f"❌ Book ID {bid} not found in {meta_path}")
            continue
        try:
            process_book(book, cfg, s3, r2_keys, max_pages, args.page, args.no_upload)
        except Exception as exc:
            print(f"❌ Book #{bid} failed: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
