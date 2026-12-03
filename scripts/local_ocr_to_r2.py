"""
scripts/local_ocr_to_r2.py — 100% Free Parallel Local OCR (PyMuPDF + Tesseract urd+ara) to Cloudflare R2
========================================================================================================
Zero API keys required! Generates canonical R2 page JSON (`{"pages": [{"page": 1, "text": "..."}]}`)
at `texts/text_<id>.json` using:
  1) Free PyMuPDF Unicode extraction (when >= 80 Arabic/Urdu letters and no garbled CIDs)
  2) Parallel Local Tesseract OCR (`urd+ara`) across CPU cores (default: 4 workers, 150 DPI grayscale PNG)

Features:
  - `--skip-existing` (enabled by default): automatically skips books already in R2 `texts/`
  - `--force`: re-process even if already in R2 `texts/`
  - `--priority`: sorts Dars-e-Nizami, Quran, Tafseer, Hadith, Fiqh books first (enabled by default)
  - `--workers N`: parallel Tesseract subprocesses per book (default: min(6, cpu_count))

Examples:
  python scripts/local_ocr_to_r2.py --limit 100
  python scripts/local_ocr_to_r2.py --books 19852 19854 --force
"""

import argparse
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocr_to_r2 import (
    ARABIC_URDU_LETTER_RE,
    WATERMARK_RE,
    clean_extracted_text,
    find_r2_key_for_book,
    is_usable_unicode,
    list_r2_pdfs,
    load_env,
    make_r2_client,
)

TESSERACT_CANDIDATES = [
    shutil.which("tesseract"),
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    str(Path.home() / "Tesseract-OCR" / "tesseract.exe"),
]

PRIORITY_CATEGORIES = {
    "دورہ حدیث": 1,
    "درجہ سابعہ": 1,
    "درجہ سادسہ": 1,
    "درجہ خامسہ": 1,
    "درجہ رابعہ": 1,
    "درجہ ثالثہ": 1,
    "درجہ ثانیہ": 1,
    "درجہ اولیٰ": 1,
    "قرآن مجید": 2,
    "تفسیر القرآن": 2,
    "احادیث": 2,
    "فقہ و فتاویٰ": 2,
    "عقائد": 3,
    "سیرت و تاریخ": 3,
    "تصوف": 3,
}


def find_tesseract() -> str | None:
    for cand in TESSERACT_CANDIDATES:
        if cand and Path(cand).exists():
            return str(cand)
    return None


def require_r2_config(env: dict[str, str]) -> dict[str, str]:
    account_id = env.get("R2_ACCOUNT_ID") or env.get("CLOUDFLARE_ACCOUNT_ID") or ""
    access_key = env.get("R2_ACCESS_KEY_ID") or env.get("CLOUDFLARE_ACCESS_KEY_ID") or ""
    secret_key = env.get("R2_SECRET_ACCESS_KEY") or env.get("CLOUDFLARE_SECRET_ACCESS_KEY") or ""
    bucket = env.get("R2_BUCKET_NAME") or env.get("CLOUDFLARE_BUCKET_NAME") or "books-pdfs"
    if not all([account_id, access_key, secret_key, bucket]):
        raise RuntimeError("Missing R2 credentials in .env")
    return {
        "account_id": account_id,
        "access_key": access_key,
        "secret_key": secret_key,
        "bucket": bucket,
    }


def list_existing_text_ids(s3, bucket: str) -> set[str]:
    existing = set()
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix="texts/"):
        for obj in page.get("Contents", []):
            m = re.search(r"text_([^/.]+)\.(json|txt)$", obj.get("Key", ""))
            if m:
                existing.add(m.group(1))
    return existing


def ocr_png_bytes(png_bytes: bytes, lang: str) -> str:
    import pytesseract

    img = Image.open(io.BytesIO(png_bytes))
    raw = pytesseract.image_to_string(img, lang=lang)
    lines = [WATERMARK_RE.sub("", ln).strip() for ln in raw.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def process_book(
    book: dict,
    s3,
    bucket: str,
    r2_keys: list[str],
    max_pages: int,
    unicode_only: bool,
    tesseract_cmd: str | None,
    workers: int,
    dpi: int,
    lang: str,
    max_book_pages: int = 500,
    book_timeout: int = 1800,
) -> bool:
    bid = str(book.get("id", "")).strip()
    title = (book.get("title") or "").strip()
    r2_key = find_r2_key_for_book(book, r2_keys)
    if not r2_key:
        print(f"Skipping #{bid} ({title[:40]}): no PDF found in R2", flush=True)
        return False

    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = Path(tmpdir) / f"{bid}.pdf"
        s3.download_file(bucket, r2_key, str(pdf_path))
        doc = fitz.open(pdf_path)
        pages_map: dict[int, str] = {}
        to_ocr: list[tuple[int, bytes]] = []
        unicode_hits = 0
        try:
            if max_book_pages > 0 and len(doc) > max_book_pages:
                print(f"  Skipping #{bid}: {len(doc)} pages > {max_book_pages} fast-pass limit", flush=True)
                return False
            total = min(len(doc), max_pages) if max_pages > 0 else len(doc)
            for idx in range(total):
                p = doc[idx]
                cleaned = clean_extracted_text(p.get_text("text"))
                if is_usable_unicode(cleaned):
                    unicode_hits += 1
                    pages_map[idx + 1] = cleaned
                    continue

                if not unicode_only and tesseract_cmd:
                    pix = p.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
                    to_ocr.append((idx + 1, pix.tobytes("png")))
        finally:
            doc.close()

        ocr_hits = 0
        timed_out = False
        if to_ocr:
            print(f"  OCR'ing {len(to_ocr)}/{total} pages with {workers} workers...", flush=True)
            pool = ThreadPoolExecutor(max_workers=workers)
            try:
                futures = {pool.submit(ocr_png_bytes, png, lang): pnum for pnum, png in to_ocr}
                done_cnt = 0
                for fut in as_completed(futures):
                    if book_timeout > 0 and (time.time() - t0) > book_timeout:
                        timed_out = True
                        print(f"  Timeout ({book_timeout}s) on #{bid} at {done_cnt}/{len(to_ocr)} pages; skipping to next book", flush=True)
                        break
                    pnum = futures[fut]
                    done_cnt += 1
                    try:
                        ocr_txt = fut.result()
                        if len(ARABIC_URDU_LETTER_RE.findall(ocr_txt)) >= 15:
                            ocr_hits += 1
                            pages_map[pnum] = ocr_txt
                    except Exception:
                        pass
                    if done_cnt % 10 == 0 or done_cnt == len(to_ocr):
                        print(f"    ... {done_cnt}/{len(to_ocr)} pages ({time.time() - t0:.0f}s)", flush=True)
            finally:
                pool.shutdown(wait=not timed_out, cancel_futures=timed_out)

        if timed_out:
            return False

        if not pages_map:
            print(f"No extractable text for #{bid} ({title[:40]})", flush=True)
            return False

        pages_out = [{"page": pnum, "text": pages_map[pnum]} for pnum in sorted(pages_map)]
        payload = json.dumps({"pages": pages_out}, ensure_ascii=False).encode("utf-8")
        out_key = f"texts/text_{bid}.json"
        s3.put_object(
            Bucket=bucket,
            Key=out_key,
            Body=payload,
            ContentType="application/json; charset=utf-8",
        )
        elapsed = time.time() - t0
        print(
            f"Uploaded {out_key}: {len(pages_out)}/{total} pages "
            f"(unicode={unicode_hits}, tesseract={ocr_hits}) in {elapsed:.1f}s",
            flush=True,
        )
        return True


def main():
    default_workers = min(6, max(2, os.cpu_count() or 4))
    parser = argparse.ArgumentParser(description="Parallel Free Local OCR (PyMuPDF + Tesseract) to R2")
    parser.add_argument("--books", nargs="*", help="Specific Book IDs to process")
    parser.add_argument("--max-pages", type=int, default=0, help="Max pages per book (0 = all)")
    parser.add_argument("--unicode-only", action="store_true", help="Only extract embedded Unicode PDFs")
    parser.add_argument("--limit", type=int, default=100, help="Max books to process when --books is omitted")
    parser.add_argument("--offset", type=int, default=0, help="Skip first N remaining books (for parallel Colab/PC splits)")
    parser.add_argument("--start-idx", type=int, default=None, help="Fixed start index in full catalog (never shifts)")
    parser.add_argument("--end-idx", type=int, default=None, help="Fixed end index in full catalog (exclusive)")
    parser.add_argument("--workers", type=int, default=default_workers, help=f"Parallel Tesseract workers (default: {default_workers})")
    parser.add_argument("--dpi", type=int, default=150, help="Render DPI for Tesseract (default: 150)")
    parser.add_argument("--lang", default="urd+ara", help="Tesseract languages (default: urd+ara)")
    parser.add_argument("--force", action="store_true", help="Re-process books already in R2 texts/")
    parser.add_argument("--no-priority", action="store_true", help="Keep original metadata order instead of Dars-e-Nizami priority")
    parser.add_argument("--max-book-pages", type=int, default=500, help="Skip books larger than N pages in fast pass (0 = no limit)")
    parser.add_argument("--book-timeout", type=int, default=1800, help="Max seconds per book before skipping (default: 1800)")
    args = parser.parse_args()

    tess = find_tesseract()
    local_tessdata = Path(__file__).resolve().parent / "tessdata"
    if local_tessdata.exists():
        os.environ["TESSDATA_PREFIX"] = str(local_tessdata)
    if tess:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = tess
        print(f"Tesseract: {tess} | workers={args.workers} | dpi={args.dpi} | lang={args.lang}", flush=True)
    elif not args.unicode_only:
        print("Tesseract not installed yet; running in Unicode-only mode.", flush=True)
        args.unicode_only = True

    env = load_env(Path(".env"))
    cfg = require_r2_config(env)
    s3 = make_r2_client(cfg)
    r2_keys = list_r2_pdfs(s3, cfg["bucket"])
    existing_ids = set() if args.force else list_existing_text_ids(s3, cfg["bucket"])
    print(f"R2 PDFs: {len(r2_keys)} | Already OCR'd in texts/: {len(existing_ids)}", flush=True)

    books = json.loads(Path("public/books_metadata.json").read_text(encoding="utf-8"))
    by_id = {str(b.get("id")): b for b in books}

    if args.books:
        targets = [by_id[str(bid)] for bid in args.books if str(bid) in by_id]
    elif args.start_idx is not None or args.end_idx is not None:
        ordered = list(books)
        if not args.no_priority:
            ordered.sort(key=lambda b: (PRIORITY_CATEGORIES.get(b.get("category", ""), 99), float(b.get("size_mb") or 999)))
        s_idx = args.start_idx or 0
        e_idx = args.end_idx if args.end_idx is not None else len(ordered)
        targets = [b for b in ordered[s_idx:e_idx] if str(b.get("id")) not in existing_ids]
    else:
        candidates = [b for b in books if str(b.get("id")) not in existing_ids]
        if not args.no_priority:
            candidates.sort(key=lambda b: (PRIORITY_CATEGORIES.get(b.get("category", ""), 99), float(b.get("size_mb") or 999)))
        targets = candidates[args.offset : args.offset + args.limit]

    print(f"Queued {len(targets)} books for processing...", flush=True)
    ok = 0
    for idx, b in enumerate(targets, 1):
        print(f"[{idx}/{len(targets)}] #{b.get('id')} {(b.get('title') or '')[:45]}", flush=True)
        if process_book(
            b, s3, cfg["bucket"], r2_keys,
            args.max_pages, args.unicode_only, tess,
            args.workers, args.dpi, args.lang,
            args.max_book_pages, args.book_timeout,
        ):
            ok += 1

    print(f"Done: {ok}/{len(targets)} books converted and uploaded to R2 texts/", flush=True)


if __name__ == "__main__":
    main()
