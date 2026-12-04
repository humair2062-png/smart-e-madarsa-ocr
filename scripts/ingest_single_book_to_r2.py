import io
import json
import os
import sys
import tempfile
import boto3
import fitz  # PyMuPDF
import pytesseract
import requests
from PIL import Image

R2_PUBLIC_BASE = os.environ.get(
    "R2_PUBLIC_BASE", "https://pub-99997f399a834420a9f9f20722cd9bb9.r2.dev"
).rstrip("/")


def get_r2_client():
    account_id = os.environ["R2_ACCOUNT_ID"]
    return boto3.client(
        "s3",
        endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )


def download_file(url, dest_path, timeout=120):
    with requests.get(url, stream=True, timeout=timeout, headers={"User-Agent": "SmartEMadarsaWorker/1.0"}) as r:
        r.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)


def extract_pdf_text(pdf_path, lang="ara+urd", max_ocr_pages=300):
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    pages_data = []

    # Quick probe first 5 pages to check if PDF already has embedded text
    embedded_chars = 0
    for i in range(min(5, total_pages)):
        embedded_chars += len((doc[i].get_text("text") or "").strip())

    use_embedded = embedded_chars > 200
    print(f"PDF pages: {total_pages} | Embedded text mode: {use_embedded}")

    for idx in range(total_pages):
        page_num = idx + 1
        text = ""
        if use_embedded:
            text = (doc[idx].get_text("text") or "").strip()
        elif page_num <= max_ocr_pages:
            try:
                pix = doc[idx].get_pixmap(dpi=150)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                text = pytesseract.image_to_string(img, lang=lang).strip()
            except Exception as e:
                print(f"OCR error on page {page_num}: {e}")
        pages_data.append({"page": page_num, "text": text})

    doc.close()
    return total_pages, pages_data


def main():
    raw_payload = os.environ.get("INGEST_BOOK_JSON", "").strip()
    if not raw_payload:
        print("No INGEST_BOOK_JSON provided. Exiting.")
        sys.exit(1)

    book = json.loads(raw_payload)
    book_id = str(book["id"])
    pdf_url = book.get("pdf_url")
    cover_url = book.get("cover_url")
    if not pdf_url:
        print("Book missing pdf_url. Exiting.")
        sys.exit(1)

    bucket = os.environ["R2_BUCKET_NAME"]
    s3 = get_r2_client()

    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_local = os.path.join(tmpdir, f"auto_{book_id}.pdf")
        print(f"Downloading PDF for book {book_id}: {pdf_url}")
        download_file(pdf_url, pdf_local)
        size_mb = max(1, round(os.path.getsize(pdf_local) / (1024 * 1024)))

        # 1. Upload PDF to R2
        pdf_key = f"pdfs/auto_{book_id}.pdf"
        print(f"Uploading PDF to R2: {pdf_key} ({size_mb} MB)")
        s3.upload_file(pdf_local, bucket, pdf_key, ExtraArgs={"ContentType": "application/pdf"})
        book["pdf_url"] = f"{R2_PUBLIC_BASE}/{pdf_key}"
        book["size_mb"] = size_mb

        # 2. Upload Cover to R2 (best-effort)
        if cover_url:
            try:
                cover_local = os.path.join(tmpdir, f"auto_{book_id}.jpg")
                download_file(cover_url, cover_local, timeout=30)
                cover_key = f"covers/auto_{book_id}.jpg"
                s3.upload_file(cover_local, bucket, cover_key, ExtraArgs={"ContentType": "image/jpeg"})
                book["cover_url"] = f"{R2_PUBLIC_BASE}/{cover_key}"
            except Exception as e:
                print(f"Cover upload skipped: {e}")

        # 3. Extract Text / OCR and upload texts/text_<id>.json to R2
        lang = "ara+urd" if book.get("language") == "ar" else "urd+ara"
        total_pages, pages_data = extract_pdf_text(pdf_local, lang=lang)
        book["pages"] = total_pages
        text_payload = {
            "id": book["id"],
            "title": book.get("title", ""),
            "pages": pages_data,
        }
        text_key = f"texts/text_{book_id}.json"
        s3.put_object(
            Bucket=bucket,
            Key=text_key,
            Body=json.dumps(text_payload, ensure_ascii=False).encode("utf-8"),
            ContentType="application/json; charset=utf-8",
        )
        book["text_url"] = f"{R2_PUBLIC_BASE}/{text_key}"
        book["has_text"] = True
        print(f"Uploaded extracted text JSON to R2: {text_key}")

        # 4. Update books_metadata.json on R2 (fallback to live site catalog if R2 doesn't have it yet)
        catalog = None
        try:
            obj = s3.get_object(Bucket=bucket, Key="books_metadata.json")
            catalog = json.loads(obj["Body"].read().decode("utf-8"))
        except Exception:
            try:
                live_meta_url = os.environ.get(
                    "LIVE_METADATA_URL",
                    "https://smart-e-madrasa.pakdigitalz.com/books_metadata.json",
                )
                r = requests.get(live_meta_url, timeout=60)
                r.raise_for_status()
                catalog = r.json()
            except Exception:
                if os.path.exists("books_metadata.json"):
                    with open("books_metadata.json", "r", encoding="utf-8") as f:
                        catalog = json.load(f)
                else:
                    catalog = []

        catalog = [
            b
            for b in catalog
            if str(b.get("id")) != book_id
            and (
                not book.get("archive_identifier")
                or b.get("archive_identifier") != book.get("archive_identifier")
            )
        ]
        catalog.insert(0, book)

        s3.put_object(
            Bucket=bucket,
            Key="books_metadata.json",
            Body=json.dumps(catalog, ensure_ascii=False).encode("utf-8"),
            ContentType="application/json; charset=utf-8",
        )
        print(f"Updated R2 books_metadata.json (total books: {len(catalog)})")


if __name__ == "__main__":
    main()
