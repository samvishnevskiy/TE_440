"""
One-time OCR extraction of the image-based Illini Success PDF using the Gemini API.
Saves extracted text to data/uiuc/illini_success_report_24-25.txt for fast backend loading.

Usage:  python scripts/extract_pdf_text.py
Requires GEMINI_API_KEY in .env
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT / "data" / "uiuc" / "illini_success_report_24-25.pdf"
OUT_PATH = ROOT / "data" / "uiuc" / "illini_success_report_24-25.txt"

PROMPT = """You are reading pages of the UIUC (University of Illinois Urbana-Champaign) Illini Success Annual Report 2024-25.

Please extract ALL text visible on these pages as accurately as possible.
- Preserve numbers, percentages, salary figures, college names, and major names exactly.
- For tables and data grids, use a simple text-table format with | separators.
- Include headers, section titles, and callout statistics.
- Output only the extracted text — no commentary, no preamble.
"""


def upload_and_extract() -> str:
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set in .env")

    client = genai.Client(api_key=api_key)
    pdf_bytes = PDF_PATH.read_bytes()
    print(f"PDF size: {len(pdf_bytes):,} bytes, uploading to Gemini Files API...", flush=True)

    # Upload via Files API (supports up to 2 GB; free tier has 20 file storage limit)
    file_obj = client.files.upload(
        file=PDF_PATH,
        config=types.UploadFileConfig(
            mime_type="application/pdf",
            display_name="illini_success_24-25",
        ),
    )
    print(f"Uploaded: {file_obj.name}, state: {file_obj.state}", flush=True)

    # Wait until file is processed (ACTIVE)
    for _ in range(20):
        file_obj = client.files.get(name=file_obj.name)
        if str(file_obj.state).upper() in {"ACTIVE", "FILE_STATE_ACTIVE", "2"}:
            print("File is ACTIVE.", flush=True)
            break
        print(f"  File state: {file_obj.state} — waiting...", flush=True)
        time.sleep(3)

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part.from_uri(file_uri=file_obj.uri, mime_type="application/pdf"),
                    types.Part.from_text(text=PROMPT),
                ],
            )
        ],
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=16000,
        ),
    )
    text = response.text or ""
    print(f"Extracted {len(text):,} characters.", flush=True)

    # Clean up the uploaded file to free storage quota
    try:
        client.files.delete(name=file_obj.name)
        print("Remote file deleted.", flush=True)
    except Exception as e:
        print(f"Note: could not delete remote file: {e}", flush=True)

    return text


if __name__ == "__main__":
    extracted = upload_and_extract()
    OUT_PATH.write_text(extracted, encoding="utf-8")
    print(f"Saved to: {OUT_PATH}", flush=True)
    print("--- Preview (first 2000 chars) ---")
    print(extracted[:2000])
