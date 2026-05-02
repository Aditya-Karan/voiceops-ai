"""
data_prep/04_scrape_faqs.py — Phase 1 / Step 4

Scrapes the URLs listed in `data_prep/faq_urls.txt` and saves each as a PDF
into `data/faqs/` for ingestion into ChromaDB during Phase 4. We use two
strategies in order of preference:

    1. pdfkit (wraps the wkhtmltopdf system binary). Highest fidelity — the
       resulting PDF is a faithful render of the page including layout.
       Requires: `apt-get install wkhtmltopdf` or `brew install wkhtmltopdf`.

    2. Fallback: requests + BeautifulSoup → strip nav/script/style → save the
       extracted text as a plain `.txt` file. ChromaDB doesn't care about
       the format; PyPDFLoader is replaced by TextLoader in that case in
       Phase 4. We keep the same naming convention so ingest is uniform.

Each saved file is named faq_NN_<slug>.pdf (or .txt). A manifest is written
to data/faqs/manifest.json mapping filename -> source URL + status code.

Run:
    python data_prep/04_scrape_faqs.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
URL_FILE = Path(__file__).resolve().parent / "faq_urls.txt"
OUT_DIR = ROOT / "data" / "faqs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) VoiceOps-AI-DataCollector/1.0 "
    "(+research; contact via GitHub issue)"
)
TIMEOUT_SEC = 20
SLEEP_BETWEEN_REQUESTS = 1.0   # be polite — 1 req/sec


def _read_url_list() -> list[str]:
    if not URL_FILE.exists():
        print(f"[FAIL] URL list not found at {URL_FILE}")
        sys.exit(1)
    urls = []
    for line in URL_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        urls.append(line)
    if not urls:
        print(f"[FAIL] No URLs found in {URL_FILE}")
        sys.exit(1)
    return urls


def _slugify(url: str, max_len: int = 50) -> str:
    parsed = urlparse(url)
    base = (parsed.netloc + parsed.path).replace("/", "_").replace(".", "_")
    base = re.sub(r"[^A-Za-z0-9_-]", "", base)
    return base[:max_len].strip("_") or "page"


def _save_via_pdfkit(url: str, out_path: Path) -> tuple[bool, str]:
    try:
        import pdfkit  # noqa: WPS433
    except ImportError:
        return False, "pdfkit not installed"
    try:
        # Reasonable defaults; pdfkit forwards options to wkhtmltopdf.
        options = {
            "quiet": "",
            "load-error-handling": "ignore",
            "load-media-error-handling": "ignore",
            "no-images": "",
            "disable-javascript": "",
            "user-agent": USER_AGENT,
            "encoding": "UTF-8",
        }
        pdfkit.from_url(url, str(out_path), options=options)
        return True, "pdfkit ok"
    except Exception as e:  # noqa: BLE001
        return False, f"pdfkit failed: {type(e).__name__}: {e}"


def _save_via_text_fallback(url: str, out_path: Path) -> tuple[bool, str]:
    """GET the URL, strip non-content tags, save plain text."""
    try:
        r = requests.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=TIMEOUT_SEC,
            allow_redirects=True,
        )
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}"
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "form"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        text = re.sub(r"\n{3,}", "\n\n", text)
        if len(text) < 200:
            return False, f"extracted text too short ({len(text)} chars)"
        out_path.write_text(text, encoding="utf-8")
        return True, f"text fallback ok ({len(text)} chars)"
    except Exception as e:  # noqa: BLE001
        return False, f"text fallback failed: {type(e).__name__}: {e}"


def main() -> None:
    print("=" * 70)
    print("Phase 1 / Step 4 — scraping FAQ URLs into data/faqs/")
    print("=" * 70)

    urls = _read_url_list()
    print(f"Loaded {len(urls)} URLs from {URL_FILE}")

    manifest: dict[str, dict] = {}
    n_pdf, n_txt, n_fail = 0, 0, 0

    for idx, url in enumerate(urls, start=1):
        slug = _slugify(url)
        prefix = f"faq_{idx:02d}_{slug}"

        pdf_path = OUT_DIR / f"{prefix}.pdf"
        txt_path = OUT_DIR / f"{prefix}.txt"

        if pdf_path.exists() or txt_path.exists():
            print(f"  [{idx:02d}/{len(urls)}] SKIP — already present: {prefix}")
            continue

        print(f"  [{idx:02d}/{len(urls)}] {url}")

        # Attempt 1: PDF render via wkhtmltopdf
        ok, msg = _save_via_pdfkit(url, pdf_path)
        if ok:
            n_pdf += 1
            manifest[pdf_path.name] = {"url": url, "method": "pdfkit", "msg": msg}
            print(f"           -> {pdf_path.name}  ({msg})")
        else:
            # Attempt 2: text fallback
            ok2, msg2 = _save_via_text_fallback(url, txt_path)
            if ok2:
                n_txt += 1
                manifest[txt_path.name] = {"url": url, "method": "text", "msg": msg2}
                print(f"           pdfkit miss ({msg}). -> {txt_path.name}  ({msg2})")
            else:
                n_fail += 1
                manifest[f"FAILED_{idx:02d}"] = {
                    "url": url,
                    "method": "none",
                    "msg": f"{msg} | {msg2}",
                }
                print(f"           FAIL — {msg} | {msg2}")

        time.sleep(SLEEP_BETWEEN_REQUESTS)

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"Done. PDFs: {n_pdf}   TXT fallbacks: {n_txt}   Failures: {n_fail}")
    print(f"Manifest: {OUT_DIR / 'manifest.json'}")
    if n_pdf + n_txt < 15:
        print(
            "WARNING: fewer than 15 documents collected — RAG quality in Phase 4\n"
            "         depends on coverage. Add more URLs to faq_urls.txt and rerun."
        )
    print("Next:  python data_prep/05_combine_and_push.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
