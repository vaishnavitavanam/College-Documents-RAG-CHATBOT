


import re
from pathlib import Path
from pypdf import PdfReader

# Configuration
DOCS_DIR = Path("docs")


def load_pdf(path):
    """Extract text page by page from a PDF."""

    reader = PdfReader(str(path))

    for i, page in enumerate(reader.pages, start=1):

        text = (page.extract_text() or "").strip()

        if text:
            yield i, re.sub(r"\s+", " ", text)


def load_documents():

    pdfs = sorted(DOCS_DIR.glob("*.pdf"))

    if not pdfs:
        raise SystemExit(
            f"No PDFs found in {DOCS_DIR}/. Add some first."
        )

    for pdf in pdfs:

        for page_no, text in load_pdf(pdf):

            print(f"Document: {pdf.name}")
            print(f"Page: {page_no}")
            print(f"Extracted text: {text[:200]}")
            print("-" * 50)


if __name__ == "__main__":
    load_documents()
