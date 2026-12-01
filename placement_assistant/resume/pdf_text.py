"""Resume text extraction with PyMuPDF."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

MAX_PDF_BYTES = 8 * 1024 * 1024
MAX_PAGES = 6

_LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}
_BULLETS = "•●▪◦‣∙■□➢➤►✓✔–—"


class ResumeExtractionError(ValueError):
    """Raised for unreadable, empty, encrypted or oversized PDFs."""


@dataclass
class ExtractedResume:
    text: str
    pages: int
    warnings: list[str] = field(default_factory=list)


def clean_resume_text(text: str) -> str:
    for k, v in _LIGATURES.items():
        text = text.replace(k, v)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r", "\n").replace("\t", " ").replace(" ", " ")
    # Normalise bullet glyphs to "• " so the parser sees a single bullet style.
    text = re.sub(rf"^[ ]*[{re.escape(_BULLETS)}][ ]*", "• ", text, flags=re.MULTILINE)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate line breaks
    text = re.sub(r"[ ]{2,}", " ", text)
    lines = [ln.strip() for ln in text.split("\n")]
    out: list[str] = []
    for ln in lines:
        if not ln and out and not out[-1]:
            continue
        out.append(ln)
    return "\n".join(out).strip()


def extract_text_from_pdf(data: bytes) -> ExtractedResume:
    if not data:
        raise ResumeExtractionError("The uploaded file is empty.")
    if len(data) > MAX_PDF_BYTES:
        raise ResumeExtractionError("The PDF is larger than 8 MB. Please upload a smaller resume.")
    import pymupdf

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ResumeExtractionError(f"Could not open the PDF: {exc}") from exc
    warnings: list[str] = []
    try:
        if doc.needs_pass:
            raise ResumeExtractionError("The PDF is password-protected. Please upload an unlocked copy.")
        pages = doc.page_count
        if pages > MAX_PAGES:
            warnings.append(f"Only the first {MAX_PAGES} of {pages} pages were read.")
        chunks = []
        for i in range(min(pages, MAX_PAGES)):
            chunks.append(doc[i].get_text("text", sort=True))
    finally:
        doc.close()
    text = clean_resume_text("\n".join(chunks))
    if len(text) < 80:
        raise ResumeExtractionError(
            "Almost no text could be read from this PDF. It may be a scanned image; OCR is out of "
            "scope for the MVP. Export the resume as a text-based PDF or paste the text instead."
        )
    return ExtractedResume(text=text, pages=pages, warnings=warnings)
