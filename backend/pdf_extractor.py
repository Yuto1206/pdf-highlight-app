from __future__ import annotations
import io
from dataclasses import dataclass, field
from typing import List

import pdfplumber

OCR_THRESHOLD = 50  # ページのテキスト文字数がこれ未満なら手書き/スキャンとみなす


@dataclass
class WordSpan:
    text: str
    page: int       # 1-indexed
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass
class PageData:
    page: int
    text: str
    words: List[WordSpan] = field(default_factory=list)
    needs_ocr: bool = False   # True = 手書き/スキャンページ


def extract(pdf_bytes: bytes) -> List[PageData]:
    pages: List[PageData] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            raw_words = page.extract_words(
                x_tolerance=3,
                y_tolerance=3,
                keep_blank_chars=False,
                use_text_flow=True,
            )
            words = [
                WordSpan(
                    text=w["text"],
                    page=i,
                    x0=w["x0"],
                    y0=w["top"],
                    x1=w["x1"],
                    y1=w["bottom"],
                )
                for w in raw_words
            ]
            full_text = " ".join(w.text for w in words)
            needs_ocr = len(full_text.replace(" ", "")) < OCR_THRESHOLD
            pages.append(PageData(page=i, text=full_text, words=words, needs_ocr=needs_ocr))
    return pages


def count_pages(pdf_bytes: bytes) -> int:
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        return len(pdf.pages)


def page_to_png_bytes(pdf_bytes: bytes, page_index: int, dpi: int = 150) -> bytes:
    """指定ページをPNG画像に変換（手書きOCR用）。"""
    import fitz
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page = doc[page_index]
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat)
    return pix.tobytes("png")


def is_text_pdf(pdf_bytes: bytes) -> bool:
    """テキスト埋め込みPDFかどうかを判定（最初の5ページで確認）。"""
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages[:5]:
            if page.extract_text():
                return True
    return False
