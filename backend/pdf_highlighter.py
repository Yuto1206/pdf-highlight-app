from __future__ import annotations
import io
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Set, Tuple

from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    ArrayObject,
    DictionaryObject,
    FloatObject,
    NameObject,
    NumberObject,
)

from pdf_extractor import WordSpan


@dataclass
class HighlightSpec:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    color: Tuple[float, float, float]


@dataclass
class Tier:
    min_count: int                      # この値以上の重複で適用
    color: Tuple[float, float, float]   # RGB 0.0–1.0


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower().replace(" ", "")


def find_word_coords(target: str, words: List[WordSpan]) -> List[WordSpan]:
    hits: List[WordSpan] = []
    for w in words:
        if w.text == target:
            hits.append(w)
    if hits:
        return hits
    for w in words:
        if target in w.text or w.text in target:
            hits.append(w)
    if hits:
        return hits
    norm_target = _normalize(target)
    for w in words:
        if _normalize(w.text) == norm_target or norm_target in _normalize(w.text):
            hits.append(w)
    return hits


def _pick_color(count: int, tiers: List[Tier]) -> Tuple[float, float, float] | None:
    """最も条件の厳しい（min_count が大きい）適合ティアを返す。"""
    for tier in sorted(tiers, key=lambda t: t.min_count, reverse=True):
        if count >= tier.min_count:
            return tier.color
    return None


def build_highlight_specs(
    match_results,
    page_words: Dict[int, List[WordSpan]],
    tiers: List[Tier],
) -> List[HighlightSpec]:
    """
    重複レジュメ数に応じてティアを選択。
    同じ座標への重複ハイライトは1つにまとめる（重なり防止）。
    """
    # 座標 -> 重複したレジュメインデックスの集合
    coord_indices: Dict[Tuple, Set[int]] = defaultdict(set)

    for match in match_results:
        words_on_page = page_words.get(match.page, [])
        found = find_word_coords(match.matched_text, words_on_page)
        for w in found:
            key = (w.page, round(w.x0, 1), round(w.y0, 1), round(w.x1, 1), round(w.y1, 1))
            coord_indices[key].update(match.resume_indices)

    specs: List[HighlightSpec] = []
    for (page, x0, y0, x1, y1), indices in coord_indices.items():
        color = _pick_color(len(indices), tiers)
        if color is None:
            continue
        specs.append(HighlightSpec(page=page, x0=x0, y0=y0, x1=x1, y1=y1, color=color))

    return specs


def _make_highlight_annotation(
    x0: float, y0: float, x1: float, y1: float,
    color: Tuple[float, float, float],
    page_height: float,
) -> DictionaryObject:
    pdf_y0 = page_height - y1
    pdf_y1 = page_height - y0
    r, g, b = color
    annot = DictionaryObject()
    annot[NameObject("/Type")] = NameObject("/Annot")
    annot[NameObject("/Subtype")] = NameObject("/Highlight")
    annot[NameObject("/Rect")] = ArrayObject(
        [FloatObject(x0), FloatObject(pdf_y0), FloatObject(x1), FloatObject(pdf_y1)]
    )
    annot[NameObject("/QuadPoints")] = ArrayObject([
        FloatObject(x0), FloatObject(pdf_y1),
        FloatObject(x1), FloatObject(pdf_y1),
        FloatObject(x0), FloatObject(pdf_y0),
        FloatObject(x1), FloatObject(pdf_y0),
    ])
    annot[NameObject("/C")] = ArrayObject([FloatObject(r), FloatObject(g), FloatObject(b)])
    annot[NameObject("/F")] = NumberObject(4)
    return annot


def generate_summary_page(
    unmatched_keywords: Dict[str, List[int]],
    total_resumes: int,
) -> bytes:
    """
    レジュメにあるがテキストに未掲載の重要語をまとめたPDFページを生成。
    出現レジュメ数の多い順に並べる。
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from reportlab.lib import colors

    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiKakuGo-W5"))

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=20*mm, rightMargin=20*mm,
                            topMargin=20*mm, bottomMargin=20*mm)

    title_style = ParagraphStyle(
        "title", fontName="HeiseiKakuGo-W5", fontSize=15, leading=22,
        spaceAfter=6,
    )
    sub_style = ParagraphStyle(
        "sub", fontName="HeiseiKakuGo-W5", fontSize=9, leading=13,
        textColor=colors.HexColor("#5a6a7e"), spaceAfter=14,
    )
    body_style = ParagraphStyle(
        "body", fontName="HeiseiKakuGo-W5", fontSize=10, leading=15,
    )

    sorted_kws = sorted(unmatched_keywords.items(), key=lambda x: len(x[1]), reverse=True)

    table_data = [["キーワード", "出現レジュメ数", "重要度"]]
    for kw, indices in sorted_kws:
        count = len(indices)
        bar = "★" * min(count, 5)
        table_data.append([kw, f"{count} / {total_resumes}", bar])

    table = Table(table_data, colWidths=[90*mm, 35*mm, 35*mm])
    table.setStyle(TableStyle([
        ("FONTNAME",    (0, 0), (-1, -1), "HeiseiKakuGo-W5"),
        ("FONTSIZE",    (0, 0), (-1,  0), 10),
        ("FONTSIZE",    (0, 1), (-1, -1),  9),
        ("BACKGROUND",  (0, 0), (-1,  0), colors.HexColor("#1251A3")),
        ("TEXTCOLOR",   (0, 0), (-1,  0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f4fa")]),
        ("GRID",        (0, 0), (-1, -1), 0.5, colors.HexColor("#dde3ee")),
        ("TOPPADDING",  (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("ALIGN",       (1, 0), (2, -1), "CENTER"),
    ]))

    story = [
        Paragraph("📋 レジュメのみに存在する重要語リスト", title_style),
        Paragraph(
            f"以下は {total_resumes} 件のレジュメに登場したが、授業テキストでは"
            "マッチが検出されなかったキーワードです。優先的に復習することをお勧めします。",
            sub_style,
        ),
        table,
    ]
    doc.build(story)
    return buf.getvalue()


def append_pdf_page(base_pdf_bytes: bytes, extra_pdf_bytes: bytes) -> bytes:
    """base PDFの末尾にextra PDFの全ページを追加する。"""
    writer = PdfWriter()
    writer.append(PdfReader(io.BytesIO(base_pdf_bytes)))
    writer.append(PdfReader(io.BytesIO(extra_pdf_bytes)))
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def add_highlights(src_pdf_bytes: bytes, specs: List[HighlightSpec]) -> bytes:
    reader = PdfReader(io.BytesIO(src_pdf_bytes))
    writer = PdfWriter()
    writer.append(reader)

    by_page: Dict[int, List[HighlightSpec]] = defaultdict(list)
    for spec in specs:
        by_page[spec.page].append(spec)

    for page_num, page_specs in by_page.items():
        idx = page_num - 1
        if idx < 0 or idx >= len(writer.pages):
            continue
        page = writer.pages[idx]
        mediabox = page.mediabox
        page_height = float(mediabox.top) - float(mediabox.bottom)

        annots = []
        for spec in page_specs:
            annot = _make_highlight_annotation(
                spec.x0, spec.y0, spec.x1, spec.y1, spec.color, page_height
            )
            annots.append(writer._add_object(annot))

        if annots:
            if "/Annots" in page:
                existing = page["/Annots"]
                if hasattr(existing, "get_object"):
                    existing = existing.get_object()
                existing.extend(annots)
            else:
                page[NameObject("/Annots")] = ArrayObject(annots)

    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()
