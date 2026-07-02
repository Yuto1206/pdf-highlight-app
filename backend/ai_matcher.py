from __future__ import annotations
import asyncio
import base64
import json
import os
from dataclasses import dataclass, field
from typing import Callable, Coroutine, Dict, List, Optional

import anthropic

MODEL = "claude-haiku-4-5-20251001"
MAX_CONCURRENT = 10  # 同時API呼び出し数の上限
_async_client: Optional[anthropic.AsyncAnthropic] = None
_semaphore: Optional[asyncio.Semaphore] = None


def _get_client() -> anthropic.AsyncAnthropic:
    global _async_client
    if _async_client is None:
        _async_client = anthropic.AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _async_client


def _get_semaphore() -> asyncio.Semaphore:
    global _semaphore
    if _semaphore is None:
        _semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    return _semaphore


@dataclass
class MatchResult:
    matched_text: str
    page: int
    confidence: float
    resume_indices: List[int] = field(default_factory=list)
    keyword: str = ""


async def _api_call(coro):
    """セマフォで同時API呼び出し数を制限する。"""
    async with _get_semaphore():
        return await coro


async def ocr_page_image(png_bytes: bytes, page_num: int) -> str:
    """
    Claude Visionで手書き・スキャンページのテキストを抽出する。
    穴埋めの空欄も「___」として読み取る。
    """
    b64 = base64.standard_b64encode(png_bytes).decode()
    response = await _api_call(_get_client().messages.create(
        model=MODEL,
        max_tokens=2048,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": b64},
                },
                {
                    "type": "text",
                    "text": (
                        "この医学テキスト/レジュメページの全テキストを抽出してください。\n"
                        "手書き文字も含めて正確に読み取ってください。\n"
                        "穴埋め（___、〔　〕、□など）は「___」として書き起こしてください。\n"
                        "図・表のキャプション、注釈、矢印の注記も含めてください。\n"
                        "テキストのみを返してください（説明不要）。"
                    ),
                },
            ],
        }],
    ))
    return response.content[0].text


async def _extract_keywords_single(resume_text: str, resume_idx: int) -> Dict[str, int]:
    prompt = (
        "以下の医学レジュメから、試験に出る重要な医学用語・概念を抽出してください。\n"
        "・表記揺れ（心筋梗塞・MI・急性冠症候群など）は代表的な用語に統一してください\n"
        "・穴埋め（___）がある場合は、その前後の文脈から何の用語が入るか推定して含めてください\n"
        "・手書きメモや略語も含めて解釈してください\n"
        "JSON配列形式のみで返してください（例：[\"心筋梗塞\", \"不整脈\", \"ST上昇\"]）。\n\n"
        f"レジュメ:\n{resume_text[:8000]}"
    )
    response = await _api_call(_get_client().messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    ))
    text = response.content[0].text.strip()
    start = text.find("[")
    end = text.rfind("]") + 1
    if start == -1 or end == 0:
        return {}
    try:
        keywords = json.loads(text[start:end])
    except json.JSONDecodeError:
        return {}
    return {kw: resume_idx for kw in keywords}


async def extract_all_keywords(
    resume_texts: List[str],
    on_progress: Optional[Callable[[int, int], Coroutine]] = None,
) -> Dict[str, List[int]]:
    total = len(resume_texts)
    completed = 0

    async def run_and_notify(text: str, idx: int) -> Dict[str, int]:
        nonlocal completed
        result = await _extract_keywords_single(text, idx)
        completed += 1
        if on_progress:
            await on_progress(completed, total)
        return result

    tasks = [run_and_notify(text, i) for i, text in enumerate(resume_texts)]
    results = await asyncio.gather(*tasks)

    merged: Dict[str, List[int]] = {}
    for kw_map in results:
        for kw, idx in kw_map.items():
            if kw not in merged:
                merged[kw] = []
            if idx not in merged[kw]:
                merged[kw].append(idx)
    return merged


async def _match_page(
    keywords_with_sources: Dict[str, List[int]],
    page_data: dict,
    confidence_threshold: float,
) -> List[MatchResult]:
    page_num = page_data["page"]
    chunk = page_data["text"][:3000]
    if not chunk.strip():
        return []

    keyword_list = list(keywords_with_sources.keys())
    keyword_str = json.dumps(keyword_list, ensure_ascii=False)

    prompt = (
        "以下のキーワードリストと意味的に一致する語句を、提供された本文テキストから探してください。\n\n"
        "【マッチング方針】\n"
        "・表記揺れ・同義語・略語に対応（例：「MI」=「心筋梗塞」）\n"
        "・穴埋め（___、〔　〕、(　) など）の前後の文脈語句もマッチ対象にする\n"
        "  例：「___ は心拍出量を増加させる」→ キーワード「カテコラミン」にマッチ\n"
        "・キーワードの概念が説明・定義されている文や節も一致と見なす\n"
        "・一部しか一致しない場合（部分一致）も confidence を下げて含める\n\n"
        f"キーワードリスト:\n{keyword_str}\n\n"
        f"本文テキスト（ページ {page_num}）:\n{chunk}\n\n"
        "一致した語句について、以下のJSON配列形式で返してください。\n"
        "一致がない場合は空配列 [] のみを返してください。\n"
        "[\n"
        "  {\"matched_text\": \"実際の本文中の語句\", \"keyword\": \"マッチしたキーワード\", \"confidence\": 0.0〜1.0}\n"
        "]\n"
        "confidence 0.7未満は含めないでください。"
    )

    response = await _api_call(_get_client().messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    ))

    text = response.content[0].text.strip()
    start = text.find("[")
    end = text.rfind("]") + 1
    if start == -1 or end == 0:
        return []

    try:
        matches = json.loads(text[start:end])
    except json.JSONDecodeError:
        return []

    results = []
    for m in matches:
        conf = float(m.get("confidence", 0))
        if conf >= confidence_threshold:
            keyword = m.get("keyword", "")
            results.append(MatchResult(
                matched_text=m["matched_text"],
                page=page_num,
                confidence=conf,
                resume_indices=keywords_with_sources.get(keyword, []),
                keyword=keyword,
            ))
    return results


async def match_keywords_in_textbook(
    keywords_with_sources: Dict[str, List[int]],
    textbook_pages: List[dict],
    confidence_threshold: float = 0.7,
    on_progress: Optional[Callable[[int, int], Coroutine]] = None,
) -> List[MatchResult]:
    total = len(textbook_pages)
    completed = 0

    async def run_and_notify(page_data: dict) -> List[MatchResult]:
        nonlocal completed
        result = await _match_page(keywords_with_sources, page_data, confidence_threshold)
        completed += 1
        if on_progress:
            await on_progress(completed, total)
        return result

    tasks = [run_and_notify(page) for page in textbook_pages]
    page_results = await asyncio.gather(*tasks)
    return [r for page_r in page_results for r in page_r]
