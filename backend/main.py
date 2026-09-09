from __future__ import annotations
import asyncio
import datetime
import json
import os
import uuid
from pathlib import Path
from typing import Dict, List

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from pdf_extractor import PageData, count_pages, extract, is_text_pdf, page_to_png_bytes
from ai_matcher import (
    MatchResult,
    extract_all_keywords,
    match_keywords_in_textbook,
    ocr_page_image,
)
from pdf_highlighter import (
    Tier,
    add_highlights,
    append_pdf_page,
    build_highlight_specs,
    generate_summary_page,
)

app = FastAPI(title="PDF Highlight API")

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

_jobs: Dict[str, dict] = {}

DEFAULT_TIERS = [
    {"min_count": 1, "color": "#FFED33"},
    {"min_count": 3, "color": "#66DD66"},
    {"min_count": 5, "color": "#FF7373"},
]

# 認証・DBなしの暫定コスト上限（ceo/tasks.md 参照）。Render再起動でリセットされる想定。
MAX_PAGES_PER_JOB = int(os.environ.get("MAX_PAGES_PER_JOB", "250"))
DAILY_PAGE_BUDGET = int(os.environ.get("DAILY_PAGE_BUDGET", "600"))
MAX_JOBS_PER_IP_PER_DAY = int(os.environ.get("MAX_JOBS_PER_IP_PER_DAY", "5"))

_usage = {"date": None, "pages_used": 0, "ip_job_counts": {}}


def _check_and_reserve_usage(client_ip: str, page_count: int) -> None:
    today = datetime.date.today().isoformat()
    if _usage["date"] != today:
        _usage["date"] = today
        _usage["pages_used"] = 0
        _usage["ip_job_counts"] = {}

    if _usage["ip_job_counts"].get(client_ip, 0) >= MAX_JOBS_PER_IP_PER_DAY:
        raise HTTPException(status_code=429, detail="本日の利用回数上限に達しました。明日また試してください。")
    if _usage["pages_used"] + page_count > DAILY_PAGE_BUDGET:
        raise HTTPException(status_code=429, detail="本日のサービス全体の利用上限に達しました。明日また試してください。")

    _usage["ip_job_counts"][client_ip] = _usage["ip_job_counts"].get(client_ip, 0) + 1
    _usage["pages_used"] += page_count


def _hex_to_rgb(hex_color: str):
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255)


def _parse_tiers(tiers_json: str) -> List[Tier]:
    raw = json.loads(tiers_json)
    tiers = [Tier(min_count=t["min_count"], color=_hex_to_rgb(t["color"])) for t in raw]
    return sorted(tiers, key=lambda t: t.min_count)


@app.get("/")
def index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.post("/process")
async def start_process(
    request: Request,
    textbook: UploadFile = File(...),
    resumes: List[UploadFile] = File(...),
    tiers: str = Form(default=json.dumps(DEFAULT_TIERS)),
):
    textbook_bytes = await textbook.read()
    if not is_text_pdf(textbook_bytes):
        raise HTTPException(
            status_code=422,
            detail="授業テキストはスキャン PDF のようです。テキスト埋め込み PDF をアップロードしてください。",
        )

    try:
        tier_list = _parse_tiers(tiers)
    except Exception:
        raise HTTPException(status_code=422, detail="ティア設定の形式が正しくありません。")

    resume_bytes_list = [await r.read() for r in resumes]

    total_pages = count_pages(textbook_bytes) + sum(count_pages(rb) for rb in resume_bytes_list)
    if total_pages > MAX_PAGES_PER_JOB:
        raise HTTPException(
            status_code=422,
            detail=f"ページ数が上限（{MAX_PAGES_PER_JOB}ページ）を超えています。教科書・レジュメの合計ページ数を減らしてください。",
        )
    client_ip = request.client.host if request.client else "unknown"
    _check_and_reserve_usage(client_ip, total_pages)

    job_id = str(uuid.uuid4())
    queue: asyncio.Queue = asyncio.Queue()
    _jobs[job_id] = {"queue": queue, "result": None, "error": None}

    asyncio.create_task(_run_pipeline(job_id, textbook_bytes, resume_bytes_list, tier_list))
    return {"job_id": job_id}


async def _extract_resume_text(pdf_bytes: bytes) -> str:
    """
    レジュメのテキストを抽出。
    文字数が少ないページ（手書き・スキャン）はClaude Visionで補完する。
    """
    pages = extract(pdf_bytes)
    texts: List[str] = []
    ocr_tasks = []

    for page in pages:
        if page.needs_ocr:
            # 手書き/スキャンページはVision OCRへ
            try:
                img = page_to_png_bytes(pdf_bytes, page.page - 1)
                ocr_tasks.append((len(texts), img, page.page))
                texts.append("")  # プレースホルダー
            except Exception:
                texts.append(page.text)
        else:
            texts.append(page.text)

    if ocr_tasks:
        ocr_results = await asyncio.gather(
            *[ocr_page_image(img, pnum) for _, img, pnum in ocr_tasks],
            return_exceptions=True,
        )
        for (idx, _, _), result in zip(ocr_tasks, ocr_results):
            if isinstance(result, str):
                texts[idx] = result

    return "\n".join(texts)


async def _run_pipeline(job_id, textbook_bytes, resume_bytes_list, tier_list):
    queue = _jobs[job_id]["queue"]

    async def send(msg):
        await queue.put(msg)

    try:
        await send({"type": "progress", "pct": 5, "message": "テキストと座標を抽出中…"})
        textbook_pages: List[PageData] = extract(textbook_bytes)
        page_words = {p.page: p.words for p in textbook_pages}
        textbook_page_dicts = [{"page": p.page, "text": p.text} for p in textbook_pages]
        total_resumes = len(resume_bytes_list)
        total_pages = len(textbook_page_dicts)

        await send({"type": "progress", "pct": 8,
                    "message": f"レジュメのテキスト抽出中（手書きはOCR）…"})

        # 全レジュメのテキスト抽出（手書きページはVision OCR）
        resume_text_tasks = [_extract_resume_text(rb) for rb in resume_bytes_list]
        resume_texts = list(await asyncio.gather(*resume_text_tasks))

        async def on_kw_progress(completed, total):
            pct = 10 + int(completed / total * 35)
            await send({"type": "progress", "pct": pct,
                        "message": f"キーワード抽出中… ({completed}/{total} レジュメ完了)"})

        async def on_page_progress(completed, total):
            pct = 45 + int(completed / total * 45)
            await send({"type": "progress", "pct": pct,
                        "message": f"マッチング中… ({completed}/{total} ページ完了)"})

        await send({"type": "progress", "pct": 10,
                    "message": f"キーワード抽出中… (0/{total_resumes} レジュメ完了)"})
        keywords_with_sources = await extract_all_keywords(resume_texts, on_progress=on_kw_progress)

        if not keywords_with_sources:
            await send({"type": "error", "message": "レジュメからキーワードを抽出できませんでした。"})
            return

        await send({"type": "progress", "pct": 45,
                    "message": f"マッチング中… (0/{total_pages} ページ完了)"})
        matches: List[MatchResult] = await match_keywords_in_textbook(
            keywords_with_sources, textbook_page_dicts, on_progress=on_page_progress
        )

        await send({"type": "progress", "pct": 92, "message": "PDF にハイライトを追加中…"})
        specs = build_highlight_specs(matches, page_words, tier_list)
        result_pdf = add_highlights(textbook_bytes, specs)

        # サマリーページ生成（未マッチキーワードを抽出）
        matched_keyword_set = {m.keyword for m in matches if m.keyword}
        unmatched = {
            kw: indices
            for kw, indices in keywords_with_sources.items()
            if kw not in matched_keyword_set and len(indices) >= 2
        }
        if unmatched:
            await send({"type": "progress", "pct": 96, "message": "サマリーページを生成中…"})
            summary_pdf = generate_summary_page(unmatched, total_resumes)
            result_pdf = append_pdf_page(result_pdf, summary_pdf)

        _jobs[job_id]["result"] = result_pdf
        await send({"type": "done", "pct": 100, "message": "完了！"})

    except Exception as e:
        _jobs[job_id]["error"] = str(e)
        await send({"type": "error", "message": f"エラーが発生しました: {e}"})
    finally:
        await queue.put(None)


@app.get("/events/{job_id}")
async def events(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail="ジョブが見つかりません。")
    queue = _jobs[job_id]["queue"]

    async def stream():
        while True:
            item = await queue.get()
            if item is None:
                break
            yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.get("/download/{job_id}")
async def download(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="ジョブが見つかりません。")
    if job.get("error"):
        raise HTTPException(status_code=500, detail=job["error"])
    if not job.get("result"):
        raise HTTPException(status_code=202, detail="まだ処理中です。")
    result_pdf = job["result"]
    del _jobs[job_id]
    return Response(
        content=result_pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=highlighted.pdf"},
    )
