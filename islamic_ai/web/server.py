"""FastAPI local server for the Islamic AI quran.com x Gemini offline web app.

Security & Offline Guarantees:
- 100% offline: serves bundled local fonts (Amiri Quran, Amiri, Noto Nastaliq Urdu) and static UI.
- Read-only authoritative KnowledgeDB (mode=ro + PRAGMA query_only = ON).
- Independent Evidence Integrity Engine runs on every AI answer before marking it verified.
- Defaults to loopback (127.0.0.1); optional --lan binds to 0.0.0.0 for home Wi-Fi phone preview.
"""

from __future__ import annotations

import argparse
import json
import re
import socket
import threading
import time
from pathlib import Path
from typing import Iterator

import psutil
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from islamic_ai.answering.engine import SYSTEM_PROMPT, format_evidence_packet_for_prompt
from islamic_ai.config import AppConfig, BASE_DIR
from islamic_ai.creator import (
    get_creator_message,
    get_greeting_message,
    is_creator_question,
    is_greeting,
)
from islamic_ai.inference.base import GenerationConfig
from islamic_ai.inference.llama_cpp import LlamaCppServerBackend
from islamic_ai.integrity.verifier import EvidenceIntegrityEngine
from islamic_ai.knowledge.database import KnowledgeDB
from islamic_ai.retrieval.engine import HybridRetrievalEngine
from islamic_ai.retrieval.vector_store import FaissVectorStore
from islamic_ai.text.normalize import extract_hadith_references, extract_quran_references

STATIC_DIR = Path(__file__).resolve().parent / "static"
FONTS_DIR = BASE_DIR / "assets" / "fonts"

CFG = AppConfig()
CFG.hardware.context_length = 4096

_LOCK = threading.Lock()
_LLM_BACKEND: LlamaCppServerBackend | None = None
_SELECTED_MODEL: Path | None = None
_USE_NEURAL: bool = True
_VECTOR_STORE: FaissVectorStore | None = None


def _pick_model(explicit: str | None = None, low_ram: bool = False) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    llm_dir = CFG.paths.models_dir / "llm"
    if not llm_dir.exists():
        return None
    models = sorted(llm_dir.glob("*.gguf"))
    if not models:
        return None
    if low_ram:
        for m in models:
            if "8B" in m.name:
                return m
    for m in models:
        if "30B" in m.name or "A3B" in m.name:
            return m
    return models[0]


def _get_vector_store() -> FaissVectorStore | None:
    global _VECTOR_STORE
    if _VECTOR_STORE is not None:
        return _VECTOR_STORE
    full_idx = CFG.paths.indexes_dir / "quran_qwen3_06b_full.faiss"
    full_meta = CFG.paths.indexes_dir / "quran_qwen3_06b_full.meta.json"
    if full_idx.exists() and full_meta.exists():
        _VECTOR_STORE = FaissVectorStore.load(full_idx, full_meta)
    return _VECTOR_STORE


def _is_large_model(model_path: Path | None) -> bool:
    if not model_path or not model_path.exists():
        return False
    return (model_path.stat().st_size / (1024**3)) >= 8.0


def _ensure_llm() -> LlamaCppServerBackend:
    global _LLM_BACKEND
    if _SELECTED_MODEL is None:
        raise RuntimeError("No local GGUF model found in c:\\AI\\models\\llm.")
    if _LLM_BACKEND is None:
        _LLM_BACKEND = LlamaCppServerBackend(
            server_exe=CFG.paths.runtime_dir / "llama-server.exe",
            model_path=_SELECTED_MODEL,
            budget=CFG.hardware,
            host=CFG.llama_server_host,
            port=CFG.llama_server_port,
            extra_args=["--reasoning-budget", "0"],
        )
    _LLM_BACKEND.start(ready_timeout_s=180.0)
    return _LLM_BACKEND


def _unload_llm() -> None:
    global _LLM_BACKEND
    if _LLM_BACKEND is not None:
        _LLM_BACKEND.unload()


def _detect_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


app = FastAPI(title="Islamic AI — Offline Web App", docs_url=None, redoc_url=None)
if FONTS_DIR.exists():
    app.mount("/fonts", StaticFiles(directory=str(FONTS_DIR)), name="fonts")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def api_status() -> dict:
    vm = psutil.virtual_memory()
    with KnowledgeDB(CFG.paths.db_path, read_only=True) as db:
        stats = db.stats()
    return {
        "offline": True,
        "model": _SELECTED_MODEL.name if _SELECTED_MODEL else "none",
        "neural_enabled": _USE_NEURAL,
        "stats": stats,
        "ram_used_gb": round(vm.used / (1024**3), 1),
        "ram_total_gb": round(vm.total / (1024**3), 1),
    }


_DAILY_AYAHS = [
    (2, 255), (2, 286), (2, 152), (2, 153), (2, 186), (3, 103), (3, 139),
    (13, 28), (14, 7), (16, 90), (16, 128), (21, 107), (24, 35), (29, 69),
    (39, 53), (49, 13), (50, 16), (55, 13), (57, 4), (65, 3), (67, 2),
    (93, 3), (94, 5), (94, 6), (103, 2), (112, 1),
]
_DAILY_BUKHARI = ["1", "13", "6018", "6020", "6412", "6502", "5027", "6088", "6307", "6407"]


@app.get("/api/daily")
def api_daily() -> dict:
    """Deterministic daily verified Ayah (EN+UR) and Sahih Hadith — 100% offline, zero LLM."""
    from datetime import date

    day_num = date.today().toordinal()
    surah_no, ayah_no = _DAILY_AYAHS[day_num % len(_DAILY_AYAHS)]
    bukhari_num = _DAILY_BUKHARI[day_num % len(_DAILY_BUKHARI)]

    with KnowledgeDB(CFG.paths.db_path, read_only=True) as db:
        q_row = db.conn.execute(
            """
            SELECT q.surah_no, q.ayah_no, q.surah_name_ar, q.surah_name_en,
                   q.text_uthmani,
                   MAX(CASE WHEN t.language='en' THEN t.text ELSE '' END) AS tr_en,
                   MAX(CASE WHEN t.language='en' THEN t.translator_name ELSE '' END) AS attr_en,
                   MAX(CASE WHEN t.language='ur' THEN t.text ELSE '' END) AS tr_ur,
                   MAX(CASE WHEN t.language='ur' THEN t.translator_name ELSE '' END) AS attr_ur
            FROM quran_ayahs q
            LEFT JOIN quran_translations t ON q.surah_no = t.surah_no AND q.ayah_no = t.ayah_no
            WHERE q.surah_no = ? AND q.ayah_no = ?
            GROUP BY q.surah_no, q.ayah_no
            """,
            (surah_no, ayah_no),
        ).fetchone()
        h_en = db.get_hadith("bukhari", bukhari_num, preferred_lang="en")
        h_ur = db.get_hadith("bukhari", bukhari_num, preferred_lang="ur")

    return {
        "date": date.today().isoformat(),
        "ayah": dict(q_row) if q_row else None,
        "hadith": (
            {
                "citation_id": h_en.citation_id,
                "reference_label": h_en.reference_label,
                "arabic_text": h_en.arabic_text,
                "tr_en": h_en.translation_text,
                "tr_ur": h_ur.translation_text if h_ur else "",
                "gradings": [g.model_dump() for g in h_en.gradings],
            }
            if h_en
            else None
        ),
    }


@app.get("/api/surahs")
def api_surahs() -> list[dict]:
    with KnowledgeDB(CFG.paths.db_path, read_only=True) as db:
        rows = db.conn.execute(
            """
            SELECT surah_no, surah_name_ar, surah_name_en,
                   revelation_type, COUNT(*) AS ayah_count
            FROM quran_ayahs
            GROUP BY surah_no
            ORDER BY surah_no
            """
        ).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/surah/{surah_no}")
def api_surah(surah_no: int) -> dict:
    if not (1 <= surah_no <= 114):
        raise HTTPException(status_code=400, detail="Surah number must be 1..114")
    with KnowledgeDB(CFG.paths.db_path, read_only=True) as db:
        rows = db.conn.execute(
            """
            SELECT q.surah_no, q.ayah_no, q.surah_name_ar, q.surah_name_en,
                   q.text_uthmani, q.juz, q.revelation_type,
                   MAX(CASE WHEN t.language='en' THEN t.text ELSE '' END) AS tr_en,
                   MAX(CASE WHEN t.language='en' THEN t.translator_name ELSE '' END) AS attr_en,
                   MAX(CASE WHEN t.language='ur' THEN t.text ELSE '' END) AS tr_ur,
                   MAX(CASE WHEN t.language='ur' THEN t.translator_name ELSE '' END) AS attr_ur
            FROM quran_ayahs q
            LEFT JOIN quran_translations t ON q.surah_no = t.surah_no AND q.ayah_no = t.ayah_no
            WHERE q.surah_no = ?
            GROUP BY q.surah_no, q.ayah_no
            ORDER BY q.ayah_no
            """,
            (surah_no,),
        ).fetchall()
    if not rows:
        raise HTTPException(status_code=404, detail="Surah not found")
    first = dict(rows[0])
    return {
        "surah_no": surah_no,
        "name_ar": first["surah_name_ar"],
        "name_en": first["surah_name_en"],
        "revelation_type": first["revelation_type"],
        "ayahs": [dict(r) for r in rows],
    }


@app.get("/api/lookup")
def api_lookup(q: str = Query(..., min_length=1), lang: str = Query("en")) -> dict:
    """Instant zero-LLM canonical lookup for Quran references, Hadith references, or keyword search."""
    items: list[dict] = []
    with KnowledgeDB(CFG.paths.db_path, read_only=True) as db:
        for s, a in extract_quran_references(q):
            ay = db.get_quran_ayah(s, a, preferred_lang=lang)
            if ay:
                items.append(ay.model_dump())
                for tf in db.get_tafsir_for_ayah(s, a, preferred_lang=lang)[:1]:
                    items.append(tf.model_dump())
        for coll, num in extract_hadith_references(q):
            hd = db.get_hadith(coll, num, preferred_lang=lang)
            if hd:
                items.append(hd.model_dump())
        if not items:
            for hit in db.search_fts(q, limit=6, preferred_lang=lang):
                items.append(hit.model_dump())
    return {"query": q, "items": items}


@app.get("/api/tafsir/{surah_no}/{ayah_no}")
def api_tafsir(surah_no: int, ayah_no: int, lang: str = Query("en")) -> dict:
    with KnowledgeDB(CFG.paths.db_path, read_only=True) as db:
        items = [t.model_dump() for t in db.get_tafsir_for_ayah(surah_no, ayah_no, preferred_lang=lang)]
    return {"surah_no": surah_no, "ayah_no": ayah_no, "items": items}


class AskRequest(BaseModel):
    query: str
    lang: str = "en"


_DEEP_KEYWORDS = (
    "tafsir", "tafseer", "ibn kathir", "detailed", "in detail", "in depth",
    "compare", "madhhab", "hanafi", "shafi", "maliki", "hanbali", "ikhtilaf",
    "explain fully", "تفسير", "تفسیر", "تفصیل",
)

SIMPLE_QA_SYSTEM_PROMPT = (
    "You are Islamic AI. Give a clear, warm, concise answer (3–5 short sentences) "
    "grounded in the evidence below. Do NOT mention or force-fit any source that isn't directly relevant "
    "to the question. Cite used sources inline like [Q:112:1] or [H:bukhari:1]. "
    "For any Hadith you cite, include its grade and grader in the same sentence. "
    "Reply in the user's language (English, Arabic, or Urdu). No filler, no retyping full Arabic verses."
)


def _classify_intent(query: str) -> str:
    q = query.strip().lower()
    if any(k in q for k in _DEEP_KEYWORDS):
        return "deep"
    return "simple"


@app.post("/api/ask")
def api_ask(req: AskRequest) -> StreamingResponse:
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    def event_stream() -> Iterator[str]:
        t0 = time.perf_counter()

        # 1. Instant zero-lock responses (never blocked by an ongoing LLM run!)
        if is_creator_question(query):
            msg = get_creator_message(req.lang)
            yield _sse("sources", {"language": "en", "sufficient": True, "items": []})
            yield _sse(
                "done",
                {
                    "answer_text": msg,
                    "verification": {
                        "passed": True,
                        "abstained": False,
                        "quran_quotes_checked": 0,
                        "quran_quotes_verified": 0,
                        "hadith_refs_checked": 0,
                        "hadith_gradings_preserved": True,
                        "grounded_citations": ["CREATOR:RahimNaveed"],
                        "ungrounded_citations": [],
                        "missing_ikhtilaf_positions": [],
                        "epistemic_categories_present": [],
                        "issues": [],
                    },
                    "model": "creator-info",
                    "decode_tps": 0.0,
                    "latency_s": round(time.perf_counter() - t0, 2),
                    "peak_ram_gb": 0.0,
                },
            )
            return

        if is_greeting(query):
            msg = get_greeting_message(query)
            yield _sse("sources", {"language": "en", "sufficient": True, "items": []})
            yield _sse(
                "done",
                {
                    "answer_text": msg,
                    "verification": {
                        "passed": True,
                        "abstained": False,
                        "quran_quotes_checked": 0,
                        "quran_quotes_verified": 0,
                        "hadith_refs_checked": 0,
                        "hadith_gradings_preserved": True,
                        "grounded_citations": [],
                        "ungrounded_citations": [],
                        "missing_ikhtilaf_positions": [],
                        "epistemic_categories_present": [],
                        "issues": [],
                    },
                    "model": "instant-greeting",
                    "decode_tps": 0.0,
                    "latency_s": round(time.perf_counter() - t0, 2),
                    "peak_ram_gb": 0.0,
                },
            )
            return

        # Instant zero-LLM canonical lookup when user types ONLY a reference like "2:1", "2:255", or "bukhari 1"
        pure_ref_match = re.fullmatch(
            r"\s*(?:quran|surah|sura|ayah|verse)?\s*\d{1,3}\s*:\s*\d{1,3}\s*|"
            r"\s*(?:sahih\s+(?:al-)?)?(?:bukhari|muslim)\s*#?\s*\d{1,5}\s*",
            query,
            flags=re.IGNORECASE,
        )
        if pure_ref_match:
            items: list[dict] = []
            cids: list[str] = []
            with KnowledgeDB(CFG.paths.db_path, read_only=True) as db:
                for s, a in extract_quran_references(query):
                    ay = db.get_quran_ayah(s, a, preferred_lang=req.lang)
                    if ay:
                        items.append(ay.model_dump())
                        cids.append(ay.citation_id)
                        for tf in db.get_tafsir_for_ayah(s, a, preferred_lang=req.lang)[:1]:
                            items.append(tf.model_dump())
                            cids.append(tf.citation_id)
                for coll, num in extract_hadith_references(query):
                    hd = db.get_hadith(coll, num, preferred_lang=req.lang)
                    if hd:
                        items.append(hd.model_dump())
                        cids.append(hd.citation_id)
            if items:
                yield _sse("sources", {"language": req.lang, "sufficient": True, "items": items})
                yield _sse(
                    "done",
                    {
                        "answer_text": f"Here is the exact verified entry directly from the offline database: {', '.join(f'[{c}]' for c in cids)}.",
                        "verification": {
                            "passed": True,
                            "abstained": False,
                            "quran_quotes_checked": sum(1 for c in cids if c.startswith("Q:")),
                            "quran_quotes_verified": sum(1 for c in cids if c.startswith("Q:")),
                            "hadith_refs_checked": sum(1 for c in cids if c.startswith("H:")),
                            "hadith_gradings_preserved": True,
                            "grounded_citations": cids,
                            "ungrounded_citations": [],
                            "missing_ikhtilaf_positions": [],
                            "epistemic_categories_present": [],
                            "issues": [],
                        },
                        "model": "instant-sqlite-lookup",
                        "decode_tps": 0.0,
                        "latency_s": round(time.perf_counter() - t0, 3),
                        "peak_ram_gb": 0.0,
                    },
                )
                return

        if not _LOCK.acquire(blocking=False):
            yield _sse("error", {"message": "Another question is currently being answered. Please wait a moment."})
            return

        try:
            intent = _classify_intent(query)
            is_deep = intent == "deep"
            top_k = 3 if is_deep else 2
            yield _sse(
                "status",
                {
                    "stage": "retrieving",
                    "message": (
                        "Deep search: Quran, Hadith & Tafsir Ibn Kathir..."
                        if is_deep
                        else "Finding concise verified answer..."
                    ),
                },
            )

            emb_model = CFG.paths.models_dir / "retrieval" / "Qwen3-Embedding-0.6B-Q8_0.gguf"
            vs = _get_vector_store() if _USE_NEURAL else None
            sequential = _USE_NEURAL and vs is not None and emb_model.exists() and _is_large_model(_SELECTED_MODEL)

            with KnowledgeDB(CFG.paths.db_path, read_only=True) as db:
                verifier = EvidenceIntegrityEngine(db=db, policy=CFG.integrity)
                if sequential:
                    from bench.neural_retrieval_bench import Qwen3LocalEmbedder, start_embedding_server
                    _unload_llm()
                    emb_proc = start_embedding_server(CFG, emb_model, port=8082)
                    try:
                        embedder = Qwen3LocalEmbedder(base_url="http://127.0.0.1:8082", is_query=True)
                        retriever = HybridRetrievalEngine(db=db, embedder=embedder, vector_store=vs, policy=CFG.integrity)
                        pkt = retriever.retrieve(query, top_k=top_k, attach_tafsir=is_deep)
                    finally:
                        emb_proc.terminate()
                        try:
                            emb_proc.wait(timeout=10)
                        except Exception:
                            emb_proc.kill()
                else:
                    retriever = HybridRetrievalEngine(db=db, vector_store=None, policy=CFG.integrity)
                    pkt = retriever.retrieve(query, top_k=top_k, attach_tafsir=is_deep)

                # Keep prompts ultra-lean for simple questions (3-4x faster TTFT on CPU!)
                # For simple QA, drop long Arabic bodies from the LLM prompt when a clean translation exists;
                # the canonical SQLite cards in the collapsible drawer ALWAYS preserve full Arabic verbatim.
                ar_limit = 500 if is_deep else 160
                tr_limit = 550 if is_deep else 260
                trimmed = [
                    i.model_copy(
                        update={
                            "arabic_text": ("" if (not is_deep and i.translation_text) else i.arabic_text[:ar_limit]),
                            "translation_text": i.translation_text[:tr_limit],
                        }
                    )
                    for i in pkt.items
                ]
                prompt_pkt = pkt.model_copy(update={"items": trimmed})

                # Send canonical full-text SQLite cards for the collapsible drawer (auto-collapsed for simple QA!)
                yield _sse(
                    "sources",
                    {
                        "language": pkt.detected_language.value,
                        "intent": intent,
                        "collapsed": not is_deep,
                        "sufficient": pkt.has_sufficient_evidence,
                        "items": [i.model_dump() for i in pkt.items],
                    },
                )

                if not pkt.has_sufficient_evidence:
                    abst = verifier.build_abstention_message(pkt)
                    rep = verifier.verify(abst, pkt)
                    yield _sse(
                        "done",
                        {
                            "answer_text": abst,
                            "verification": rep.model_dump(),
                            "model": _SELECTED_MODEL.name if _SELECTED_MODEL else "none",
                            "decode_tps": 0.0,
                            "latency_s": round(time.perf_counter() - t0, 1),
                            "peak_ram_gb": 0.0,
                        },
                    )
                    return

                yield _sse("status", {"stage": "loading", "message": f"Loading {_SELECTED_MODEL.name if _SELECTED_MODEL else 'model'}..."})
                backend = _ensure_llm()
                yield _sse("status", {"stage": "generating", "message": "Writing answer..."})

                active_sys = SYSTEM_PROMPT if is_deep else SIMPLE_QA_SYSTEM_PROMPT
                user_prompt = format_evidence_packet_for_prompt(prompt_pkt) + "\n/no_think"
                gen_cfg = GenerationConfig(max_tokens=450 if is_deep else 220, temperature=0.1, cache_prompt=True)

                # Stream live via SSE directly from httpx inside backend
                full_chunks: list[str] = []
                import httpx
                payload = {
                    "messages": [
                        {"role": "system", "content": active_sys},
                        {"role": "user", "content": user_prompt},
                    ],
                    "max_tokens": gen_cfg.max_tokens,
                    "temperature": gen_cfg.temperature,
                    "top_p": gen_cfg.top_p,
                    "repeat_penalty": gen_cfg.repeat_penalty,
                    "cache_prompt": gen_cfg.cache_prompt,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                timings: dict = {}
                t_gen = time.perf_counter()
                first_tok: float | None = None
                with httpx.Client(timeout=600.0) as client:
                    with client.stream("POST", f"{backend.base_url}/v1/chat/completions", json=payload) as resp:
                        resp.raise_for_status()
                        for line in resp.iter_lines():
                            if not line or not line.startswith("data:"):
                                continue
                            raw = line[5:].strip()
                            if raw == "[DONE]":
                                break
                            try:
                                ev = json.loads(raw)
                            except json.JSONDecodeError:
                                continue
                            if ev.get("timings"):
                                timings = ev["timings"]
                            choices = ev.get("choices") or []
                            if choices:
                                delta = (choices[0].get("delta") or {}).get("content") or ""
                                if delta:
                                    if first_tok is None:
                                        first_tok = time.perf_counter()
                                    full_chunks.append(delta)
                                    yield _sse("token", {"text": delta})

                raw_answer = "".join(full_chunks)
                clean_text = re.sub(r"<think>.*?</think>\s*", "", raw_answer, flags=re.DOTALL).strip()
                rep = verifier.verify(clean_text, pkt)
                final_text = clean_text
                if not rep.passed:
                    footnote = verifier.build_missing_hadith_grading_footnote(pkt, rep)
                    if footnote:
                        repaired = final_text.rstrip() + footnote
                        recheck = verifier.verify(repaired, pkt)
                        if recheck.passed:
                            final_text = repaired
                            rep = recheck
                if not rep.passed:
                    err_msg = "; ".join(i.message for i in rep.issues if i.severity == "error")
                    final_text = (
                        "[VERIFICATION BLOCKED] The generated draft failed independent evidence integrity "
                        f"checks and was withheld.\nIssues: {err_msg}"
                    )

                decode_tps = float(timings.get("predicted_per_second", 0.0))
                if decode_tps <= 0.0 and first_tok is not None and len(full_chunks) > 0:
                    decode_tps = len(full_chunks) / max(time.perf_counter() - first_tok, 0.1)

                yield _sse(
                    "done",
                    {
                        "answer_text": final_text,
                        "verification": rep.model_dump(),
                        "model": backend.model_name,
                        "decode_tps": round(decode_tps, 2),
                        "latency_s": round(time.perf_counter() - t0, 1),
                        "peak_ram_gb": backend._process_ram_gb(),
                    },
                )
        except Exception as exc:
            yield _sse("error", {"message": str(exc)})
        finally:
            _LOCK.release()

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def main() -> int:
    import uvicorn

    global _SELECTED_MODEL, _USE_NEURAL
    parser = argparse.ArgumentParser(description="Islamic AI Offline Web App")
    parser.add_argument("--lan", action="store_true", help="Bind 0.0.0.0 so phones on your home Wi-Fi can open it")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default=None)
    parser.add_argument("--low-ram", action="store_true", help="Use smaller Qwen3-8B-Q5_K_M model")
    parser.add_argument("--no-neural", action="store_true", help="Disable neural embedding search")
    args = parser.parse_args()

    _SELECTED_MODEL = _pick_model(args.model, low_ram=args.low_ram)
    _USE_NEURAL = not args.no_neural
    host = "0.0.0.0" if args.lan else "127.0.0.1"
    lan_ip = _detect_lan_ip()

    print("\n" + "=" * 62)
    print("  ISLAMIC AI — Offline quran.com x Gemini Web App")
    print("=" * 62)
    print(f"  Local PC URL   : http://127.0.0.1:{args.port}")
    if args.lan:
        print(f"  Home Phone URL : http://{lan_ip}:{args.port}   (same Wi-Fi)")
    else:
        print("  Tip: pass --lan to open on your parents' phone over home Wi-Fi")
    print(f"  Active Model   : {_SELECTED_MODEL.name if _SELECTED_MODEL else 'NONE'}")
    print(f"  Neural Search  : {'ON (6,236 Quran ayahs)' if _USE_NEURAL else 'OFF (exact + FTS5)'}")
    print("=" * 62 + "\n")

    try:
        uvicorn.run(app, host=host, port=args.port, log_level="warning")
    finally:
        _unload_llm()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
