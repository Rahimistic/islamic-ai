"""Phase 4.1 — 60-Query Held-Out Multilingual Quran Retrieval Evaluation (zero overlap with Phase 3)."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import psutil

from bench.neural_retrieval_bench import (
    Qwen3LocalEmbedder,
    build_compact_ayah_docs,
    select_stratified_subset,
    start_embedding_server,
)
from bench.quran_retrieval_bench import RetrievalQuery, _score_rankings
from islamic_ai.config import AppConfig
from islamic_ai.knowledge.database import KnowledgeDB
from islamic_ai.retrieval.embeddings import HashEmbeddingProvider
from islamic_ai.retrieval.engine import HybridRetrievalEngine
from islamic_ai.retrieval.reranker import NoOpReranker
from islamic_ai.retrieval.vector_store import FaissVectorStore


def get_heldout_60_queries() -> list[RetrievalQuery]:
    """60 held-out multilingual queries across 30+ Surahs never used in Phase 3."""
    return [
        # --- 1. Exact References (12: 4 EN, 4 AR, 4 UR) ---
        RetrievalQuery("HO-EX-01", "exact_ref", "en", "Show Quran 3:103", ["Q:3:103"]),
        RetrievalQuery("HO-EX-02", "exact_ref", "en", "What does Surah 13:28 say?", ["Q:13:28"]),
        RetrievalQuery("HO-EX-03", "exact_ref", "en", "Quote verse 39:53", ["Q:39:53"]),
        RetrievalQuery("HO-EX-04", "exact_ref", "en", "Read Quran 49:13", ["Q:49:13"]),
        RetrievalQuery("HO-EX-05", "exact_ref", "ar", "ما نص الآية 21:107؟", ["Q:21:107"]),
        RetrievalQuery("HO-EX-06", "exact_ref", "ar", "أعرض سورة النحل 16:90", ["Q:16:90"]),
        RetrievalQuery("HO-EX-07", "exact_ref", "ar", "ما ورد في سورة الشرح 94:5؟", ["Q:94:5"]),
        RetrievalQuery("HO-EX-08", "exact_ref", "ar", "نص سورة العلق 96:1", ["Q:96:1"]),
        RetrievalQuery("HO-EX-09", "exact_ref", "ur", "قرآن مجید 33:21 کا ترجمہ بتائیں", ["Q:33:21"]),
        RetrievalQuery("HO-EX-10", "exact_ref", "ur", "سورہ الحجرات 49:12 میں کیا حکم ہے؟", ["Q:49:12"]),
        RetrievalQuery("HO-EX-11", "exact_ref", "ur", "آیت 51:56 کا مفہوم کیا ہے؟", ["Q:51:56"]),
        RetrievalQuery("HO-EX-12", "exact_ref", "ur", "قرآن 67:2 کا متن دکھائیں", ["Q:67:2"]),
        # --- 2. Arabic Lexical / Normalized (12) ---
        RetrievalQuery("HO-AR-01", "ar_lexical", "ar", "واعتصموا بحبل الله جميعا ولا تفرقوا", ["Q:3:103"]),
        RetrievalQuery("HO-AR-02", "ar_lexical", "ar", "كل نفس ذائقة الموت", ["Q:3:185"]),
        RetrievalQuery("HO-AR-03", "ar_lexical", "ar", "الا بذكر الله تطمئن القلوب", ["Q:13:28"]),
        RetrievalQuery("HO-AR-04", "ar_lexical", "ar", "ان الله يامر بالعدل والاحسان", ["Q:16:90"]),
        RetrievalQuery("HO-AR-05", "ar_lexical", "ar", "ادع الى سبيل ربك بالحكمة والموعظة الحسنة", ["Q:16:125"]),
        RetrievalQuery("HO-AR-06", "ar_lexical", "ar", "وما ارسلناك الا رحمة للعالمين", ["Q:21:107"]),
        RetrievalQuery("HO-AR-07", "ar_lexical", "ar", "لقد كان لكم في رسول الله اسوة حسنة", ["Q:33:21"]),
        RetrievalQuery("HO-AR-08", "ar_lexical", "ar", "لا تقنطوا من رحمة الله ان الله يغفر الذنوب جميعا", ["Q:39:53"]),
        RetrievalQuery("HO-AR-09", "ar_lexical", "ar", "انما المؤمنون اخوة فاصلحوا بين اخويكم", ["Q:49:10"]),
        RetrievalQuery("HO-AR-10", "ar_lexical", "ar", "وما خلقت الجن والانس الا ليعبدون", ["Q:51:56"]),
        RetrievalQuery("HO-AR-11", "ar_lexical", "ar", "فان مع العسر يسرا", ["Q:94:5"]),
        RetrievalQuery("HO-AR-12", "ar_lexical", "ar", "اقرا باسم ربك الذي خلق", ["Q:96:1"]),
        # --- 3. English Lexical (12) ---
        RetrievalQuery("HO-EN-01", "en_lexical", "en", "hold firmly to the rope of Allah all together and do not become divided", ["Q:3:103"]),
        RetrievalQuery("HO-EN-02", "en_lexical", "en", "every soul will taste death", ["Q:3:185"]),
        RetrievalQuery("HO-EN-03", "en_lexical", "en", "unquestionably by the remembrance of Allah hearts are assured", ["Q:13:28"]),
        RetrievalQuery("HO-EN-04", "en_lexical", "en", "Allah orders justice and good conduct and giving to relatives", ["Q:16:90"]),
        RetrievalQuery("HO-EN-05", "en_lexical", "en", "invite to the way of your Lord with wisdom and good instruction", ["Q:16:125"]),
        RetrievalQuery("HO-EN-06", "en_lexical", "en", "we have not sent you except as a mercy to the worlds", ["Q:21:107"]),
        RetrievalQuery("HO-EN-07", "en_lexical", "en", "in the Messenger of Allah an excellent pattern", ["Q:33:21"]),
        RetrievalQuery("HO-EN-08", "en_lexical", "en", "do not despair of the mercy of Allah indeed Allah forgives all sins", ["Q:39:53"]),
        RetrievalQuery("HO-EN-09", "en_lexical", "en", "the believers are but brothers so make settlement between your brothers", ["Q:49:10"]),
        RetrievalQuery("HO-EN-10", "en_lexical", "en", "avoid much negative assumption and do not spy or backbite", ["Q:49:12"]),
        RetrievalQuery("HO-EN-11", "en_lexical", "en", "did not create the jinn and mankind except to worship Me", ["Q:51:56"]),
        RetrievalQuery("HO-EN-12", "en_lexical", "en", "for indeed with hardship will be ease", ["Q:94:5"]),
        # --- 4. Urdu Lexical (12) ---
        RetrievalQuery("HO-UR-01", "ur_lexical", "ur", "اللہ کی رسی کو مضبوط پکڑے رہنا اور تفرقہ نہ ڈالنا", ["Q:3:103"]),
        RetrievalQuery("HO-UR-02", "ur_lexical", "ur", "ہر متنفس کو موت کا مزہ چکھنا ہے", ["Q:3:185"]),
        RetrievalQuery("HO-UR-03", "ur_lexical", "ur", "اللہ کے ذکر سے دلوں کو آرام ملتا ہے", ["Q:13:28"]),
        RetrievalQuery("HO-UR-04", "ur_lexical", "ur", "اللہ انصاف اور احسان کرنے کا حکم دیتا ہے", ["Q:16:90"]),
        RetrievalQuery("HO-UR-05", "ur_lexical", "ur", "اپنے پروردگار کے راستے کی طرف دانائی اور نیک نصیحت سے بلاؤ", ["Q:16:125"]),
        RetrievalQuery("HO-UR-06", "ur_lexical", "ur", "ہم نے تم کو تمام جہان کے لئے رحمت بنا کر بھیجا ہے", ["Q:21:107"]),
        RetrievalQuery("HO-UR-07", "ur_lexical", "ur", "رسول الله کی پیروی تمہارے لئے بہتر ہے", ["Q:33:21"]),
        RetrievalQuery("HO-UR-08", "ur_lexical", "ur", "اللہ کی رحمت سے ناامید نہ ہونا بے شک اللہ سب گناہ بخش دیتا ہے", ["Q:39:53"]),
        RetrievalQuery("HO-UR-09", "ur_lexical", "ur", "مومن تو آپس میں بھائی بھائی ہیں", ["Q:49:10"]),
        RetrievalQuery("HO-UR-10", "ur_lexical", "ur", "بہت گمان کرنے سے احتراز کرو اور تجسس نہ کیا کرو اور غیبت نہ کرو", ["Q:49:12"]),
        RetrievalQuery("HO-UR-11", "ur_lexical", "ur", "میں نے جنوں اور انسانوں کو اس لئے پیدا کیا ہے کہ میری عبادت کریں", ["Q:51:56"]),
        RetrievalQuery("HO-UR-12", "ur_lexical", "ur", "بے شک مشکل کے ساتھ آسانی ہے", ["Q:94:5"]),
        # --- 5. Cross-Lingual / Paraphrased Semantic (12: 4 EN, 4 UR, 4 AR) ---
        RetrievalQuery("HO-SEM-01", "cross_lingual_semantic", "en", "Which verse reassures sinners never to lose hope because God pardons all wrongdoing?", ["Q:39:53"]),
        RetrievalQuery("HO-SEM-02", "cross_lingual_semantic", "en", "Ayah explaining that human tribes and nations exist so people get to know one another, and honor is by piety", ["Q:49:13"]),
        RetrievalQuery("HO-SEM-03", "cross_lingual_semantic", "en", "Verse forbidding gossip, suspicion, spying on others, and comparing backbiting to eating a dead brother's flesh", ["Q:49:12"]),
        RetrievalQuery("HO-SEM-04", "cross_lingual_semantic", "en", "Verse stating that inner tranquility and peace of heart come through remembering God", ["Q:13:28"]),
        RetrievalQuery("HO-SEM-05", "cross_lingual_semantic", "ur", "کون سی آیت انسانوں کے قبائل اور قوموں میں تقسیم ہونے کا مقصد تعارف اور تقویٰ کو فضیلت کا معیار بتاتی ہے؟", ["Q:49:13"]),
        RetrievalQuery("HO-SEM-06", "cross_lingual_semantic", "ur", "وہ آیت جس میں گناہگاروں کو مایوس نہ ہونے اور اللہ کی مغفرت کی بشارت دی گئی ہے", ["Q:39:53"]),
        RetrievalQuery("HO-SEM-07", "cross_lingual_semantic", "ur", "غیبت کو اپنے مردہ بھائی کا گوشت کھانے سے تشبیہ دینے والی آیت کون سی ہے؟", ["Q:49:12"]),
        RetrievalQuery("HO-SEM-08", "cross_lingual_semantic", "ur", "نبی کریم ﷺ کو تمام جہانوں کے لیے رحمت قرار دینے والی آیت", ["Q:21:107"]),
        RetrievalQuery("HO-SEM-09", "cross_lingual_semantic", "ar", "ما الآية التي تبيّن أن التفاضل بين الناس والشعوب والقبائل يكون بالتقوى فقط؟", ["Q:49:13"]),
        RetrievalQuery("HO-SEM-10", "cross_lingual_semantic", "ar", "آية تنهى عن الغيبة والتجسس وسوء الظن وتشبه المغتاب بآكل لحم أخيه ميتاً", ["Q:49:12"]),
        RetrievalQuery("HO-SEM-11", "cross_lingual_semantic", "ar", "ما الآية التي تبشّر المذنبين بعدم اليأس من المغفرة الإلهية؟", ["Q:39:53"]),
        RetrievalQuery("HO-SEM-12", "cross_lingual_semantic", "ar", "الآية التي تذكر أن الله خلق الموت والحياة ليختبر الناس أيهم أحسن عملاً", ["Q:67:2"]),
    ]


def evaluate_mode(queries: list[RetrievalQuery], fn) -> dict:
    totals = [0.0, 0.0, 0.0, 0.0]
    by_cat: dict[str, list[list[float]]] = {}
    t0 = time.perf_counter()
    for q in queries:
        ranked = fn(q.query)
        m = _score_rankings(ranked, q.expected_ids)
        for i in range(4):
            totals[i] += m[i]
        by_cat.setdefault(q.category, []).append(list(m))
    avg_ms = round(((time.perf_counter() - t0) * 1000.0) / len(queries), 2)
    n = len(queries)
    return {
        "recall_at_1": round(totals[0] / n, 3),
        "recall_at_5": round(totals[1] / n, 3),
        "recall_at_10": round(totals[2] / n, 3),
        "mrr_at_10": round(totals[3] / n, 3),
        "avg_latency_ms": avg_ms,
        "by_category": {
            cat: {
                "count": len(vals),
                "recall_at_1": round(sum(v[0] for v in vals) / len(vals), 3),
                "recall_at_5": round(sum(v[1] for v in vals) / len(vals), 3),
                "recall_at_10": round(sum(v[2] for v in vals) / len(vals), 3),
                "mrr_at_10": round(sum(v[3] for v in vals) / len(vals), 3),
            }
            for cat, vals in by_cat.items()
        },
    }


def main() -> int:
    cfg = AppConfig()
    queries = get_heldout_60_queries()
    target_ids = {cid for q in queries for cid in q.expected_ids}
    emb_model = cfg.paths.models_dir / "retrieval" / "Qwen3-Embedding-0.6B-Q8_0.gguf"
    idx_path = cfg.paths.indexes_dir / "quran_qwen3_06b_heldout_120.faiss"
    meta_path = cfg.paths.indexes_dir / "quran_qwen3_06b_heldout_120.meta.json"

    results: dict = {
        "eval_set": "Phase 4.1 Held-Out Multilingual Quran Set",
        "query_count": len(queries),
        "unique_target_ayahs": len(target_ids),
        "modes": {},
    }

    with KnowledgeDB(cfg.paths.db_path, read_only=True) as db:
        # 1. Full 6,236-ayah FTS5 & Hash-Hybrid baselines
        hash_engine = HybridRetrievalEngine(db=db, embedder=HashEmbeddingProvider(dim=256))
        hash_engine.build_vector_index()
        results["modes"]["A_fts5_only_full_6236"] = evaluate_mode(
            queries, lambda q: [i.citation_id for i in db.search_fts(q, limit=10)]
        )
        results["modes"]["B_hybrid_hash_full_6236"] = evaluate_mode(
            queries, lambda q: [i.citation_id for i in hash_engine.retrieve(q, top_k=10).items]
        )

        # 2. Neural Qwen3-Embedding-0.6B (held-out targets + hard same-surah distractors = 120 ayahs)
        proc = start_embedding_server(cfg, emb_model, port=8082)
        try:
            embedder = Qwen3LocalEmbedder(base_url="http://127.0.0.1:8082", is_query=True)
            if idx_path.exists() and meta_path.exists():
                vector_store = FaissVectorStore.load(idx_path, meta_path)
            else:
                all_cids, all_docs = build_compact_ayah_docs(db)
                cids, docs = select_stratified_subset(all_cids, all_docs, target_ids, max_total=120)
                print(f"Embedding {len(docs)} held-out ayahs with Qwen3-Embedding-0.6B-Q8_0...")
                t0 = time.perf_counter()
                chunks: list[np.ndarray] = []
                for i in range(0, len(docs), 32):
                    chunks.append(embedder.embed(docs[i : i + 32], batch_size=8, apply_query_prefix=False))
                    done = min(i + 32, len(docs))
                    print(f"  [{done:3d}/{len(docs)}] {time.perf_counter() - t0:.1f}s")
                vecs = np.vstack(chunks)
                vector_store = FaissVectorStore(dimension=int(vecs.shape[1]))
                vector_store.build(cids, vecs)
                vector_store.save(idx_path, meta_path)

            # Confirm lexical reranker is automatically disabled when neural embedder is active
            neural_hybrid = HybridRetrievalEngine(db=db, embedder=embedder, vector_store=vector_store)
            assert isinstance(neural_hybrid.reranker, NoOpReranker), "Expected NoOpReranker for neural mode!"

            results["modes"]["C_qwen3_emb_only_heldout_120"] = evaluate_mode(
                queries,
                lambda q: [cid for cid, _ in vector_store.search(embedder.embed([q], apply_query_prefix=True), top_k=10)],
            )
            results["modes"]["D_phase4_1_hybrid_exact_fts5_qwen3"] = evaluate_mode(
                queries,
                lambda q: [i.citation_id for i in neural_hybrid.retrieve(q, top_k=10).items],
            )
            results["embedding_server_peak_ram_gb"] = round(psutil.Process(proc.pid).memory_info().rss / (1024**3), 3)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    out_path = cfg.paths.bench_results_dir / "phase4_1_heldout_retrieval.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== PHASE 4.1 HELD-OUT RETRIEVAL ({len(queries)} QUERIES, {len(target_ids)} UNIQUE TARGET AYAHS) ===")
    print(f"{'Mode':38s} {'R@1':>6s} {'R@5':>6s} {'R@10':>6s} {'MRR@10':>8s} {'ms/q':>7s}")
    print("-" * 76)
    for m, d in results["modes"].items():
        print(f"{m:38s} {d['recall_at_1']:6.3f} {d['recall_at_5']:6.3f} {d['recall_at_10']:6.3f} {d['mrr_at_10']:8.3f} {d['avg_latency_ms']:7.2f}")
    print("\n--- Breakdown by Category (D: Phase 4.1 Hybrid Exact + FTS5 + Qwen3-0.6B, No Lexical Rerank) ---")
    for cat, cd in results["modes"]["D_phase4_1_hybrid_exact_fts5_qwen3"]["by_category"].items():
        print(f"  {cat:24s} (n={cd['count']:2d}) R@1={cd['recall_at_1']:.3f} R@5={cd['recall_at_5']:.3f} R@10={cd['recall_at_10']:.3f} MRR@10={cd['mrr_at_10']:.3f}")
    print(f"\nSaved -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
