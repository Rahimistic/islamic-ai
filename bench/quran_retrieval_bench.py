"""Phase 3 — Per-component retrieval ablation benchmark on the real 6,236-ayah Quran DB.

Evaluates each retrieval component independently so we can measure exact recall/MRR gains
before downloading any neural embedding or reranking models:
  A. Exact reference lookup only
  B. SQLite FTS5 only
  C. Current Hash Embeddings (FAISS) only
  D. Hybrid RRF (Exact + FTS5 + Hash FAISS) without reranker
  E. Hybrid RRF + Lexical Reranker
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from islamic_ai.config import AppConfig
from islamic_ai.knowledge.database import KnowledgeDB
from islamic_ai.retrieval.embeddings import HashEmbeddingProvider
from islamic_ai.retrieval.engine import HybridRetrievalEngine
from islamic_ai.retrieval.reranker import LexicalOverlapReranker, RerankerProvider
from islamic_ai.retrieval.vector_store import FaissVectorStore
from islamic_ai.text.normalize import (
    detect_language,
    extract_quran_references,
    normalize_for_search,
)


@dataclass
class RetrievalQuery:
    qid: str
    category: str  # exact_ref, ar_lexical, en_lexical, ur_lexical, cross_lingual_semantic
    language: str
    query: str
    expected_ids: list[str]


def get_real_quran_eval_queries() -> list[RetrievalQuery]:
    return [
        # 1. Exact References (AR / UR / EN)
        RetrievalQuery("EX-01", "exact_ref", "en", "What does Quran 2:255 say?", ["Q:2:255"]),
        RetrievalQuery("EX-02", "exact_ref", "ar", "ما نص سورة البقرة 2:183؟", ["Q:2:183"]),
        RetrievalQuery("EX-03", "exact_ref", "ur", "قرآن مجید 112:1 کا ترجمہ کیا ہے؟", ["Q:112:1"]),
        RetrievalQuery("EX-04", "exact_ref", "en", "Show Surah 24:35", ["Q:24:35"]),
        # 2. Arabic Lexical & Normalized Queries
        RetrievalQuery("AR-01", "ar_lexical", "ar", "الله لا اله الا هو الحي القيوم لا تاخذه سنة ولا نوم", ["Q:2:255"]),
        RetrievalQuery("AR-02", "ar_lexical", "ar", "لا اكراه في الدين قد تبين الرشد من الغي", ["Q:2:256"]),
        RetrievalQuery("AR-03", "ar_lexical", "ar", "كتب عليكم الصيام كما كتب على الذين من قبلكم", ["Q:2:183"]),
        RetrievalQuery("AR-04", "ar_lexical", "ar", "انا اعطيناك الكوثر", ["Q:108:1"]),
        RetrievalQuery("AR-05", "ar_lexical", "ar", "قل هو الله احد", ["Q:112:1"]),
        RetrievalQuery("AR-06", "ar_lexical", "ar", "واحل الله البيع وحرم الربا", ["Q:2:275"]),
        # 3. English Lexical Queries
        RetrievalQuery("EN-01", "en_lexical", "en", "no compulsion in religion right course clear from wrong", ["Q:2:256"]),
        RetrievalQuery("EN-02", "en_lexical", "en", "Allah has permitted trade and has forbidden interest", ["Q:2:275"]),
        RetrievalQuery("EN-03", "en_lexical", "en", "decreed upon you is fasting as it was decreed before you", ["Q:2:183"]),
        RetrievalQuery("EN-04", "en_lexical", "en", "Allah is the Light of the heavens and the earth", ["Q:24:35"]),
        RetrievalQuery("EN-05", "en_lexical", "en", "do not say to them uff and do not repel parents", ["Q:17:23"]),
        RetrievalQuery("EN-06", "en_lexical", "en", "saves one it is as if he had saved mankind entirely", ["Q:5:32"]),
        # 4. Urdu Lexical Queries
        RetrievalQuery("UR-01", "ur_lexical", "ur", "دین میں کوئی زبردستی نہیں", ["Q:2:256"]),
        RetrievalQuery("UR-02", "ur_lexical", "ur", "تم پر روزے فرض کیے گئے ہیں", ["Q:2:183"]),
        RetrievalQuery("UR-03", "ur_lexical", "ur", "اللہ کے سوا کوئی معبود نہیں زندہ ہے سب کا تھامنے والا", ["Q:2:255"]),
        RetrievalQuery("UR-04", "ur_lexical", "ur", "اللہ نے سوداگرى کو حلال اور سود کو حرام کیا", ["Q:2:275"]),
        RetrievalQuery("UR-05", "ur_lexical", "ur", "ماں باپ کو اف تک نہ کہنا اور نہ جھڑکنا", ["Q:17:23"]),
        RetrievalQuery("UR-06", "ur_lexical", "ur", "کہو کہ وہ اللہ ایک ہے", ["Q:112:1"]),
        # 5. Cross-Lingual / Paraphrased Semantic Queries (lexical mismatch stress test)
        RetrievalQuery("SEM-01", "cross_lingual_semantic", "en", "Which verse prohibits usury and banking interest while allowing commerce?", ["Q:2:275"]),
        RetrievalQuery("SEM-02", "cross_lingual_semantic", "en", "Verse teaching religious freedom and forbidding forced conversion", ["Q:2:256"]),
        RetrievalQuery("SEM-03", "cross_lingual_semantic", "en", "Ayah about respecting elderly mother and father gently", ["Q:17:23"]),
        RetrievalQuery("SEM-04", "cross_lingual_semantic", "en", "Verse comparing murder of an innocent human to killing all humanity", ["Q:5:32"]),
        RetrievalQuery("SEM-05", "cross_lingual_semantic", "ur", "وہ کون سی آیت ہے جس میں جبر سے مذہب بدلنے سے منع کیا گیا ہے؟", ["Q:2:256"]),
        RetrievalQuery("SEM-06", "cross_lingual_semantic", "ur", "انسانی جان کی حرمت اور ایک بے گناہ کے قتل کو پوری انسانیت کا قتل قرار دینے والی آیت", ["Q:5:32"]),
        RetrievalQuery("SEM-07", "cross_lingual_semantic", "ar", "ما هي الآية التي تأمر ببر الوالدين وعدم التأفف منهما عند الكبر؟", ["Q:17:23"]),
        RetrievalQuery("SEM-08", "cross_lingual_semantic", "en", "Verse stating Allah does not burden any soul beyond its capacity", ["Q:2:286"]),
    ]


class _NoOpReranker(RerankerProvider):
    def rerank(self, query: str, candidates, top_k: int = 8):
        return candidates[:top_k]


def _score_rankings(ranked_ids: list[str], expected: list[str]) -> tuple[float, float, float, float]:
    exp_set = set(expected)
    r1 = 1.0 if any(c in exp_set for c in ranked_ids[:1]) else 0.0
    r5 = 1.0 if any(c in exp_set for c in ranked_ids[:5]) else 0.0
    r10 = 1.0 if any(c in exp_set for c in ranked_ids[:10]) else 0.0
    mrr = 0.0
    for idx, cid in enumerate(ranked_ids[:10], start=1):
        if cid in exp_set:
            mrr = 1.0 / idx
            break
    return r1, r5, r10, mrr


def run_quran_retrieval_ablation() -> dict:
    cfg = AppConfig()
    queries = get_real_quran_eval_queries()

    with KnowledgeDB(cfg.paths.db_path, read_only=True) as db:
        embedder = HashEmbeddingProvider(dim=256)
        vector_store = FaissVectorStore(dimension=256)
        t_idx = time.perf_counter()
        docs = db.list_all_indexable_documents(approved_only=True)
        vecs = embedder.embed([txt for _, txt in docs])
        vector_store.build([cid for cid, _ in docs], vecs)
        index_build_s = round(time.perf_counter() - t_idx, 2)

        hybrid_no_rerank = HybridRetrievalEngine(
            db=db, embedder=embedder, vector_store=vector_store, reranker=_NoOpReranker()
        )
        hybrid_with_rerank = HybridRetrievalEngine(
            db=db, embedder=embedder, vector_store=vector_store, reranker=LexicalOverlapReranker()
        )

        modes = {
            "A_exact_only": lambda q: [f"Q:{s}:{a}" for s, a in extract_quran_references(q)],
            "B_fts5_only": lambda q: [i.citation_id for i in db.search_fts(q, limit=10)],
            "C_hash_faiss_only": lambda q: [
                cid for cid, _ in vector_store.search(embedder.embed([normalize_for_search(q, detect_language(q))]), top_k=10)
            ],
            "D_hybrid_rrf_no_rerank": lambda q: [i.citation_id for i in hybrid_no_rerank.retrieve(q, top_k=10).items],
            "E_hybrid_rrf_lexical_rerank": lambda q: [i.citation_id for i in hybrid_with_rerank.retrieve(q, top_k=10).items],
        }

        report: dict = {
            "corpus_documents": len(docs),
            "query_count": len(queries),
            "hash_faiss_index_build_s": index_build_s,
            "modes": {},
        }

        for mode_name, fn in modes.items():
            totals = [0.0, 0.0, 0.0, 0.0]
            by_cat: dict[str, list[list[float]]] = {}
            t0 = time.perf_counter()
            for q in queries:
                ranked = fn(q.query)
                metrics = _score_rankings(ranked, q.expected_ids)
                for i in range(4):
                    totals[i] += metrics[i]
                by_cat.setdefault(q.category, []).append(list(metrics))
            avg_ms = round(((time.perf_counter() - t0) * 1000.0) / len(queries), 2)

            n = len(queries)
            cat_summary = {
                cat: {
                    "count": len(vals),
                    "recall_at_1": round(sum(v[0] for v in vals) / len(vals), 3),
                    "recall_at_5": round(sum(v[1] for v in vals) / len(vals), 3),
                    "mrr_at_10": round(sum(v[3] for v in vals) / len(vals), 3),
                }
                for cat, vals in by_cat.items()
            }
            report["modes"][mode_name] = {
                "recall_at_1": round(totals[0] / n, 3),
                "recall_at_5": round(totals[1] / n, 3),
                "recall_at_10": round(totals[2] / n, 3),
                "mrr_at_10": round(totals[3] / n, 3),
                "avg_latency_ms": avg_ms,
                "by_category": cat_summary,
            }

        out_path = cfg.paths.bench_results_dir / "quran_retrieval_ablation.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report


if __name__ == "__main__":
    res = run_quran_retrieval_ablation()
    print(f"Indexed {res['corpus_documents']} ayahs in {res['hash_faiss_index_build_s']}s | {res['query_count']} queries\n")
    print(f"{'Mode':30s} {'R@1':>6s} {'R@5':>6s} {'R@10':>6s} {'MRR@10':>8s} {'ms/q':>7s}")
    print("-" * 68)
    for m, d in res["modes"].items():
        print(f"{m:30s} {d['recall_at_1']:6.3f} {d['recall_at_5']:6.3f} {d['recall_at_10']:6.3f} {d['mrr_at_10']:8.3f} {d['avg_latency_ms']:7.2f}")
    print("\n--- Breakdown by Category (Hybrid + Lexical Rerank) ---")
    for cat, cd in res["modes"]["E_hybrid_rrf_lexical_rerank"]["by_category"].items():
        print(f"  {cat:24s} (n={cd['count']}) R@1={cd['recall_at_1']:.3f} R@5={cd['recall_at_5']:.3f} MRR@10={cd['mrr_at_10']:.3f}")
