"""Hybrid Retrieval Engine: Exact Lookup + SQLite FTS5 + FAISS + RRF + Reranking."""

from __future__ import annotations

import re

from islamic_ai.config import IntegrityPolicy
from islamic_ai.knowledge.database import KnowledgeDB
from islamic_ai.models import EvidenceItem, EvidencePacket, Language
from islamic_ai.text.normalize import (
    detect_language,
    detect_subject_hints,
    extract_hadith_references,
    extract_quran_references,
    normalize_for_search,
)
from .embeddings import EmbeddingProvider, HashEmbeddingProvider
from .reranker import LexicalOverlapReranker, NoOpReranker, RerankerProvider
from .vector_store import FaissVectorStore

_GATE_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "what", "does", "did", "about", "into", "according", "explain", "detailed",
    "ruling", "rulings", "say", "says", "said", "tell", "show", "quote", "read",
    "is", "in", "of", "to", "or", "on", "at", "by", "as", "an", "be", "it",
    "how", "why", "who", "which", "when", "where", "can", "will", "should",
    "imam", "scholar", "islamic", "islam", "quran", "quranic", "surah", "ayah",
    "verse", "hadith", "tafsir", "view", "opinion",
    "في", "من", "على", "عن", "إلى", "الى", "ما", "هل", "هذا", "هذه", "قال",
    "حكم", "آية", "اية", "سورة", "قرآن", "القرآن", "تفسير", "حديث", "امام",
    "کا", "کی", "کے", "میں", "سے", "کو", "پر", "ہے", "ہیں", "کیا", "اور",
    "بارے", "قول", "رائے", "حکم", "امام", "قرآن", "مجید", "آیت", "سورہ", "ابو",
}


def _extract_content_tokens(text: str) -> set[str]:
    norm = normalize_for_search(text)
    return {
        tok
        for tok in re.findall(r"[A-Za-z0-9\u0621-\u064A\u066E-\u06D3]+", norm)
        if len(tok) >= 3 and tok not in _GATE_STOPWORDS
    }


def _best_content_overlap(query_tokens: set[str], items: list[EvidenceItem]) -> tuple[int, float]:
    if not query_tokens or not items:
        return 0, 0.0
    best_hits = 0
    for item in items:
        doc_blob = f"{item.reference_label} {item.arabic_text} {item.translation_text} {item.madhhab_tag}"
        doc_tokens = _extract_content_tokens(doc_blob)
        hits = len(query_tokens & doc_tokens)
        if hits > best_hits:
            best_hits = hits
    return best_hits, best_hits / len(query_tokens)


class HybridRetrievalEngine:
    """Combines exact reference lookup, FTS5 full-text search, FAISS semantic search, RRF, and reranking."""

    def __init__(
        self,
        db: KnowledgeDB,
        embedder: EmbeddingProvider | None = None,
        vector_store: FaissVectorStore | None = None,
        reranker: RerankerProvider | None = None,
        policy: IntegrityPolicy | None = None,
    ) -> None:
        self.db = db
        self.embedder = embedder or HashEmbeddingProvider()
        self.is_neural_embedder = not isinstance(self.embedder, HashEmbeddingProvider)
        self.vector_store = vector_store or FaissVectorStore(self.embedder.dimension)
        # Disable lexical reranking automatically whenever neural embeddings are active
        if reranker is None:
            self.reranker: RerankerProvider = (
                NoOpReranker() if self.is_neural_embedder else LexicalOverlapReranker()
            )
        elif self.is_neural_embedder and isinstance(reranker, LexicalOverlapReranker):
            self.reranker = NoOpReranker()
        else:
            self.reranker = reranker
        self.policy = policy or IntegrityPolicy()

    def build_vector_index(self) -> int:
        """Index all approved documents from KnowledgeDB into the local FAISS store."""
        docs = self.db.list_all_indexable_documents(approved_only=self.policy.require_approved_sources_only)
        if not docs:
            return 0
        cids = [cid for cid, _ in docs]
        texts = [txt for _, txt in docs]
        vecs = self.embedder.embed(texts)
        self.vector_store.build(cids, vecs)
        return len(cids)

    def retrieve(self, query: str, top_k: int = 3, attach_tafsir: bool = True) -> EvidencePacket:
        lang = detect_language(query)
        pref_lang = "ur" if lang == Language.URDU else "en"
        subject_hints = detect_subject_hints(query)
        approved_only = self.policy.require_approved_sources_only

        candidates: dict[str, EvidenceItem] = {}
        rrf_scores: dict[str, float] = {}
        k_rrf = 60.0

        # 1. Exact Structural Retrieval (Surah:Ayah + linked Tafsir, Hadith #)
        has_exact_hit = False
        for surah_no, ayah_no in extract_quran_references(query):
            item = self.db.get_quran_ayah(surah_no, ayah_no, preferred_lang=pref_lang, approved_only=approved_only)
            if item:
                has_exact_hit = True
                candidates[item.citation_id] = item
                rrf_scores[item.citation_id] = rrf_scores.get(item.citation_id, 0.0) + 1.0
                for tafsir_item in self.db.get_tafsir_for_ayah(
                    surah_no, ayah_no, preferred_lang=pref_lang, approved_only=approved_only
                ):
                    candidates[tafsir_item.citation_id] = tafsir_item
                    rrf_scores[tafsir_item.citation_id] = rrf_scores.get(tafsir_item.citation_id, 0.0) + 0.6

        for coll, num in extract_hadith_references(query):
            item = self.db.get_hadith(coll, num, preferred_lang=pref_lang, approved_only=approved_only)
            if item:
                has_exact_hit = True
                candidates[item.citation_id] = item
                rrf_scores[item.citation_id] = rrf_scores.get(item.citation_id, 0.0) + 1.0

        # 2. SQLite FTS5 Full-Text Search
        fts_hits = self.db.search_fts(query, limit=25, preferred_lang=pref_lang, approved_only=approved_only)
        for rank, item in enumerate(fts_hits, start=1):
            if item.citation_id not in candidates:
                candidates[item.citation_id] = item
            rrf_scores[item.citation_id] = rrf_scores.get(item.citation_id, 0.0) + (1.0 / (k_rrf + rank))

        # 3. FAISS Semantic / Cross-Lingual Retrieval
        max_neural_sim = 0.0
        if self.vector_store.index.ntotal > 0:
            q_input = query if self.is_neural_embedder else normalize_for_search(query, lang)
            q_vec = self.embedder.embed([q_input])
            vec_hits = self.vector_store.search(q_vec, top_k=25)
            min_sim = 0.35 if self.is_neural_embedder else 0.15
            if self.is_neural_embedder and vec_hits:
                max_neural_sim = float(vec_hits[0][1])
            for rank, (cid, sim_score) in enumerate(vec_hits, start=1):
                if sim_score < min_sim:
                    continue
                if cid not in candidates:
                    item = self.db.get_by_citation_id(cid, preferred_lang=pref_lang, approved_only=approved_only)
                    if item:
                        item.retrieval_channel = "faiss"
                        candidates[cid] = item
                if cid in candidates:
                    weight = 1.0 if self.is_neural_embedder else sim_score
                    rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (weight / (k_rrf + rank))

        # 4. Pass top fused pool to Cross-Encoder Reranker (preserve absolute score scale for abstention gate)
        if rrf_scores:
            fused: list[EvidenceItem] = []
            for cid, raw in sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:35]:
                scaled = min(1.0, round(raw * 30.0, 4))
                item = candidates[cid].model_copy(update={"retrieval_score": scaled})
                fused.append(item)
            ranked_items = self.reranker.rerank(query, fused, top_k=top_k)
        else:
            ranked_items = []

        # 5. Collect detected madhahib and evaluate tightened Evidence Sufficiency Gate
        madhahib = sorted({item.madhhab_tag for item in ranked_items if item.madhhab_tag})
        top_score = ranked_items[0].retrieval_score if ranked_items else 0.0
        sufficient = (
            len(ranked_items) >= self.policy.min_evidence_items_for_answer
            and top_score >= self.policy.min_evidence_score_for_answer
        )
        reason = ""
        if not sufficient:
            reason = (
                "Insufficient approved evidence found in the local Islamic knowledge library "
                f"(retrieved={len(ranked_items)}, top_score={top_score:.3f}, "
                f"threshold={self.policy.min_evidence_score_for_answer:.2f})."
            )
        elif not has_exact_hit:
            # Prevent single accidental keyword hits (e.g., "Malik" -> Q:43:77) on out-of-corpus queries
            q_content = _extract_content_tokens(query)
            best_hits, coverage = _best_content_overlap(q_content, ranked_items)
            strong_neural = self.is_neural_embedder and max_neural_sim >= 0.55
            if not strong_neural and (
                (len(q_content) >= 3 and best_hits < 2)
                or (len(q_content) >= 4 and coverage < 0.35)
            ):
                sufficient = False
                reason = (
                    "Insufficient topical evidence in the approved local library: only "
                    f"{best_hits}/{len(q_content)} content terms matched "
                    f"(coverage={coverage:.0%}, neural_sim={max_neural_sim:.2f})."
                )

        # 6. Auto-attach linked Tafsir Ibn Kathir context for retrieved Quran ayahs
        #    so the LLM always has authoritative context instead of guessing verse meanings.
        if sufficient and attach_tafsir:
            existing_ids = {item.citation_id for item in ranked_items}
            attached_tafsir: list[EvidenceItem] = []
            for item in ranked_items:
                if (
                    item.epistemic_level.value == "revelation"
                    and item.citation_id.startswith("Q:")
                    and item.retrieval_score >= self.policy.min_evidence_score_for_answer
                ):
                    parts = item.citation_id.split(":")
                    if len(parts) == 3:
                        for t_item in self.db.get_tafsir_for_ayah(
                            int(parts[1]), int(parts[2]), preferred_lang=pref_lang, approved_only=approved_only
                        )[:1]:
                            if t_item.citation_id not in existing_ids:
                                existing_ids.add(t_item.citation_id)
                                attached_tafsir.append(
                                    t_item.model_copy(
                                        update={
                                            "arabic_text": t_item.arabic_text[:500],
                                            "translation_text": t_item.translation_text[:500],
                                            "retrieval_channel": "linked_tafsir",
                                        }
                                    )
                                )
            if attached_tafsir:
                ranked_items = ranked_items + attached_tafsir[:2]

        return EvidencePacket(
            query=query,
            detected_language=lang,
            subject_hints=subject_hints,
            items=ranked_items,
            detected_madhahib=madhahib,
            has_sufficient_evidence=sufficient,
            insufficiency_reason=reason,
        )
