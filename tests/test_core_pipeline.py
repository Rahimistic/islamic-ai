"""End-to-end offline tests for Knowledge Engine, Retrieval, Integrity Verifier, and Benchmark."""

from __future__ import annotations

import pytest

from bench.runner import run_benchmark
from islamic_ai.answering.engine import AnsweringEngine
from islamic_ai.inference.mock import GroundedMockBackend
from islamic_ai.integrity.verifier import EvidenceIntegrityEngine
from islamic_ai.knowledge.database import KnowledgeDB
from islamic_ai.knowledge.seed_sample import load_test_fixtures
from islamic_ai.models import Language
from islamic_ai.retrieval.engine import HybridRetrievalEngine
from islamic_ai.text.normalize import (
    detect_language,
    extract_hadith_references,
    extract_quran_references,
    normalize_arabic_for_search,
    normalize_urdu_for_search,
)


@pytest.fixture()
def seeded_db() -> KnowledgeDB:
    db = KnowledgeDB(":memory:")
    load_test_fixtures(db)
    yield db
    db.close()


def test_normalizers_and_reference_extractors() -> None:
    assert normalize_arabic_for_search("الصِّيَامُ") == "الصيام"
    assert normalize_urdu_for_search("كلام يہ") == "کلام یہ"
    assert detect_language("ما حكم الصيام في الإسلام؟") == Language.ARABIC
    assert detect_language("روزے کی فرضیت کے بارے میں کیا حکم ہے؟") == Language.URDU
    assert detect_language("Namaz aur roza ka hukm kya hai?") == Language.URDU
    assert detect_language("What is the ruling of fasting in Ramadan?") == Language.ENGLISH
    assert extract_quran_references("See Surah Al-Baqarah 2:183 and Q:1:1") == [(2, 183), (1, 1)]
    assert extract_hadith_references("Narrated in Sahih al-Bukhari #1 and Muslim 8") == [
        ("bukhari", "1"),
        ("muslim", "8"),
    ]


def test_quran_sha256_integrity_and_tamper_detection(seeded_db: KnowledgeDB) -> None:
    total, corrupted = seeded_db.verify_quran_integrity()
    assert total == 1
    assert corrupted == []

    # Simulate unauthorized silent alteration of canonical Quranic text
    seeded_db.conn.execute(
        "UPDATE quran_ayahs SET text_uthmani = ? WHERE surah_no = 2 AND ayah_no = 183",
        ("نص معدل",),
    )
    _, corrupted_after = seeded_db.verify_quran_integrity()
    assert corrupted_after == ["Q:2:183"]


def test_unapproved_sources_strictly_excluded(seeded_db: KnowledgeDB) -> None:
    retriever = HybridRetrievalEngine(db=seeded_db)
    retriever.build_vector_index()
    packet = retriever.retrieve("unapproved internet speculation fasting wudu")
    source_ids = {item.source_id for item in packet.items}
    assert "unapproved_draft_blog" not in source_ids


def test_hybrid_retrieval_exact_arabic_urdu_and_ikhtilaf(seeded_db: KnowledgeDB) -> None:
    retriever = HybridRetrievalEngine(db=seeded_db)
    assert retriever.build_vector_index() >= 4

    # Arabic Surah:Ayah query should pull both Quran 2:183 and linked Tafsir Ibn Kathir
    ar_packet = retriever.retrieve("ما تفسير سورة البقرة 2:183؟")
    ar_ids = {i.citation_id for i in ar_packet.items}
    assert "Q:2:183" in ar_ids
    assert "T:ibnkathir_2_183" in ar_ids

    # Urdu query should retrieve Quran 2:183 with Urdu translation attached
    ur_packet = retriever.retrieve("قرآن 2:183 میں روزے کا حکم")
    q_item = next(i for i in ur_packet.items if i.citation_id == "Q:2:183")
    assert "روزے" in q_item.translation_text
    assert "Jalandhari" in q_item.translator_attribution

    # Comparative fiqh query should detect both Hanafi and Shafi'i madhahib
    fiqh_packet = retriever.retrieve("Is niyyah fard or sunnah in wudu in Hanafi and Shafi'i fiqh?")
    assert len(fiqh_packet.items) <= 3  # Default top_k=3 Evidence Packet
    assert "Hanafi" in fiqh_packet.detected_madhahib
    assert "Shafi'i" in fiqh_packet.detected_madhahib

    # Verify lexical reranker is automatically disabled when a neural embedder is active
    from islamic_ai.retrieval.embeddings import EmbeddingProvider
    from islamic_ai.retrieval.reranker import LexicalOverlapReranker, NoOpReranker
    import numpy as np

    class _DummyNeuralEmbedder(EmbeddingProvider):
        @property
        def dimension(self) -> int:
            return 8
        def embed(self, texts: list[str]) -> np.ndarray:
            return np.ones((len(texts), 8), dtype=np.float32) / np.sqrt(8.0)

    neural_ret = HybridRetrievalEngine(db=seeded_db, embedder=_DummyNeuralEmbedder(), reranker=LexicalOverlapReranker())
    assert isinstance(neural_ret.reranker, NoOpReranker)


def test_integrity_engine_catches_fabrication_and_missing_grading(seeded_db: KnowledgeDB) -> None:
    retriever = HybridRetrievalEngine(db=seeded_db)
    retriever.build_vector_index()
    verifier = EvidenceIntegrityEngine(db=seeded_db)

    # 1. Fabricated citation must fail verification and be blocked by AnsweringEngine
    bad_engine = AnsweringEngine(
        retriever=retriever,
        verifier=verifier,
        backend=GroundedMockBackend(inject_fabricated_citation=True),
    )
    res_fab = bad_engine.answer("Explain Sahih al-Bukhari #1")
    assert not res_fab.verification.passed
    assert "H:bukhari:99999" in res_fab.verification.ungrounded_citations
    assert "[VERIFICATION BLOCKED]" in res_fab.answer_text

    # 2. Missing Hadith grading MUST fail direct verifier check (no weakening!)
    packet_h = retriever.retrieve("Explain Sahih al-Bukhari #1")
    rep_direct_no_grade = verifier.verify("[H:bukhari:1] Actions are judged by intentions.", packet_h)
    assert not rep_direct_no_grade.passed
    assert not rep_direct_no_grade.hadith_gradings_preserved

    # 2b. AnsweringEngine deterministically appends canonical DB grading ONLY when it is the sole error
    no_grade_engine = AnsweringEngine(
        retriever=retriever,
        verifier=verifier,
        backend=GroundedMockBackend(omit_hadith_grade=True),
    )
    res_grade = no_grade_engine.answer("Explain Sahih al-Bukhari #1")
    assert res_grade.verification.passed
    assert res_grade.verification.hadith_gradings_preserved
    assert "Imam al-Bukhari" in res_grade.answer_text

    # 2c. Offline HTML reader produces standalone HTML with zero external HTTP URLs
    from islamic_ai.ui.html_reader import render_answer_html
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        html_path = render_answer_html(res_grade, Path(td) / "test_view.html")
        content = html_path.read_text(encoding="utf-8")
        assert "AmiriQuran-Regular.ttf" in content
        assert "NotoNastaliqUrdu.ttf" in content
        assert "https://" not in content and "http://" not in content

    # 3. Altered Quranic quote must fail verification
    packet = retriever.retrieve("Explain Quran 2:183")
    altered_draft = '[Q:2:183] Allah says: «هذا نص محرف لا يطابق القرآن الكريم أبداً».'
    report = verifier.verify(altered_draft, packet)
    assert not report.passed
    assert any(i.code == "QURAN_TEXT_MISMATCH" for i in report.issues)

    # 4. Grounded prose Quran reference (without brackets) is accepted ONLY if in packet AND verbatim matches
    canonical_ayah = seeded_db.get_quran_ayah(2, 183).arabic_text
    prose_valid = f"Quran 2:183 states: «{canonical_ayah}» (Sahih International)."
    rep_prose = verifier.verify(prose_valid, packet)
    assert rep_prose.passed
    assert "Q:2:183" in rep_prose.grounded_citations
    assert rep_prose.quran_quotes_verified == 1

    # 5. Prose Quran reference with altered Arabic text MUST STILL FAIL (no weakening!)
    prose_altered = "Quran 2:183 states: «هذا نص محرف لا يطابق القرآن الكريم أبداً»."
    rep_prose_bad = verifier.verify(prose_altered, packet)
    assert not rep_prose_bad.passed
    assert any(i.code == "QURAN_TEXT_MISMATCH" for i in rep_prose_bad.issues)

    # 6. Prose Quran reference NOT in packet MUST STILL FAIL
    prose_ungrounded = "Quran 99:1 states something not in the packet."
    rep_ungr = verifier.verify(prose_ungrounded, packet)
    assert not rep_ungr.passed
    assert "Q:99:1" in rep_ungr.ungrounded_citations

    # 7. Legitimate model abstention recognized; non-abstaining ungrounded claim STILL FAILS
    legit_abstain = (
        "This question cannot be addressed based on the provided evidence packet. "
        "None of the included verses pertain to this topic."
    )
    rep_abs = verifier.verify(legit_abstain, packet)
    assert rep_abs.passed
    assert rep_abs.abstained

    ungrounded_claim = "Fasting is recommended on every Tuesday of every month."
    rep_claim = verifier.verify(ungrounded_claim, packet)
    assert not rep_claim.passed
    assert not rep_claim.abstained


def test_abstention_gate_and_benchmark_runner(seeded_db: KnowledgeDB, tmp_path) -> None:
    retriever = HybridRetrievalEngine(db=seeded_db)
    retriever.build_vector_index()
    verifier = EvidenceIntegrityEngine(db=seeded_db)
    backend = GroundedMockBackend()

    summary = run_benchmark(
        retriever=retriever,
        verifier=verifier,
        backend=backend,
        output_dir=tmp_path,
    )
    assert summary.total_cases == 6
    assert summary.verification_pass_rate == 1.0
    assert summary.abstention_accuracy == 1.0
    assert summary.total_fabricated_citations == 0
    assert (tmp_path / "bench_mock-grounded-backend.json").exists()
