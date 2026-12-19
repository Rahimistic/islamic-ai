# Islamic AI — Offline, Source-Grounded & Evidence-Verified Research System

> A **100% offline, zero-budget** multilingual Islamic research engine, SHA-256-verified canonical knowledge store, and mobile-first **Quran × Gemini × Quranly** web app — engineered to run on a **2014 Intel Core i7-4790K (Haswell, AVX2, 20 GB DDR3-1600)** with **zero cloud APIs and zero GPU acceleration**.

Built by **Rahim Naveed**.

---

## Why This Project Exists

Generic LLM chatbots hallucinate verses, fabricate Hadith references, drop authenticity gradings, and silently alter Arabic diacritics. **Islamic AI** flips the architecture:

- The **knowledge database** is the sole source of truth — **immutable, read-only (`mode=ro` + `PRAGMA query_only = ON`), and SHA-256 verified**.
- The **language model never memorizes or retypes sacred text** — it acts purely as a synthesis & explanation layer over retrieved, approved Evidence Packets.
- An **independent 6-stage Evidence Integrity Engine** (deterministic Python code the LLM cannot bypass) checks every citation, Quranic quote, Hadith grading, scholar attribution, and abstention.

---

## System Architecture

```mermaid
flowchart TD
    Q["User Query (Arabic / Urdu / English)"] --> R["3-Way Smart Intent Router"]
    R -->|"Greeting / Creator / Pure Ref (<10 ms)"| INSTANT["Instant Zero-LLM Reply / Canonical Card"]
    R -->|"Simple QA (lean prompt) / Deep Study"| LANG["Language & Subject Detector"]
    LANG --> EXACT["1. Exact Structural Lookup (Surah:Ayah, Hadith #)"]
    LANG --> FTS["2. SQLite FTS5 BM25 (Normalized AR / UR / EN)"]
    LANG --> VEC["3. FAISS Semantic Search (Qwen3-Embedding-0.6B, 6,236 ayahs)"]
    EXACT --> FUSION["4. Reciprocal Rank Fusion (RRF) + Auto-Tafsir Linkage"]
    FTS --> FUSION
    VEC --> FUSION
    FUSION --> GATE["5. Pre-Generation Sufficiency & Abstention Gate"]
    GATE -->|"Insufficient"| ABST["Transparent Abstention (Zero LLM Wait)"]
    GATE -->|"Sufficient"| LLM["6. Local llama.cpp Server (Qwen3-30B-A3B MoE / Qwen3-8B)"]
    LLM --> VERIFY["7. Independent Evidence Integrity Engine (6 Stages)"]
    VERIFY -->|"Pass (or sole missing Hadith grader repaired from DB)"| OUT["Verified Answer + Canonical SQLite Cards"]
    VERIFY -->|"Fabricated Citation / Altered Quran"| BLOCK["Hard-Blocked"]
```

---

## Verified Offline Library (27,412+ Entries)

| Source | Entries | Languages | Integrity / Attribution |
| :--- | ---: | :--- | :--- |
| **The Holy Quran** (Tanzil Uthmani) | **6,236 ayahs** (114 Surahs) | AR (canonical) + EN + UR | Byte-exact Uthmani + per-ayah SHA-256 (`4e37168e…7ea`); EN *Sahih International*, UR *Maulana Fateh Muhammad Jalandhari* |
| **Sahih al-Bukhari** | **7,580 Hadiths** | AR + EN + UR | Canonical `Sahih` grading attributed to *Imam al-Bukhari* |
| **Sahih Muslim** | **7,360 Hadiths** | AR + EN + UR | Canonical `Sahih` grading attributed to *Imam Muslim* |
| **Tafsir Ibn Kathir** | **6,236 passages** (114 Surahs) | AR + EN + UR | Automatically linked to retrieved Quran ayahs |

> Every ingestion pipeline enforces a manual approval registry (`data/source_approvals.json`) with exact file SHA-256 verification. Pending/unapproved sources are strictly excluded at the SQL layer.

---

## Real Measured Benchmarks (Intel i7-4790K, 20 GB DDR3-1600, CPU-Only)

All raw benchmark outputs are preserved in [`bench/results/`](bench/results/).

### 1. Held-Out Multilingual Retrieval Ablation (60 Unseen Queries, 30+ Surahs)

| Configuration | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
| :--- | :---: | :---: | :---: | :---: |
| SQLite FTS5 Only (full 6,236 ayahs) | 0.567 | 0.700 | 0.717 | 0.620 |
| Hybrid Hash FAISS + FTS5 (full 6,236 ayahs) | 0.800 | 0.900 | 0.900 | 0.844 |
| `Qwen3-Embedding-0.6B` Only (120 held-out) | 0.833 | 0.933 | 0.950 | 0.868 |
| **Hybrid Exact + FTS5 + `Qwen3-Embedding-0.6B` RRF (No Lexical Rerank)** | **0.900** | **1.000** | **1.000** | **0.950** |

*Category Recall@5 with final hybrid stack:* **1.000** across exact references, Arabic lexical, English lexical, Urdu lexical, **and** cross-lingual paraphrased semantic queries.

> **Ablation finding:** Disabling lexical reranking when neural embeddings are active improved Recall@5 from `0.833 → 1.000` (lexical overlap demoted paraphrased cross-lingual matches).

### 2. Dense vs. Sparse MoE Head-to-Head (`llama.cpp b13435`, Haswell AVX2)

| Metric | `Qwen3-8B-Q5_K_M` (Dense, 5.44 GiB) | `Qwen3-30B-A3B-UD-IQ3_XXS` (MoE, 12.00 GiB) | Gain |
| :--- | :---: | :---: | :---: |
| Raw `llama-bench` `pp512` (`-t 4`) | 17.30 tok/s | 28.63 tok/s | +65.5% |
| Raw `llama-bench` `tg128` (`-t 4`) | 3.11 tok/s | 4.98 tok/s | +60.1% |
| Tuned `llama-bench` `pp512` (**`-t 8 -ub 512`**) | — | **43.41 tok/s** | **+150.9%** |
| Tuned `llama-bench` `tg64` (**`-t 8 -ub 512`**) | — | **7.21 tok/s** | **+131.8%** |
| Live Peak Process RAM | 6.20 GB | 10.57–11.63 GB | Fits 20 GB DDR3 |
| Fabricated Citations | **0** | **0** | 0% fabrication |

> **Hardware tuning discovery:** On Haswell `ggml-cpu-haswell.dll` with sparse `IQ3_XXS` MoE, using all 8 logical threads (`-t 8 -tb 8 -ub 512`) outperformed `-t 4` by **+38.4% on decode** and **+19.8% on prompt processing** by overlapping dequantization compute with DDR3-1600 memory latency.

### 3. KV Prompt Caching Speedup
- **Cold (no cache, 1,402 tokens):** `118.19 s` TTFT
- **Warm repeat (1,402 cached tokens):** **`0.50 s` TTFT** (**236× faster**)
- **Cross-query shared system-prompt reuse:** `-19%` to `-31%` TTFT reduction on every distinct query.

---

## Key Engineering Highlights

- **Immutable Canonical Store:** Original Quranic Arabic and Hadith *matn* live in dedicated relational columns with SHA-256 verification; normalized Arabic/Urdu text lives strictly in shadow SQLite FTS5 indexes.
- **Sequential RAM Orchestration:** Automatically runs `Qwen3-Embedding-0.6B` strictly during retrieval and unloads it before loading `Qwen3-30B-A3B` (12 GiB) so both fit safely inside 20 GB DDR3 with zero NVMe swap thrashing.
- **Independent 6-Stage Evidence Integrity Engine:** Enforces citation grounding, canonical Quran text checks, Hadith grading + scholar attribution, *Ikhtilaf* (multi-madhhab) preservation, epistemic separation, and pre-generation abstention.
- **3-Way Smart Intent Router:** Instant `<10 ms` handling for greetings & pure references (`2:255`, `bukhari 1`), lean ultra-fast prompts for simple questions with collapsible source drawers, and full Tafsir-linked deep study mode when requested.
- **Offline `quran.com` × Gemini × Quranly Web App:** Mobile-first local FastAPI + SSE streaming UI with bundled offline fonts (**Amiri Quran** with full Uthmani diacritics + **Noto Nastaliq Urdu**), opening calligraphy animation, one-verse-at-a-time **Focus Reader**, daily reading goal ring, weekly streak pills, bookmarks, and home Wi-Fi (`--lan`) phone access.
- **Dedicated Rich Terminal CLI:** Color-coded evidence cards, live single-line streaming progress, safe RTL shaping, and `/view` offline HTML reader export.

---

## Quick Start

### Prerequisites
- Python 3.11+
- Prebuilt `llama.cpp` AVX2 CPU binaries in `runtime/llama-cpp/`
- Local GGUF models in `models/llm/` (`Qwen3-30B-A3B-UD-IQ3_XXS.gguf` and/or `Qwen3-8B-Q5_K_M.gguf`) and `models/retrieval/Qwen3-Embedding-0.6B-Q8_0.gguf`

### Run the Offline Web App (PC & Home Wi-Fi Phone)
```powershell
# PC only (loopback 127.0.0.1:8000)
c:\AI\islamic-ai-web.cmd

# Share on home Wi-Fi for mobile preview
c:\AI\islamic-ai-web.cmd --lan

# Low-RAM fallback (Qwen3-8B-Q5_K_M) or skip neural search
c:\AI\islamic-ai-web.cmd --lan --low-ram --no-neural
```

### Run the Pretty Terminal CLI
```powershell
c:\AI\islamic-ai.cmd chat                  # Default: Qwen3-30B-A3B MoE + full 6,236-ayah neural search
c:\AI\islamic-ai.cmd chat --low-ram        # Smaller Qwen3-8B-Q5_K_M
c:\AI\islamic-ai.cmd lookup "2:255"        # Instant zero-LLM canonical lookup
c:\AI\islamic-ai.cmd verify-db             # Verify SHA-256 integrity of all 6,236 Quran ayahs
c:\AI\islamic-ai.cmd status                # Hardware & runtime status
```

### Run the Automated Test Suite
```powershell
$env:PYTHONPATH = "c:\AI"
.\.venv\Scripts\python.exe -m pytest -v tests
```
All **17/17 tests** cover Arabic/Urdu normalization, SHA-256 tamper detection, read-only DB enforcement, unapproved-source exclusion, hybrid retrieval, fabrication/grading/altered-quote blocking, abstention gating, streaming, and standalone offline HTML generation.

---

## Attribution & Licensing

- **Holy Quran Uthmani Text & Metadata:** [Tanzil Project](https://tanzil.net) (CC-BY 3.0) — translations attributed to *Sahih International* (EN) and *Maulana Fateh Muhammad Jalandhari* (UR).
- **Hadith Collections:** Open Hadith JSON editions (`fawazahmed0/hadith-api`) with canonical *Sahih* attributions.
- **Tafsir:** Open Tafsir JSON editions (`spa5k/tafsir_api` — *Tafsir Ibn Kathir*, AR/EN/UR).
- **Bundled Fonts:** *Amiri Quran*, *Amiri*, and *Noto Nastaliq Urdu* (SIL Open Font License).

---

## Roadmap

- Expand verified Hadith corpus to the remaining **Kutub al-Sittah** (Abi Dawud, Tirmidhi, Nasa'i, Ibn Majah) with multi-scholar gradings (*Sahih / Hasan / Da'if*).
- Add classical **Fiqh & Usul al-Fiqh** sources across the 4 madhahib to exercise live *Ikhtilaf* preservation on real texts.
- Explore `ik_llama.cpp` (`-fmoe`, `-rtr`) and optional Pascal GPU offloading for embeddings/KV cache.
- Add neural vector indexing for Hadith & Tafsir collections.
