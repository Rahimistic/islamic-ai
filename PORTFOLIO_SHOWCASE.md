# Portfolio Showcase Kit — Islamic AI (by Rahim Naveed)

Ready-to-use assets for **GitHub**, **LinkedIn / X**, **your resume**, and a **90-second demo video**.

---

## 1. Resume Bullet Points (Copy-Paste Ready)

- **Engineered a 100% offline, multilingual (Arabic/Urdu/English) RAG system** over **27,412+ verified entries** (Holy Quran, Sahih al-Bukhari, Sahih Muslim, Tafsir Ibn Kathir) using SQLite FTS5 BM25 + FAISS (`Qwen3-Embedding-0.6B`) hybrid retrieval, reaching **1.000 Recall@5 and 0.950 MRR@10** on a 60-query held-out multilingual benchmark.
- **Built an independent 6-stage Evidence Integrity Engine** with SHA-256 checksummed read-only canonical storage, enforcing **0% fabricated citations**, verbatim Quranic verification, Hadith grading attribution, *Ikhtilaf* preservation, and pre-generation abstention (17/17 automated regression tests passing).
- **Optimized local sparse MoE inference (`Qwen3-30B-A3B-UD-IQ3_XXS`) on a 2014 Intel i7-4790K (20 GB DDR3, CPU-only)** via `llama.cpp` Haswell AVX2 thread/batch tuning (`+38.4%` decode to **7.21 tok/s**, `+19.8%` prefill to **43.41 tok/s**), sequential RAM orchestration, and KV prompt caching (**236×** warm TTFT speedup: `118.2s → 0.50s`).
- **Shipped a mobile-first offline FastAPI + SSE streaming web app** (and Rich terminal CLI) featuring bundled Uthmani Arabic & Urdu Nastaliq fonts, clickable citation chips, a 3-way intent router, and a Quranly-inspired one-verse-at-a-time Focus Reader with local habit tracking.

---

## 2. 90-Second Demo Video Script (Screen Record on Phone + PC)

- **0:00–0:10 (Hook — Opening Splash on Phone):** Open `http://192.168.18.52:8000` on your phone. Let the **بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ** opening animation play.
  - *Voiceover / Caption:* "I built a 100% offline Islamic AI that runs on a 2014 i7-4790K with zero budget and zero cloud APIs — accessible right on my parents' phone."
- **0:10–0:25 (Instant Lookup + Typography):** Type `2:255` or `bukhari 1`. Show the crisp full-diacritic **Amiri Quran** card and `✓ Sahih · Imam al-Bukhari` badge appearing in `<10 ms`.
- **0:25–0:45 (Quranly Focus Reader):** Tap **Read Quran (Focus Mode)** → flip through 2–3 verses smoothly with the white **`→`** button, toggle **EN / UR / BOTH**, tap **Read Tafsir**, show the progress bar & live timer.
- **0:45–1:05 (Smart AI + Verification):** Switch to **Ask AI**, ask `"Who is Allah?"` → show the concise streaming answer, green **Verified by Evidence Integrity Engine** badge, and click a `[Q:...]` citation chip to expand and highlight the canonical card.
- **1:05–1:20 (Engineering Proof):** Briefly cut to your PC terminal showing `pytest -v tests` (**17 passed**) + `islamic-ai.cmd verify-db` (**6,236/6,236 SHA-256 intact**) + the benchmark table in `README.md`.
- **1:20–1:30 (Close):** Ask `"who built this?"` on the phone so your creator credit card pops up instantly. End with your GitHub link!

---

## 3. LinkedIn / X Launch Post

> I built a **100% offline, source-grounded Islamic AI** on a **2014 Intel i7-4790K (20 GB DDR3, CPU-only, $0 budget)** — and my parents can use it right from their phone over home Wi-Fi.
>
> Most AI chatbots hallucinate verses, fabricate Hadith numbers, and silently alter Arabic text. So I flipped the design:
>
> • **Read-only, SHA-256-verified library** (27,412+ entries: Holy Quran, Sahih al-Bukhari, Sahih Muslim, Tafsir Ibn Kathir in AR/EN/UR)
> • **Independent 6-stage Evidence Integrity Engine** — deterministic code that blocks fabricated citations and altered Quranic text (**0% fabrication**)
> • **Hybrid retrieval ablation** (SQLite FTS5 + `Qwen3-Embedding-0.6B` FAISS) — **1.000 Recall@5, 0.950 MRR@10** on a 60-query held-out multilingual benchmark
> • **Sparse MoE CPU optimization** (`Qwen3-30B-A3B-UD-IQ3_XXS`): tuned Haswell AVX2 flags for **+38.4% decode (7.21 tok/s)**, **+19.8% prefill (43.41 tok/s)**, sequential RAM loading, and **236× KV prompt-cache speedup** (`118.2s → 0.50s` warm TTFT)
> • **Offline mobile-first web app** with bundled Uthmani Arabic + Urdu Nastaliq fonts, SSE streaming, clickable citations, and a one-verse-at-a-time Focus Reader inspired by Quranly
>
> Full architecture, raw benchmark JSONs, and 17/17 passing tests on GitHub: `[YOUR_GITHUB_URL]`
>
> Would love feedback — especially from engineers working on local LLM optimization, RAG verification, or Arabic/Urdu NLP!
>
> #AIEngineering #LocalLLM #RAG #LlamaCpp #OpenSource #Python #FastAPI #MultilingualNLP

---

## 4. Publishing to GitHub (When You're Ready)

```powershell
cd c:\AI
git init
git add .
git status   # Confirm NO models/, runtime/, *.gguf, data/raw/, data/*.db, indexes/, or .venv/ appear!
git commit -m "Initial release: offline source-grounded Islamic AI & verified Quran reader"
git branch -M main
# Create an empty repo on github.com, then:
# git remote add origin https://github.com/<your-username>/islamic-ai.git
# git push -u origin main
```
