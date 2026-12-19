"""Dedicated Offline Pretty CLI for Islamic AI (chat, lookup, query, verify-db, status)."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import psutil
from rich.box import ROUNDED
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from islamic_ai.answering.engine import AnsweringEngine, SYSTEM_PROMPT, format_evidence_packet_for_prompt
from islamic_ai.config import AppConfig
from islamic_ai.creator import get_creator_message, is_creator_question
from islamic_ai.inference.base import GenerationConfig, InferenceBackend
from islamic_ai.inference.llama_cpp import LlamaCppServerBackend
from islamic_ai.inference.mock import GroundedMockBackend
from islamic_ai.integrity.verifier import EvidenceIntegrityEngine
from islamic_ai.knowledge.database import KnowledgeDB
from islamic_ai.models import AnswerResult
from islamic_ai.retrieval.engine import HybridRetrievalEngine
from islamic_ai.retrieval.vector_store import FaissVectorStore
from islamic_ai.text.normalize import extract_hadith_references, extract_quran_references
from islamic_ai.ui.html_reader import open_in_browser, render_answer_html
from islamic_ai.ui.terminal import TerminalRenderer, format_rtl_paragraph

console = Console()


def _discover_local_models(cfg: AppConfig) -> list[Path]:
    llm_dir = cfg.paths.models_dir / "llm"
    if not llm_dir.exists():
        return []
    return sorted(llm_dir.glob("*.gguf"))


def _pick_default_model(cfg: AppConfig, explicit: str | None, low_ram: bool = False) -> Path | None:
    if explicit:
        return Path(explicit)
    models = _discover_local_models(cfg)
    if not models:
        return None
    if low_ram:
        for m in models:
            if "8B" in m.name:
                return m
    # Default to the stronger, faster MoE model (Qwen3-30B-A3B); fall back to 8B if absent
    for m in models:
        if "30B" in m.name or "A3B" in m.name:
            return m
    return models[0]


def cmd_status(cfg: AppConfig) -> int:
    table = Table(title="Islamic AI — Offline Runtime & Hardware Status")
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="green")

    vm = psutil.virtual_memory()
    table.add_row("Offline Mode", "ENFORCED (no cloud APIs)")
    table.add_row("CPU Physical Cores", str(psutil.cpu_count(logical=False)))
    table.add_row("System RAM", f"{vm.total / (1024**3):.2f} GB total / {vm.available / (1024**3):.2f} GB available")
    table.add_row("RAM Budget Ceiling", f"{cfg.hardware.max_working_set_ram_gb:.1f} GB")

    for exe in ("llama-cli.exe", "llama-server.exe", "llama-bench.exe"):
        p = cfg.paths.runtime_dir / exe
        table.add_row(f"Runtime: {exe}", "FOUND" if p.exists() else f"MISSING ({p})")

    models = _discover_local_models(cfg)
    table.add_row("Local LLM Models", ", ".join(m.name for m in models) if models else "None downloaded")
    table.add_row("Knowledge DB", str(cfg.paths.db_path) if cfg.paths.db_path.exists() else "Not initialized")
    console.print(table)
    return 0


def cmd_verify_db(cfg: AppConfig) -> int:
    if not cfg.paths.db_path.exists():
        console.print(f"[red]Database not found:[/red] {cfg.paths.db_path}")
        return 1
    with KnowledgeDB(cfg.paths.db_path, read_only=True) as db:
        total, corrupted = db.verify_quran_integrity()
        stats = db.stats()
    console.print(f"Table counts: {stats}")
    if corrupted:
        console.print(f"[red]QURAN INTEGRITY FAILURE:[/red] {len(corrupted)} corrupted ayahs: {corrupted}")
        return 2
    console.print(f"[green]Quran SHA-256 integrity verified:[/green] {total}/{total} ayahs intact.")
    return 0


def cmd_lookup(cfg: AppConfig, ref_text: str, lang: str = "en", rtl_shaping: bool = True) -> int:
    if not cfg.paths.db_path.exists():
        console.print(f"[red]Database not found:[/red] {cfg.paths.db_path}")
        return 1
    renderer = TerminalRenderer(console=console, rtl_shaping=rtl_shaping)
    with KnowledgeDB(cfg.paths.db_path, read_only=True) as db:
        found_any = False
        for s, a in extract_quran_references(ref_text):
            item = db.get_quran_ayah(s, a, preferred_lang=lang)
            if item:
                renderer.render_evidence_card(item)
                found_any = True
                for t in db.get_tafsir_for_ayah(s, a, preferred_lang=lang):
                    renderer.render_evidence_card(t, compact=True)
        for coll, num in extract_hadith_references(ref_text):
            item = db.get_hadith(coll, num, preferred_lang=lang)
            if item:
                renderer.render_evidence_card(item)
                found_any = True
        if not found_any:
            console.print("[yellow]No exact Quran (e.g. 2:255) or Hadith (e.g. bukhari 1) reference found.[/yellow]")
    return 0


def _build_backend(cfg: AppConfig, model_path: Path | None) -> InferenceBackend:
    if not model_path:
        return GroundedMockBackend()
    cfg.hardware.context_length = 4096
    return LlamaCppServerBackend(
        server_exe=cfg.paths.runtime_dir / "llama-server.exe",
        model_path=model_path,
        budget=cfg.hardware,
        host=cfg.llama_server_host,
        port=cfg.llama_server_port,
        extra_args=["--reasoning-budget", "0"],
    )


def _is_large_model(model_path: Path | None, threshold_gb: float = 8.0) -> bool:
    if not model_path or not model_path.exists():
        return False
    return (model_path.stat().st_size / (1024**3)) >= threshold_gb


def _check_ram_headroom(model_path: Path | None, use_neural: bool, sequential_mode: bool) -> None:
    if not model_path or not model_path.exists():
        return
    vm = psutil.virtual_memory()
    avail_gb = vm.available / (1024**3)
    model_gb = model_path.stat().st_size / (1024**3)
    needed_gb = model_gb + 1.5 + (0.0 if (not use_neural or sequential_mode) else 1.0)
    if avail_gb < needed_gb:
        console.print(
            f"[bold yellow]RAM Warning:[/bold yellow] {avail_gb:.1f} GB free, "
            f"estimated working set ~{needed_gb:.1f} GB. Close browsers/heavy apps to avoid paging."
        )


def _stop_proc(proc) -> None:
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def _stream_with_live_panel(
    backend: InferenceBackend,
    system_prompt: str,
    user_prompt: str,
    gen_cfg: GenerationConfig,
    rtl_shaping: bool,
):
    """Show a clean single-line live progress indicator during streaming (zero scrollback artifacts)."""
    import time
    from rich.text import Text

    state = {"chunks": 0, "chars": 0, "first_t": None, "t0": time.perf_counter()}

    def _status_line() -> Text:
        elapsed = time.perf_counter() - state["t0"]
        if state["first_t"] is None:
            return Text.from_markup(
                f"[bold cyan]● Processing prompt & Tafsir context[/bold cyan] "
                f"[dim]({elapsed:.0f}s elapsed — first token typically 35–75s on CPU)[/dim]"
            )
        gen_elapsed = max(time.perf_counter() - state["first_t"], 0.1)
        rate = state["chunks"] / gen_elapsed
        return Text.from_markup(
            f"[bold green]● Generating explanation[/bold green] "
            f"[dim]{state['chars']} chars  |  ~{rate:.1f} tok/s  |  {elapsed:.0f}s  "
            "(verifying with Evidence Integrity Engine before display)[/dim]"
        )

    with Live(_status_line(), console=console, refresh_per_second=4, transient=True) as live:
        def on_token(chunk: str) -> None:
            if state["first_t"] is None:
                state["first_t"] = time.perf_counter()
            state["chunks"] += 1
            state["chars"] += len(chunk)
            live.update(_status_line())

        inf = backend.stream_generate(system_prompt, user_prompt, gen_cfg, on_token=on_token)
    return inf


def cmd_query(cfg: AppConfig, query: str, model_arg: str | None, rtl_shaping: bool = True, low_ram: bool = False) -> int:
    if not cfg.paths.db_path.exists():
        console.print(f"[red]Database not found:[/red] {cfg.paths.db_path}")
        return 1
    renderer = TerminalRenderer(console=console, rtl_shaping=rtl_shaping)
    model_path = _pick_default_model(cfg, model_arg, low_ram=low_ram)
    _check_ram_headroom(model_path, use_neural=False, sequential_mode=True)
    backend = _build_backend(cfg, model_path)

    with KnowledgeDB(cfg.paths.db_path, read_only=True) as db:
        retriever = HybridRetrievalEngine(db=db, policy=cfg.integrity)
        verifier = EvidenceIntegrityEngine(db=db, policy=cfg.integrity)
        try:
            engine = AnsweringEngine(
                retriever=retriever,
                verifier=verifier,
                backend=backend,
                gen_config=GenerationConfig(max_tokens=450, temperature=0.1, cache_prompt=True),
            )
            result = engine.answer(query, top_k=3)
        finally:
            backend.unload()

    renderer.render_answer(result, show_canonical_cards=True)
    return 0


def cmd_chat(
    cfg: AppConfig,
    model_arg: str | None,
    rtl_shaping: bool = True,
    use_neural: bool = True,
    low_ram: bool = False,
) -> int:
    if not cfg.paths.db_path.exists():
        console.print(f"[red]Database not found:[/red] {cfg.paths.db_path}")
        return 1

    renderer = TerminalRenderer(console=console, rtl_shaping=rtl_shaping)
    model_path = _pick_default_model(cfg, model_arg, low_ram=low_ram)
    backend = _build_backend(cfg, model_path)

    emb_proc = None
    embedder = None
    vector_store = None
    full_idx = cfg.paths.indexes_dir / "quran_qwen3_06b_full.faiss"
    full_meta = cfg.paths.indexes_dir / "quran_qwen3_06b_full.meta.json"
    emb_model = cfg.paths.models_dir / "retrieval" / "Qwen3-Embedding-0.6B-Q8_0.gguf"
    neural_ready = use_neural and full_idx.exists() and full_meta.exists() and emb_model.exists()
    sequential_mode = neural_ready and _is_large_model(model_path) and cfg.hardware.sequential_model_loading

    _check_ram_headroom(model_path, use_neural=neural_ready, sequential_mode=sequential_mode)

    if neural_ready:
        with console.status("[bold cyan]Loading full 6,236-ayah neural FAISS index...[/bold cyan]"):
            vector_store = FaissVectorStore.load(full_idx, full_meta)
        if sequential_mode:
            console.print(
                f"[bold cyan]Sequential RAM Guard ON:[/bold cyan] {model_path.name} is ≥8 GiB, so the "
                "embedding server will run only during retrieval and unload before LLM generation."
            )
        else:
            from bench.neural_retrieval_bench import Qwen3LocalEmbedder, start_embedding_server
            with console.status("[bold cyan]Starting Qwen3-Embedding-0.6B server...[/bold cyan]"):
                emb_proc = start_embedding_server(cfg, emb_model, port=8082)
                embedder = Qwen3LocalEmbedder(base_url="http://127.0.0.1:8082", is_query=True)
            console.print(f"[dim]Neural semantic search active ({vector_store.index.ntotal:,} Quran ayahs indexed).[/dim]")

    with KnowledgeDB(cfg.paths.db_path, read_only=True) as db:
        stats = db.stats()
        retriever = HybridRetrievalEngine(
            db=db,
            embedder=embedder,
            vector_store=vector_store,
            policy=cfg.integrity,
        )
        verifier = EvidenceIntegrityEngine(db=db, policy=cfg.integrity)

        if isinstance(backend, LlamaCppServerBackend) and not sequential_mode:
            with console.status(f"[bold bright_green]Loading {model_path.name} locally (4 threads, Q8_0 KV cache)...[/bold bright_green]"):
                load_s = backend.start(ready_timeout_s=180.0)
            console.print(f"[dim]Loaded in {load_s:.2f}s (RSS: {backend._process_ram_gb():.2f} GB)[/dim]")

        vm = psutil.virtual_memory()
        renderer.render_banner(
            model_name=backend.model_name,
            stats=stats,
            ram_text=f"{vm.used / (1024**3):.1f}/{vm.total / (1024**3):.1f} GB",
        )

        last_result: AnswerResult | None = None
        gen_cfg = GenerationConfig(max_tokens=450, temperature=0.1, cache_prompt=True)

        try:
            while True:
                try:
                    raw = console.input("[bold bright_green]islamic-ai>[/bold bright_green] ").strip()
                except (EOFError, KeyboardInterrupt):
                    console.print("\n[dim]Assalamu alaykum — shutting down cleanly.[/dim]")
                    break
                if not raw:
                    continue
                if raw.lower() in ("/exit", "/quit", "exit", "quit"):
                    console.print("[dim]Assalamu alaykum — unloading model and exiting.[/dim]")
                    break
                if raw.lower() == "/rtl":
                    renderer.rtl_shaping = not renderer.rtl_shaping
                    console.print(f"[cyan]Arabic/Urdu terminal RTL shaping:[/cyan] {'ON' if renderer.rtl_shaping else 'OFF'}")
                    continue
                if raw.lower() == "/models":
                    for m in _discover_local_models(cfg):
                        console.print(f"  • [cyan]{m.name}[/cyan] ({m.stat().st_size / (1024**3):.2f} GiB)")
                    continue
                if raw.lower() == "/status":
                    cmd_status(cfg)
                    continue
                if raw.lower().startswith("/lookup "):
                    cmd_lookup(cfg, raw[8:].strip(), rtl_shaping=renderer.rtl_shaping)
                    continue
                if raw.lower() == "/view":
                    if not last_result:
                        console.print("[yellow]No previous answer yet.[/yellow]")
                    else:
                        out_html = render_answer_html(last_result)
                        open_in_browser(out_html)
                        console.print(f"[green]Opened offline reader:[/green] {out_html}")
                    continue
                if raw.lower() == "/evidence":
                    if not last_result:
                        console.print("[yellow]No previous answer yet.[/yellow]")
                    else:
                        for item in last_result.evidence_packet.items:
                            renderer.render_evidence_card(item, compact=True)
                    continue

                if is_creator_question(raw):
                    console.print(Panel(get_creator_message(), title="[bold white on dark_green] ABOUT THIS PROJECT [/bold white on dark_green]", border_style="green", box=ROUNDED, padding=(1, 2)))
                    continue

                if sequential_mode:
                    from bench.neural_retrieval_bench import Qwen3LocalEmbedder, start_embedding_server
                    backend.unload()
                    with console.status("[bold cyan]Retrieving via neural FAISS index (sequential RAM mode)...[/bold cyan]"):
                        temp_emb_proc = start_embedding_server(cfg, emb_model, port=8082)
                        try:
                            temp_embedder = Qwen3LocalEmbedder(base_url="http://127.0.0.1:8082", is_query=True)
                            seq_retriever = HybridRetrievalEngine(
                                db=db,
                                embedder=temp_embedder,
                                vector_store=vector_store,
                                policy=cfg.integrity,
                            )
                            pkt = seq_retriever.retrieve(raw, top_k=3)
                        finally:
                            _stop_proc(temp_emb_proc)
                else:
                    with console.status("[bold bright_yellow]Retrieving verified Islamic sources...[/bold bright_yellow]"):
                        pkt = retriever.retrieve(raw, top_k=3)

                # Keep non-Quran excerpts compact (~600 chars) so prompts stay well inside 4K context
                trimmed = [
                    i.model_copy(
                        update={
                            "arabic_text": i.arabic_text[:600],
                            "translation_text": i.translation_text[:600],
                        }
                    )
                    if i.epistemic_level.value != "revelation"
                    else i
                    for i in pkt.items
                ]
                pkt = pkt.model_copy(update={"items": trimmed})

                if not pkt.has_sufficient_evidence:
                    abst = verifier.build_abstention_message(pkt)
                    rep = verifier.verify(abst, pkt)
                    last_result = AnswerResult(
                        query=raw,
                        detected_language=pkt.detected_language,
                        answer_text=abst,
                        evidence_packet=pkt,
                        verification=rep,
                        model_name=backend.model_name,
                    )
                else:
                    if sequential_mode and isinstance(backend, LlamaCppServerBackend):
                        with console.status(f"[bold bright_green]Loading {model_path.name} (embedder unloaded)...[/bold bright_green]"):
                            backend.start(ready_timeout_s=180.0)
                    user_prompt = format_evidence_packet_for_prompt(pkt) + "\n/no_think"
                    inf = _stream_with_live_panel(
                        backend=backend,
                        system_prompt=SYSTEM_PROMPT,
                        user_prompt=user_prompt,
                        gen_cfg=gen_cfg,
                        rtl_shaping=renderer.rtl_shaping,
                    )
                    clean_text = re.sub(r"<think>.*?</think>\s*", "", inf.text, flags=re.DOTALL).strip()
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
                            "[VERIFICATION BLOCKED] The generated draft failed independent evidence "
                            f"integrity checks and was withheld.\nIssues: {err_msg}"
                        )
                    last_result = AnswerResult(
                        query=raw,
                        detected_language=pkt.detected_language,
                        answer_text=final_text,
                        evidence_packet=pkt,
                        verification=rep,
                        model_name=inf.model_name,
                        latency_ms=inf.total_latency_ms,
                        tokens_per_second=inf.decode_tps,
                        peak_ram_gb=inf.peak_ram_gb,
                    )

                out_html = render_answer_html(last_result)
                renderer.render_answer(last_result, show_canonical_cards=True)
                console.print(f"[dim]Tip: type [cyan]/view[/cyan] to read full-diacritic Quran & Urdu Nastaliq in your offline reader ({out_html.name}).[/dim]")
        finally:
            backend.unload()
            _stop_proc(emb_proc)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="islamic-ai", description="Offline Islamic AI Research CLI")
    parser.add_argument("--no-rtl-shape", action="store_true", help="Disable BiDi glyph shaping (for terminals with native RTL)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="Show offline runtime and hardware status")
    sub.add_parser("verify-db", help="Verify SHA-256 integrity of stored Quranic text")

    l_parser = sub.add_parser("lookup", help="Instant canonical lookup (e.g. '2:255' or 'bukhari 1')")
    l_parser.add_argument("ref", help="Quran Surah:Ayah or Hadith collection + number")
    l_parser.add_argument("--lang", choices=["en", "ur"], default="en")

    q_parser = sub.add_parser("query", help="Run a single verified offline query")
    q_parser.add_argument("text", help="Question in Arabic, Urdu, or English")
    q_parser.add_argument("--model", default=None, help="Path to local GGUF model")
    q_parser.add_argument("--low-ram", action="store_true", help="Use smaller Qwen3-8B-Q5_K_M model (~6.5 GB RAM)")

    c_parser = sub.add_parser("chat", help="Launch interactive offline Islamic AI CLI chat (MoE + --neural by default)")
    c_parser.add_argument("--model", default=None, help="Path to local GGUF model (overrides default MoE)")
    c_parser.add_argument("--low-ram", action="store_true", help="Use smaller Qwen3-8B-Q5_K_M model (~6.5 GB RAM)")
    c_parser.add_argument("--neural", action="store_true", default=True, help="Enable full 6,236-ayah neural search (default: ON)")
    c_parser.add_argument("--no-neural", action="store_true", help="Disable neural search (exact + FTS5 only)")

    args = parser.parse_args(argv)
    cfg = AppConfig()
    rtl_shape = not args.no_rtl_shape

    if args.command == "status":
        return cmd_status(cfg)
    if args.command == "verify-db":
        return cmd_verify_db(cfg)
    if args.command == "lookup":
        return cmd_lookup(cfg, args.ref, lang=args.lang, rtl_shaping=rtl_shape)
    if args.command == "query":
        return cmd_query(cfg, args.text, args.model, rtl_shaping=rtl_shape, low_ram=args.low_ram)
    if args.command == "chat":
        return cmd_chat(
            cfg,
            args.model,
            rtl_shaping=rtl_shape,
            use_neural=not args.no_neural,
            low_ram=args.low_ram,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
