"""Rich scholarly terminal renderer with clean Arabic/Urdu RTL shaping, Markdown, and verified source cards."""

from __future__ import annotations

import re
import textwrap

from rich.box import DOUBLE, ROUNDED
from rich.console import Console, Group
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from islamic_ai.models import AnswerResult, EpistemicLevel, EvidenceItem

try:
    import arabic_reshaper
    from bidi.algorithm import get_display

    _HAS_BIDI = True
except ImportError:
    _HAS_BIDI = False

_ARABIC_SCRIPT_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_SCRIPT_RE = re.compile(r"[A-Za-z]")


def _is_predominantly_rtl(text: str) -> bool:
    """Return True only when a line is predominantly Arabic/Urdu script.

    Prevents python-bidi from scrambling English prose that contains a single inline Arabic word.
    """
    ar_count = len(_ARABIC_SCRIPT_RE.findall(text))
    if ar_count == 0:
        return False
    lat_count = len(_LATIN_SCRIPT_RE.findall(text))
    return ar_count >= lat_count


def format_rtl_line(line: str, enable_shaping: bool = True) -> str:
    """Shape connected Arabic/Urdu glyphs and reorder BiDi only on predominantly RTL lines."""
    if not line or not enable_shaping or not _HAS_BIDI:
        return line
    if not _is_predominantly_rtl(line):
        return line
    reshaped = arabic_reshaper.reshape(line)
    return str(get_display(reshaped))


def format_rtl_paragraph(text: str, width: int = 86, enable_shaping: bool = True) -> str:
    """Wrap paragraphs first, then apply per-line RTL shaping safely."""
    if not text:
        return ""
    out_lines: list[str] = []
    for raw_line in text.splitlines():
        if not raw_line.strip():
            out_lines.append("")
            continue
        wrapped = textwrap.wrap(raw_line, width=width) or [raw_line]
        for w in wrapped:
            out_lines.append(format_rtl_line(w, enable_shaping=enable_shaping))
    return "\n".join(out_lines)


def _strip_raw_markdown_for_rtl(text: str) -> str:
    """Strip noisy Markdown markers on pure RTL blocks so reshaped Arabic/Urdu reads cleanly."""
    lines: list[str] = []
    for line in text.splitlines():
        s = re.sub(r"^#{1,6}\s+", "", line)
        s = s.replace("**", "").replace("__", "")
        lines.append(s)
    return "\n".join(lines)


_EPISTEMIC_STYLE: dict[EpistemicLevel, tuple[str, str]] = {
    EpistemicLevel.REVELATION: ("bright_yellow", "REVELATION — THE HOLY QURAN"),
    EpistemicLevel.PROPHETIC_NARRATION: ("green", "PROPHETIC NARRATION — HADITH"),
    EpistemicLevel.TAFSIR_INTERPRETATION: ("cyan", "TAFSIR — QURANIC EXEGESIS"),
    EpistemicLevel.JURISPRUDENTIAL_OPINION: ("magenta", "FIQH — JURISPRUDENTIAL OPINION"),
    EpistemicLevel.THEOLOGICAL_SCHOLARSHIP: ("blue", "SCHOLARSHIP — AQEEDAH / USUL"),
    EpistemicLevel.HISTORICAL_REPORT: ("white", "HISTORICAL REPORT — SEERAH / HISTORY"),
}


class TerminalRenderer:
    """Pretty scholarly CLI renderer for Islamic AI."""

    def __init__(self, console: Console | None = None, rtl_shaping: bool = True) -> None:
        self.console = console or Console()
        self.rtl_shaping = rtl_shaping

    def render_banner(self, model_name: str, stats: dict[str, int], ram_text: str) -> None:
        title = Text()
        title.append("  ISLAMIC AI  ", style="bold white on dark_green")
        title.append("  Offline Source-Grounded Islamic Research CLI", style="bold bright_yellow")

        body = (
            f"[bold green]Offline Mode:[/bold green] 100% Local (Read-Only Verified DB)\n"
            f"[bold bright_yellow]Library:[/bold bright_yellow] "
            f"{stats.get('quran_ayahs', 0):,} Quran Ayahs  |  "
            f"{stats.get('hadith_entries', 0):,} Hadiths  |  "
            f"{stats.get('tafsir_passages', 0):,} Tafsir Passages\n"
            f"[bold cyan]Active Model:[/bold cyan] {model_name}   [dim]|   RAM: {ram_text}[/dim]\n"
            f"[dim]Commands: /view (quran.com reader)  •  /lookup <2:255 | bukhari 1>  •  /evidence  •  /rtl  •  /models  •  /exit[/dim]"
        )
        self.console.print(Panel(body, title=title, box=DOUBLE, border_style="green", padding=(1, 2)))

    def render_evidence_card(self, item: EvidenceItem, compact: bool = False) -> None:
        color, label = _EPISTEMIC_STYLE.get(item.epistemic_level, ("white", item.epistemic_level.value.upper()))
        header = f"[{color} bold]{label}[/{color} bold]  [dim][{item.citation_id}][/dim]"

        parts: list[str] = [f"[bold]{item.reference_label}[/bold]"]
        if item.author:
            parts.append(f"[dim]Author:[/dim] {item.author}")
        if item.gradings:
            g_str = "  |  ".join(
                f"[bold green]{g.grade}[/bold green] ([italic]{g.graded_by}[/italic])" for g in item.gradings
            )
            parts.append(f"[dim]Grading:[/dim] {g_str}")
        if item.madhhab_tag:
            parts.append(f"[dim]Madhhab:[/dim] [magenta]{item.madhhab_tag}[/magenta]")

        if item.arabic_text:
            ar_txt = item.arabic_text[:450] + ("..." if compact and len(item.arabic_text) > 450 else "")
            shaped_ar = format_rtl_paragraph(ar_txt, width=78, enable_shaping=self.rtl_shaping)
            parts.append(f"\n[bold bright_yellow]{shaped_ar}[/bold bright_yellow]")

        if item.translation_text:
            tr_txt = item.translation_text[:500] + ("..." if compact and len(item.translation_text) > 500 else "")
            shaped_tr = format_rtl_paragraph(tr_txt, width=82, enable_shaping=self.rtl_shaping)
            attr = f" [dim]— {item.translator_attribution}[/dim]" if item.translator_attribution else ""
            parts.append(f"\n{shaped_tr}{attr}")

        self.console.print(Panel("\n".join(parts), title=header, box=ROUNDED, border_style=color, padding=(0, 2)))

    def render_canonical_sources(self, items: list[EvidenceItem]) -> None:
        """Render verified SQLite source cards directly so Quran/Hadith text is never LLM-retyped."""
        for item in items:
            if item.epistemic_level in (EpistemicLevel.REVELATION, EpistemicLevel.PROPHETIC_NARRATION):
                self.render_evidence_card(item, compact=True)

    def render_answer(self, result: AnswerResult, show_canonical_cards: bool = False) -> None:
        if show_canonical_cards and not result.verification.abstained and result.evidence_packet.items:
            self.render_canonical_sources(result.evidence_packet.items)

        v = result.verification
        if v.abstained:
            badge = "[bold black on bright_yellow] ABSTAINED — INSUFFICIENT EVIDENCE [/bold black on bright_yellow]"
            border = "bright_yellow"
        elif v.passed:
            badge = "[bold white on dark_green] VERIFIED BY EVIDENCE INTEGRITY ENGINE [/bold white on dark_green]"
            border = "green"
        else:
            badge = "[bold white on dark_red] BLOCKED — VERIFICATION FAILED [/bold white on dark_red]"
            border = "red"

        if _is_predominantly_rtl(result.answer_text):
            cleaned = _strip_raw_markdown_for_rtl(result.answer_text)
            renderable = format_rtl_paragraph(cleaned, width=84, enable_shaping=self.rtl_shaping)
        else:
            # Render clean Markdown for English/structured responses (zero raw ### or **)
            renderable = Group(Markdown(result.answer_text))

        self.console.print(
            Panel(
                renderable,
                title=f"{badge}  [dim]({result.model_name})[/dim]",
                box=ROUNDED,
                border_style=border,
                padding=(1, 2),
            )
        )

        # Compact audit telemetry strip
        audit = Table.grid(padding=(0, 2))
        audit.add_row(
            f"[dim]Citations:[/dim] [cyan]{', '.join(v.grounded_citations) or 'none'}[/cyan]",
            f"[dim]Quran Verified:[/dim] [bright_yellow]{v.quran_quotes_verified}/{v.quran_quotes_checked}[/bright_yellow]",
            f"[dim]Hadith Grades OK:[/dim] [green]{v.hadith_gradings_preserved}[/green]",
            f"[dim]Speed:[/dim] {result.tokens_per_second:.2f} tok/s",
            f"[dim]Latency:[/dim] {result.latency_ms / 1000:.1f}s",
            f"[dim]RAM:[/dim] {result.peak_ram_gb:.2f} GB",
        )
        self.console.print(audit)
        self.console.print(Rule(style="dim green"))
