"""100% offline quran.com-style HTML reader for Islamic AI (bundled local Quran & Urdu Nastaliq fonts)."""

from __future__ import annotations

import html
import re
import webbrowser
from pathlib import Path

from islamic_ai.config import BASE_DIR
from islamic_ai.models import AnswerResult, EpistemicLevel, EvidenceItem

FONTS_DIR = BASE_DIR / "assets" / "fonts"
DEFAULT_OUTPUT_PATH = BASE_DIR / "output" / "latest_answer.html"

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def _is_rtl_block(text: str) -> bool:
    return len(_ARABIC_RE.findall(text)) > len(_LATIN_RE.findall(text))


def _font_uri(filename: str) -> str:
    return (FONTS_DIR / filename).resolve().as_uri()


def _markdown_to_safe_html(text: str) -> str:
    """Minimal safe Markdown renderer (headers, bold, italic, code, lists, citations, hr) with zero external deps."""
    escaped = html.escape(text)
    out: list[str] = []
    in_list = False

    for raw_line in escaped.splitlines():
        line = raw_line.strip()
        if not line:
            if in_list:
                out.append("</ul>")
                in_list = False
            continue
        if re.match(r"^-{3,}$", line):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append("<hr>")
            continue
        hdr = re.match(r"^(#{1,4})\s+(.*)$", line)
        if hdr:
            if in_list:
                out.append("</ul>")
                in_list = False
            lvl = min(len(hdr.group(1)) + 1, 4)
            out.append(f"<h{lvl}>{_inline_format(hdr.group(2))}</h{lvl}>")
            continue
        bullet = re.match(r"^[-*•]\s+(.*)$", line)
        if bullet:
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline_format(bullet.group(1))}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        cls = ' class="rtl-prose"' if _is_rtl_block(raw_line) else ""
        dir_attr = ' dir="rtl"' if _is_rtl_block(raw_line) else ""
        out.append(f"<p{dir_attr}{cls}>{_inline_format(line)}</p>")

    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def _inline_format(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)
    text = re.sub(r"`(.+?)`", r"<code>\1</code>", text)
    # Style inline grounded citation chips like [Q:2:255], [H:bukhari:1], [T:ibnkathir_2_255]
    text = re.sub(
        r"\[((?:Q|H|T|S):[A-Za-z0-9_:-]+)\]",
        r'<span class="cite-chip">[\1]</span>',
        text,
    )
    return text


def _render_source_card_html(item: EvidenceItem) -> str:
    card_cls = {
        EpistemicLevel.REVELATION: ("card-quran", "REVELATION · THE HOLY QURAN"),
        EpistemicLevel.PROPHETIC_NARRATION: ("card-hadith", "PROPHETIC NARRATION · HADITH"),
        EpistemicLevel.TAFSIR_INTERPRETATION: ("card-tafsir", "TAFSIR · QURANIC EXEGESIS"),
        EpistemicLevel.JURISPRUDENTIAL_OPINION: ("card-fiqh", "FIQH · JURISPRUDENTIAL OPINION"),
        EpistemicLevel.THEOLOGICAL_SCHOLARSHIP: ("card-scholar", "SCHOLARSHIP · AQEEDAH / USUL"),
        EpistemicLevel.HISTORICAL_REPORT: ("card-history", "HISTORICAL REPORT"),
    }.get(item.epistemic_level, ("card-scholar", item.epistemic_level.value.upper()))

    arabic_html = ""
    if item.arabic_text:
        ar_font_cls = "arabic-quran" if item.epistemic_level == EpistemicLevel.REVELATION else "arabic-hadith"
        arabic_html = f'<div class="{ar_font_cls}" dir="rtl">{html.escape(item.arabic_text)}</div>'

    meta_bits: list[str] = []
    if item.author:
        meta_bits.append(f"<span><strong>Author:</strong> {html.escape(item.author)}</span>")
    if item.gradings:
        g_badges = " ".join(
            f'<span class="grade-badge">{html.escape(g.grade)} · {html.escape(g.graded_by)}</span>'
            for g in item.gradings
        )
        meta_bits.append(g_badges)
    if item.madhhab_tag:
        meta_bits.append(f'<span class="madhhab-badge">{html.escape(item.madhhab_tag)}</span>')
    meta_html = f'<div class="card-meta">{"".join(meta_bits)}</div>' if meta_bits else ""

    tr_html = ""
    if item.translation_text:
        is_urdu = _is_rtl_block(item.translation_text)
        tr_cls = "translation-ur" if is_urdu else "translation-en"
        dir_attr = ' dir="rtl"' if is_urdu else ""
        attr = (
            f'<div class="translator">— {html.escape(item.translator_attribution)}</div>'
            if item.translator_attribution
            else ""
        )
        tr_html = f'<div class="{tr_cls}"{dir_attr}>{html.escape(item.translation_text)}{attr}</div>'

    return f"""
    <section class="source-card {card_cls[0]}">
      <div class="card-header">
        <span class="card-type">{card_cls[1]}</span>
        <span class="card-ref">{html.escape(item.reference_label)} <span class="cite-chip">[{html.escape(item.citation_id)}]</span></span>
      </div>
      {meta_html}
      {arabic_html}
      {tr_html}
    </section>
    """


def render_answer_html(result: AnswerResult, output_path: Path | None = None) -> Path:
    """Write a standalone 100% offline quran.com-style HTML view of an AnswerResult."""
    out = Path(output_path) if output_path else DEFAULT_OUTPUT_PATH
    out.parent.mkdir(parents=True, exist_ok=True)

    v = result.verification
    if v.abstained:
        badge_cls, badge_text = "badge-abstain", "ABSTAINED — INSUFFICIENT APPROVED EVIDENCE"
    elif v.passed:
        badge_cls, badge_text = "badge-verified", "VERIFIED BY EVIDENCE INTEGRITY ENGINE"
    else:
        badge_cls, badge_text = "badge-blocked", "BLOCKED — VERIFICATION FAILED"

    amiri_quran = _font_uri("AmiriQuran-Regular.ttf")
    amiri_reg = _font_uri("Amiri-Regular.ttf")
    noto_urdu = _font_uri("NotoNastaliqUrdu.ttf")

    cards_html = "\n".join(
        _render_source_card_html(item) for item in result.evidence_packet.items
    )
    answer_body_html = _markdown_to_safe_html(result.answer_text)
    cites_text = ", ".join(v.grounded_citations) if v.grounded_citations else "none"

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Islamic AI — Verified Offline Reader</title>
<style>
  @font-face {{
    font-family: 'AmiriQuranLocal';
    src: url('{amiri_quran}') format('truetype');
    font-display: swap;
  }}
  @font-face {{
    font-family: 'AmiriLocal';
    src: url('{amiri_reg}') format('truetype');
    font-display: swap;
  }}
  @font-face {{
    font-family: 'NotoNastaliqLocal';
    src: url('{noto_urdu}') format('truetype');
    font-display: swap;
  }}
  :root {{
    --bg: #111518;
    --surface: #1b2226;
    --surface-soft: #222b30;
    --border: #2d3a41;
    --text: #eef2f5;
    --muted: #9eb0bc;
    --gold: #e6c26e;
    --green: #38b87c;
    --cyan: #4fc3d7;
    --red: #e05a5a;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 28px 18px 64px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
    line-height: 1.65;
  }}
  .container {{ max-width: 920px; margin: 0 auto; }}
  .topbar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 24px;
  }}
  .brand {{ font-size: 1.15rem; font-weight: 700; color: var(--gold); letter-spacing: 0.04em; }}
  .brand span {{ color: var(--green); }}
  .offline-pill {{
    font-size: 0.78rem; padding: 4px 10px; border-radius: 999px;
    background: #143326; color: #7be2b0; border: 1px solid #266147;
  }}
  .query-box {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 20px; margin-bottom: 20px;
  }}
  .query-label {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.1em; color: var(--muted); margin-bottom: 6px; }}
  .query-text {{ font-size: 1.12rem; font-weight: 600; }}
  .badge {{
    display: inline-block; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.06em;
    padding: 5px 12px; border-radius: 6px; margin-bottom: 14px;
  }}
  .badge-verified {{ background: #14532d; color: #ecfdf5; border: 1px solid #22c55e; }}
  .badge-abstain {{ background: #713f12; color: #fef9c3; border: 1px solid #eab308; }}
  .badge-blocked {{ background: #7f1d1d; color: #fef2f2; border: 1px solid #ef4444; }}
  .source-card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
    padding: 20px 24px; margin-bottom: 18px; border-left: 4px solid var(--border);
  }}
  .card-quran {{ border-left-color: var(--gold); }}
  .card-hadith {{ border-left-color: var(--green); }}
  .card-tafsir {{ border-left-color: var(--cyan); }}
  .card-fiqh {{ border-left-color: #c084fc; }}
  .card-header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 8px; margin-bottom: 12px;
  }}
  .card-type {{ font-size: 0.72rem; font-weight: 700; letter-spacing: 0.09em; color: var(--muted); }}
  .card-quran .card-type {{ color: var(--gold); }}
  .card-hadith .card-type {{ color: var(--green); }}
  .card-tafsir .card-type {{ color: var(--cyan); }}
  .card-ref {{ font-weight: 600; font-size: 0.92rem; }}
  .card-meta {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px; font-size: 0.84rem; color: var(--muted); }}
  .grade-badge {{
    background: #143827; color: #86efac; border: 1px solid #166534;
    border-radius: 6px; padding: 2px 9px; font-weight: 600; font-size: 0.8rem;
  }}
  .madhhab-badge {{
    background: #3b1d4e; color: #e9d5ff; border: 1px solid #7e22ce;
    border-radius: 6px; padding: 2px 9px; font-weight: 600; font-size: 0.8rem;
  }}
  .arabic-quran {{
    font-family: 'AmiriQuranLocal', 'AmiriLocal', 'Traditional Arabic', serif;
    font-size: 2.15rem;
    line-height: 2.35;
    text-align: right;
    color: #fffdf5;
    background: var(--surface-soft);
    border-radius: 10px;
    padding: 18px 22px;
    margin: 12px 0 16px;
  }}
  .arabic-hadith {{
    font-family: 'AmiriLocal', 'Traditional Arabic', serif;
    font-size: 1.55rem;
    line-height: 2.1;
    text-align: right;
    color: #f4f7f9;
    background: var(--surface-soft);
    border-radius: 10px;
    padding: 14px 18px;
    margin: 10px 0 14px;
  }}
  .translation-en {{
    font-size: 1.02rem;
    color: #dbe4ea;
    margin-top: 8px;
  }}
  .translation-ur {{
    font-family: 'NotoNastaliqLocal', 'Jameel Noori Nastaleeq', serif;
    font-size: 1.25rem;
    line-height: 2.3;
    text-align: right;
    color: #e8eef2;
    margin-top: 10px;
  }}
  .translator {{ font-size: 0.82rem; color: var(--muted); margin-top: 6px; font-family: system-ui, sans-serif; }}
  .answer-panel {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
    padding: 22px 26px; margin-top: 22px;
  }}
  .answer-panel p {{ margin: 0 0 12px; }}
  .answer-panel p.rtl-prose {{
    font-family: 'NotoNastaliqLocal', 'AmiriLocal', serif;
    font-size: 1.25rem; line-height: 2.25; text-align: right;
  }}
  .cite-chip {{
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 0.78em; padding: 1px 6px; border-radius: 4px;
    background: #1a2d36; color: #7dd3fc; border: 1px solid #2b4d5e;
  }}
  .telemetry {{
    display: flex; flex-wrap: wrap; gap: 16px; margin-top: 18px; padding-top: 14px;
    border-top: 1px solid var(--border); font-size: 0.82rem; color: var(--muted);
  }}
  hr {{ border: 0; border-top: 1px solid var(--border); margin: 16px 0; }}
</style>
</head>
<body>
  <div class="container">
    <div class="topbar">
      <div class="brand"><span>ISLAMIC AI</span> · Verified Offline Reader</div>
      <div class="offline-pill">100% Offline · Read-Only Canonical SQLite DB</div>
    </div>

    <div class="query-box">
      <div class="query-label">Question ({html.escape(result.detected_language.value.upper())})</div>
      <div class="query-text" {'dir="rtl"' if _is_rtl_block(result.query) else ''}>{html.escape(result.query)}</div>
    </div>

    <div class="answer-panel">
      <div class="badge {badge_cls}">{badge_text}</div>
      {answer_body_html}
      <div class="telemetry">
        <span><strong>Model:</strong> {html.escape(result.model_name)}</span>
        <span><strong>Citations:</strong> {html.escape(cites_text)}</span>
        <span><strong>Quran Verified:</strong> {v.quran_quotes_verified}/{v.quran_quotes_checked}</span>
        <span><strong>Hadith Grades OK:</strong> {v.hadith_gradings_preserved}</span>
        <span><strong>Speed:</strong> {result.tokens_per_second:.2f} tok/s</span>
        <span><strong>Latency:</strong> {result.latency_ms / 1000:.1f}s</span>
        <span><strong>RAM:</strong> {result.peak_ram_gb:.2f} GB</span>
      </div>
    </div>

    <h3 style="margin: 28px 0 12px; color: var(--muted); font-size: 0.82rem; letter-spacing: 0.1em; text-transform: uppercase;">
      Verified Canonical Sources (Directly from SQLite)
    </h3>
    {cards_html}
  </div>
</body>
</html>
"""
    out.write_text(page, encoding="utf-8")
    return out


def open_in_browser(path: Path) -> None:
    webbrowser.open(path.resolve().as_uri())
