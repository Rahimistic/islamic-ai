"""Deterministic offline mock backend for pipeline and verifier testing."""

from __future__ import annotations

import re

from .base import GenerationConfig, InferenceBackend, InferenceResult


class GroundedMockBackend(InferenceBackend):
    """Echoes structured citations and texts from the Evidence Packet for deterministic tests."""

    def __init__(self, inject_fabricated_citation: bool = False, omit_hadith_grade: bool = False) -> None:
        self.inject_fabricated_citation = inject_fabricated_citation
        self.omit_hadith_grade = omit_hadith_grade

    @property
    def model_name(self) -> str:
        return "mock-grounded-backend"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        config: GenerationConfig | None = None,
    ) -> InferenceResult:
        # Parse evidence blocks from user_prompt to build a faithful grounded summary
        blocks = re.findall(
            r"--- EVIDENCE \[(?P<cid>[^\]]+)\] ---\n(?P<body>.*?)(?=\n--- EVIDENCE |\n=== END EVIDENCE ===)",
            user_prompt,
            flags=re.DOTALL,
        )
        lines: list[str] = ["Based strictly on the approved Islamic sources retrieved:"]
        for cid, body in blocks:
            body_clean = body.strip()
            if self.omit_hadith_grade:
                body_clean = re.sub(r"Gradings:.*", "", body_clean)
            lines.append(f"\n[{cid}]\n{body_clean}")
        if self.inject_fabricated_citation:
            lines.append("\nFurthermore, see fabricated reference [H:bukhari:99999].")
        return InferenceResult(
            text="\n".join(lines),
            model_name=self.model_name,
            prompt_tokens=len(user_prompt.split()),
            completion_tokens=len("\n".join(lines).split()),
            ttft_ms=1.0,
            decode_tps=500.0,
            total_latency_ms=2.0,
            peak_ram_gb=0.1,
        )
