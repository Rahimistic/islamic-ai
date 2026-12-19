"""Abstract inference interface so LLMs and runtimes can be swapped without touching KnowledgeDB."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from pydantic import BaseModel, Field


class GenerationConfig(BaseModel):
    max_tokens: int = Field(default=1024, ge=64, le=8192)
    temperature: float = Field(default=0.15, ge=0.0, le=1.5)
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)
    repeat_penalty: float = Field(default=1.08, ge=1.0, le=1.5)
    cache_prompt: bool = Field(default=True, description="Reuse KV cache for shared system prompt prefix.")
    stop_sequences: list[str] = Field(default_factory=list)


class InferenceResult(BaseModel):
    text: str
    model_name: str
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: float = 0.0
    prompt_eval_tps: float = 0.0
    decode_tps: float = 0.0
    total_latency_ms: float = 0.0
    peak_ram_gb: float = 0.0


class InferenceBackend(ABC):
    """Model-agnostic local inference interface."""

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        config: GenerationConfig | None = None,
    ) -> InferenceResult: ...

    def stream_generate(
        self,
        system_prompt: str,
        user_prompt: str,
        config: GenerationConfig | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> InferenceResult:
        """Stream generated text chunks to on_token when supported; defaults to generate()."""
        res = self.generate(system_prompt, user_prompt, config)
        if on_token and res.text:
            on_token(res.text)
        return res

    def unload(self) -> None:
        """Optional hook to release model RAM during sequential memory orchestration."""
