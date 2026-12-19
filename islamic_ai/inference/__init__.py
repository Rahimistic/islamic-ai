"""Modular local inference backends (model-agnostic, 100% offline)."""

from .base import GenerationConfig, InferenceBackend, InferenceResult
from .llama_cpp import LlamaCppServerBackend
from .mock import GroundedMockBackend

__all__ = [
    "GenerationConfig",
    "GroundedMockBackend",
    "InferenceBackend",
    "InferenceResult",
    "LlamaCppServerBackend",
]
