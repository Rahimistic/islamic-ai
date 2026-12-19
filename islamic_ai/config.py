"""Hardware-aware, strictly offline configuration for Islamic AI."""

from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent.parent


class HardwareBudget(BaseModel):
    """Resource limits empirically tuned for i7-4790K (4C/8T) + 20GB DDR3-1600 Flex Mode."""

    physical_cores: int = Field(default=4, ge=1)
    decode_threads: int = Field(default=8, ge=1, description="Empirically fastest on IQ3_XXS MoE (+38.4% vs -t 4).")
    batch_threads: int = Field(default=8, ge=1, description="Empirically fastest for pp512 prefill (+19.8% vs -t 4).")
    ubatch_size: int = Field(default=512, ge=64, le=2048)
    max_working_set_ram_gb: float = Field(default=14.5, gt=1.0)
    kv_cache_type_k: str = Field(default="q8_0")
    kv_cache_type_v: str = Field(default="q8_0")
    flash_attention: bool = Field(default=True)
    use_mmap: bool = Field(default=True)
    use_mlock: bool = Field(default=False)  # Never starve Windows 11 OS memory
    context_length: int = Field(default=8192, ge=1024)
    sequential_model_loading: bool = Field(
        default=True,
        description="Unload embedder/reranker during large MoE decode to prevent pagefile thrashing.",
    )


class OfflinePaths(BaseModel):
    """Local filesystem paths (NVMe C:\\AI for active runtime & DBs)."""

    root: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    indexes_dir: Path = BASE_DIR / "indexes"
    models_dir: Path = BASE_DIR / "models"
    runtime_dir: Path = BASE_DIR / "runtime" / "llama-cpp"
    db_path: Path = BASE_DIR / "data" / "islamic_knowledge.db"
    faiss_index_path: Path = BASE_DIR / "indexes" / "knowledge.faiss"
    faiss_meta_path: Path = BASE_DIR / "indexes" / "knowledge.meta.json"
    bench_results_dir: Path = BASE_DIR / "bench" / "results"

    def ensure_dirs(self) -> None:
        for d in (
            self.data_dir,
            self.indexes_dir,
            self.models_dir,
            self.bench_results_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


class IntegrityPolicy(BaseModel):
    """Non-negotiable verification thresholds for the Evidence Integrity Engine."""

    require_approved_sources_only: bool = True
    require_exact_quran_match: bool = True
    require_hadith_grading_attribution: bool = True
    forbid_ungrounded_citations: bool = True
    min_evidence_score_for_answer: float = 0.25
    min_evidence_items_for_answer: int = 1


class AppConfig(BaseModel):
    """Top-level strictly offline configuration."""

    offline_only: bool = True
    hardware: HardwareBudget = Field(default_factory=HardwareBudget)
    paths: OfflinePaths = Field(default_factory=OfflinePaths)
    integrity: IntegrityPolicy = Field(default_factory=IntegrityPolicy)
    llama_server_host: str = "127.0.0.1"  # Loopback only — never bind external network
    llama_server_port: int = 8081
