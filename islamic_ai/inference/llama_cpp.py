"""Local llama.cpp / ik_llama.cpp inference adapter tuned for i7-4790K + 20GB DDR3."""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import psutil

from islamic_ai.config import HardwareBudget
from .base import GenerationConfig, InferenceBackend, InferenceResult


class LlamaCppServerBackend(InferenceBackend):
    """Manages a local loopback-only llama-server process (127.0.0.1) for GGUF models."""

    def __init__(
        self,
        server_exe: Path,
        model_path: Path,
        budget: HardwareBudget | None = None,
        host: str = "127.0.0.1",
        port: int = 8081,
        extra_args: list[str] | None = None,
    ) -> None:
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("Offline policy violation: llama-server must bind to loopback only.")
        self.server_exe = Path(server_exe)
        self.model_path = Path(model_path)
        self.budget = budget or HardwareBudget()
        self.host = host
        self.port = port
        self.extra_args = extra_args or []
        self._proc: subprocess.Popen[bytes] | None = None
        self.load_time_s: float = 0.0

    @property
    def model_name(self) -> str:
        return self.model_path.name

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def build_command(self) -> list[str]:
        cmd = [
            str(self.server_exe),
            "-m", str(self.model_path),
            "--host", self.host,
            "--port", str(self.port),
            "-t", str(self.budget.decode_threads),
            "-tb", str(self.budget.batch_threads),
            "-ub", str(self.budget.ubatch_size),
            "-c", str(self.budget.context_length),
            "-ctk", self.budget.kv_cache_type_k,
            "-ctv", self.budget.kv_cache_type_v,
            "--cache-reuse", "128",
        ]
        if self.budget.flash_attention:
            cmd.extend(["-fa", "on"])
        if not self.budget.use_mmap:
            cmd.append("--no-mmap")
        if self.budget.use_mlock:
            cmd.append("--mlock")
        cmd.extend(self.extra_args)
        return cmd

    def start(self, ready_timeout_s: float = 120.0) -> float:
        """Start local llama-server and wait until /health reports ok."""
        if self._proc and self._proc.poll() is None:
            return self.load_time_s
        if not self.server_exe.exists():
            raise FileNotFoundError(f"llama-server executable not found: {self.server_exe}")
        if not self.model_path.exists():
            raise FileNotFoundError(f"GGUF model file not found: {self.model_path}")

        t0 = time.perf_counter()
        self._proc = subprocess.Popen(
            self.build_command(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        deadline = t0 + ready_timeout_s
        with httpx.Client(timeout=2.0) as client:
            while time.perf_counter() < deadline:
                if self._proc.poll() is not None:
                    err = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
                    raise RuntimeError(f"llama-server exited prematurely ({self._proc.returncode}): {err[-600:]}")
                try:
                    r = client.get(f"{self.base_url}/health")
                    if r.status_code == 200:
                        self.load_time_s = time.perf_counter() - t0
                        return self.load_time_s
                except httpx.HTTPError:
                    pass
                time.sleep(0.4)
        self.unload()
        raise TimeoutError(f"llama-server failed to become ready within {ready_timeout_s}s.")

    def unload(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    def _process_ram_gb(self) -> float:
        if not self._proc or self._proc.poll() is not None:
            return 0.0
        try:
            rss = psutil.Process(self._proc.pid).memory_info().rss
            return round(rss / (1024**3), 3)
        except psutil.Error:
            return 0.0

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        config: GenerationConfig | None = None,
    ) -> InferenceResult:
        cfg = config or GenerationConfig()
        if not self._proc or self._proc.poll() is not None:
            self.start()

        payload = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": cfg.max_tokens,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "repeat_penalty": cfg.repeat_penalty,
            "cache_prompt": cfg.cache_prompt,
        }
        if cfg.stop_sequences:
            payload["stop"] = cfg.stop_sequences

        t0 = time.perf_counter()
        with httpx.Client(timeout=600.0) as client:
            resp = client.post(f"{self.base_url}/v1/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
        total_ms = (time.perf_counter() - t0) * 1000.0

        text = data["choices"][0]["message"]["content"]
        timings = data.get("timings", {})
        usage = data.get("usage", {})
        prompt_ms = float(timings.get("prompt_ms", 0.0))
        prompt_tps = float(timings.get("prompt_per_second", 0.0))
        decode_tps = float(timings.get("predicted_per_second", 0.0))
        cached_n = int(timings.get("cache_n", 0))

        return InferenceResult(
            text=text,
            model_name=self.model_name,
            prompt_tokens=int(usage.get("prompt_tokens", timings.get("prompt_n", 0))),
            cached_tokens=cached_n,
            completion_tokens=int(usage.get("completion_tokens", timings.get("predicted_n", 0))),
            ttft_ms=round(prompt_ms, 2),
            prompt_eval_tps=round(prompt_tps, 2),
            decode_tps=round(decode_tps, 2),
            total_latency_ms=round(total_ms, 2),
            peak_ram_gb=self._process_ram_gb(),
        )

    def stream_generate(
        self,
        system_prompt: str,
        user_prompt: str,
        config: GenerationConfig | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> InferenceResult:
        """Stream SSE completion tokens from loopback llama-server while collecting timings."""
        cfg = config or GenerationConfig()
        if not self._proc or self._proc.poll() is not None:
            self.start()

        payload = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": cfg.max_tokens,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "repeat_penalty": cfg.repeat_penalty,
            "cache_prompt": cfg.cache_prompt,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if cfg.stop_sequences:
            payload["stop"] = cfg.stop_sequences

        chunks: list[str] = []
        timings: dict = {}
        usage: dict = {}
        t0 = time.perf_counter()
        first_token_time: float | None = None

        with httpx.Client(timeout=600.0) as client:
            with client.stream("POST", f"{self.base_url}/v1/chat/completions", json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    try:
                        event = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if event.get("timings"):
                        timings = event["timings"]
                    if event.get("usage"):
                        usage = event["usage"]
                    choices = event.get("choices") or []
                    if choices:
                        delta = (choices[0].get("delta") or {}).get("content") or ""
                        if delta:
                            if first_token_time is None:
                                first_token_time = time.perf_counter()
                            chunks.append(delta)
                            if on_token:
                                on_token(delta)

        t_end = time.perf_counter()
        total_ms = (t_end - t0) * 1000.0
        full_text = "".join(chunks)

        ttft_ms = float(timings.get("prompt_ms", 0.0))
        if ttft_ms <= 0.0 and first_token_time is not None:
            ttft_ms = (first_token_time - t0) * 1000.0

        completion_tokens = int(usage.get("completion_tokens", timings.get("predicted_n", len(chunks))))
        decode_tps = float(timings.get("predicted_per_second", 0.0))
        if decode_tps <= 0.0 and first_token_time is not None and t_end > first_token_time and completion_tokens > 0:
            decode_tps = completion_tokens / (t_end - first_token_time)

        return InferenceResult(
            text=full_text,
            model_name=self.model_name,
            prompt_tokens=int(usage.get("prompt_tokens", timings.get("prompt_n", 0))),
            cached_tokens=int(timings.get("cache_n", 0)),
            completion_tokens=completion_tokens,
            ttft_ms=round(ttft_ms, 2),
            prompt_eval_tps=round(float(timings.get("prompt_per_second", 0.0)), 2),
            decode_tps=round(decode_tps, 2),
            total_latency_ms=round(total_ms, 2),
            peak_ram_gb=self._process_ram_gb(),
        )
