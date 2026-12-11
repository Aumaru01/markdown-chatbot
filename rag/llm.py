"""LLM: the model is loaded in this process with vllm.LLM (no server / HTTP).

  llm = make_llm(cfg["llm"]); llm.load()
  llm.chat(messages, max_tokens=None, temperature=None) -> str
"""
import logging
import os
import re
import site
import threading
from pathlib import Path

log = logging.getLogger(__name__)
THINK_RE = re.compile(r"<think>.*?</think>", re.S)

# loaded model, shared by every LocalLLM in this process (loaded once)
MODEL_STATE: dict = {"llm": None, "tokenizer": None, "model_path": None}
_LOAD_LOCK = threading.Lock()


def _clean(text: str) -> str:
    return THINK_RE.sub("", text or "").strip()  # strip reasoning blocks (Qwen3, DeepSeek-R1, ...)


def _prepare_vllm_env(multiprocessing: bool) -> None:
    """Must run before vLLM starts.
    - put pip-installed CUDA libs (nvidia/cu*/lib) on LD_LIBRARY_PATH: child processes
      (vLLM engine core, humming's NVRTC compiler) need it to dlopen libnvrtc-builtins.so
    - VLLM_ENABLE_V1_MULTIPROCESSING=0 keeps the engine inside this process
      (no spawn -> app.py is not re-imported, simpler shutdown)"""
    libs = []
    for sp in site.getsitepackages():
        libs += sorted(str(p) for p in Path(sp).glob("nvidia/cu*/lib") if p.is_dir())
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    new = [p for p in libs if p not in cur.split(os.pathsep)]
    if new:
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(new + ([cur] if cur else []))
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "1" if multiprocessing else "0")


class LocalLLM:
    """vllm.LLM running inside this process."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._gen_lock = threading.Lock()  # vllm.LLM is not thread-safe (Gradio uses threads)

    @property
    def loaded(self) -> bool:
        return MODEL_STATE["llm"] is not None

    def load(self) -> None:
        """Load the model once (later calls are no-ops)."""
        with _LOAD_LOCK:
            if MODEL_STATE["llm"] is not None:
                return
            model_path = self.cfg["model_path"]
            if not Path(model_path).exists():
                raise FileNotFoundError(f"ไม่พบโมเดลที่ path: {model_path} (แก้ใน config.yaml -> llm.model_path)")
            lc = self.cfg
            _prepare_vllm_env(lc.get("multiprocessing", False))

            from transformers import AutoTokenizer
            from vllm import LLM

            kwargs = dict(
                model=model_path,
                quantization=lc.get("quantization"),
                dtype=lc.get("dtype", "auto"),
                gpu_memory_utilization=lc.get("gpu_memory_utilization", 0.85),
                max_model_len=lc.get("max_model_len", 8192),
                tensor_parallel_size=lc.get("tensor_parallel_size", 1),
                trust_remote_code=lc.get("trust_remote_code", True),
                enforce_eager=lc.get("enforce_eager", True),  # ลดการกิน VRAM ล่วงหน้า (ไม่ทำ CUDA graph)
                **(lc.get("extra") or {}),
            )
            if lc.get("seed") is not None:
                kwargs["seed"] = lc["seed"]  # random seed ของ engine (ไม่ใส่ = ค่า default ของ vLLM)
            log.info("loading LLM in-process: %s", {k: v for k, v in kwargs.items() if k != "model"} | {"model": model_path})
            llm = LLM(**kwargs)
            tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=kwargs["trust_remote_code"])
            MODEL_STATE.update(llm=llm, tokenizer=tokenizer, model_path=model_path)
            log.info("LLM loaded")

    def chat(self, messages: list[dict], max_tokens: int | None = None,
             temperature: float | None = None) -> str:
        self.load()
        from vllm import SamplingParams

        params = SamplingParams(
            temperature=self.cfg.get("temperature", 0.1) if temperature is None else temperature,
            max_tokens=max_tokens or self.cfg.get("max_tokens", 1024),
            # fixed per-request seed: same prompt -> same answer, even when temperature > 0
            seed=self.cfg.get("seed"),
        )
        with self._gen_lock:
            out = MODEL_STATE["llm"].chat(messages, params, use_tqdm=False)
        return _clean(out[0].outputs[0].text)


def make_llm(cfg: dict) -> LocalLLM:
    return LocalLLM(cfg)
