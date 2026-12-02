"""Disk cache for DeepSeek-V4.1 Engram compressed token map (DSV41_ENGRAM_TOKMAP_CACHE=1).

Avoids loading AutoTokenizer and scanning the full 129,280-token vocabulary on both
TP worker ranks on every cold boot, saving wall time and host UMA RSS while producing
bitwise-identical EngramHash buffers.
"""

from __future__ import annotations

import functools
import hashlib
import os
import tempfile
from pathlib import Path

ENV_FLAG = "DSV41_ENGRAM_TOKMAP_CACHE"
ENV_CACHE_DIR = "DSV41_JIT_CACHE_DIR"
DEFAULT_CACHE_DIR = "/cache/jit/dsv41"
LOG_HIT = "dsv41: engram tokmap cache hit"
LOG_SAVED = "dsv41: engram tokmap cache saved"


def enabled(env: dict[str, str] | None = None) -> bool:
    src = os.environ if env is None else env
    return src.get(ENV_FLAG, "1").strip() not in ("", "0", "false", "False")


def cache_dir(env: dict[str, str] | None = None) -> Path:
    src = os.environ if env is None else env
    raw = src.get(ENV_CACHE_DIR, "").strip() or DEFAULT_CACHE_DIR
    return Path(raw)


def cache_key(tokenizer_ref: str, revision: str | None, compressed_vocab_size: int) -> str:
    h = hashlib.sha256()
    h.update(b"engram_tokmap_v1\0")
    h.update(str(tokenizer_ref).encode("utf-8"))
    h.update(b"\0")
    h.update(str(revision or "").encode("utf-8"))
    h.update(b"\0")
    h.update(str(int(compressed_vocab_size)).encode("utf-8"))
    tok_dir = Path(str(tokenizer_ref))
    if tok_dir.is_dir():
        for fname in ("tokenizer.json", "tokenizer_config.json"):
            fpath = tok_dir / fname
            if fpath.is_file():
                h.update(b"\0")
                h.update(fname.encode("utf-8"))
                h.update(b"\0")
                with fpath.open("rb") as f:
                    while True:
                        chunk = f.read(1 << 20)
                        if not chunk:
                            break
                        h.update(chunk)
    return h.hexdigest()


def cache_path(key: str, env: dict[str, str] | None = None) -> Path:
    return cache_dir(env) / f"engram_tokmap_{key[:16]}.pt"


def _try_load(path: Path, expected_key: str, expected_vocab_size: int, pad_token_id: int):
    import torch

    if not path.is_file():
        return None
    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("key") != expected_key:
        return None
    if int(payload.get("vocab_size", -1)) != int(expected_vocab_size):
        return None
    tok_map = payload.get("token_map")
    if not isinstance(tok_map, torch.Tensor) or tok_map.dtype != torch.int32 or tok_map.ndim != 1:
        return None
    if tok_map.numel() <= pad_token_id or pad_token_id < 0:
        return None
    return tok_map.contiguous()


def _atomic_save(path: Path, key: str, vocab_size: int, token_map) -> bool:
    import torch

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".engram_tokmap_", suffix=".tmp", dir=str(path.parent))
        os.close(fd)
        try:
            torch.save(
                {
                    "key": key,
                    "vocab_size": int(vocab_size),
                    "token_map": token_map.detach().cpu().to(torch.int32).contiguous(),
                },
                tmp,
            )
            os.replace(tmp, str(path))
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return False
        return True
    except Exception:
        return False


def install(engram_mod=None, env: dict[str, str] | None = None) -> str:
    if not enabled(env):
        return "off"
    if engram_mod is None:
        import vllm.models.deepseek_v4_1.common.engram as engram_mod  # type: ignore

    cls = engram_mod.NgramHashState
    if getattr(cls.__init__, "_dsv41_tokmap_cache", False):
        return "already installed"

    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def wrapped_init(self, vllm_config, layout, swa_cache_module):
        if not enabled(env):
            return orig_init(self, vllm_config, layout, swa_cache_module)
        model_config = vllm_config.model_config
        key = cache_key(model_config.tokenizer, model_config.revision, layout.compressed_vocab_size)
        cpath = cache_path(key, env)
        tok_map = _try_load(cpath, key, layout.compressed_vocab_size, layout.pad_token_id)
        if tok_map is not None:
            import torch

            super(cls, self).__init__()
            self.layout = layout
            self.swa_cache_module = swa_cache_module
            self.block_size = swa_cache_module.block_size
            self.lookback_depth = layout.max_ngram_size - 1
            self.use_slot_cache = not vllm_config.use_v2_model_runner
            self._cache = None
            self._kv_cache_ref = None
            self.pad_id = int(tok_map[layout.pad_token_id].item())
            primes = torch.tensor(layout.primes)
            target_device = getattr(primes, "device", None)
            if target_device is None and hasattr(torch, "get_default_device"):
                target_device = torch.get_default_device()
            if target_device is not None:
                tok_map = tok_map.to(device=target_device)
            multipliers = engram_mod.compute_hash_multipliers(
                layout.layer_ids, layout.max_ngram_size, layout.compressed_vocab_size
            )
            self.register_buffer("token_map", tok_map, persistent=False)
            self.register_buffer("primes", primes, persistent=False)
            self.register_buffer("offsets", layout.offsets, persistent=False)
            self.register_buffer("multipliers", multipliers, persistent=False)
            print(
                f"{LOG_HIT} ({tok_map.numel()} -> {layout.compressed_vocab_size} ids, {cpath})",
                flush=True,
            )
            return None

        orig_init(self, vllm_config, layout, swa_cache_module)
        if _atomic_save(cpath, key, layout.compressed_vocab_size, self.token_map):
            print(f"{LOG_SAVED} ({cpath})", flush=True)
        return None

    wrapped_init._dsv41_tokmap_cache = True
    cls.__init__ = wrapped_init
    return "armed"
