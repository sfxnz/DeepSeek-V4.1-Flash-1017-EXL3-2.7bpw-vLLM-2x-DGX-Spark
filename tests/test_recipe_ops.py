#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import os
import re
import socket
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PINNED_FROM = (
    "vllm/vllm-openai:deepseekv41-flash-0909@"
    "sha256:d84a123255b822fc22508635218000187221794f59c0694c33b0650d1e377d58"
)


def _read(rel: str) -> str:
    return (ROOT / rel).read_text()


def _env(**extra: str) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("FORCE_UNSAFE_CTX", None)
    env.pop("FORCE_UNSAFE_ENGRAM", None)
    env.pop("FORCE_UNSAFE_QUANT", None)
    env.pop("VALIDATE_ONLY", None)
    env.pop("RESOLVE_SNAPSHOT_ONLY", None)
    # Tests run the real stop.sh with the real docker (with a made-up CONTAINER_NAME); stop.sh also removes the
    # gateway by name, so the default name would remove a live serve's gateway.
    env["GATEWAY_CONTAINER_NAME"] = "dsv41-ops-test-gateway"
    env.update(extra)
    return env


def _script(rel: str) -> list[str]:
    return [str(ROOT / rel)]


def _run_sh(**extra: str) -> subprocess.CompletedProcess[str]:
    env = _env(**extra)
    env["VALIDATE_ONLY"] = "1"
    return subprocess.run(
        _script("run.sh"),
        check=False,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        env=env,
    )


def _func_body(src: str, name: str) -> str:
    m = re.search(rf"^{name}\(\) \{{(.*?)^\}}", src, re.M | re.S)
    if m is None:
        raise AssertionError(f"missing function {name}")
    return m.group(1)


def _load_tool(rel: str, name: str):
    path = ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"cannot load {rel}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HUB_MODEL = "sfxnz/DeepSeek-V4.1-Flash-1017-EXL3"
HUB_REV = "2.7bpw-mcg-hq"
SERVED_NAME = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
IMAGE_TAG = "dsv41-flash-exl3-sm121:e22-perf7"
PROMOTED_BOOT = "results/2026-12-03-1017-perf7/boot.sh"  # perf7 defaults; earlier results/ stay as history
RELEASE_KV_CACHE_MEMORY = "8589934592"  # 8.0 GiB (3.04M KV tokens, 4x256K soak verified)
HUB_DIRNAME = "models--sfxnz--DeepSeek-V4.1-Flash-1017-EXL3"
HUB_PACK_URL = "https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3"
DEFAULTS_BEGIN = (
    "<!-- BEGIN generated defaults from recipe.yaml — edit recipe.yaml and run kit/render.py -->"
)
DEFAULTS_END = "<!-- END generated defaults -->"


def _recipe() -> dict:
    return yaml.load((ROOT / "recipe.yaml").read_text(), Loader=yaml.BaseLoader)


def _generated_defaults() -> str:
    text = _read("README.md")
    start = text.find(DEFAULTS_BEGIN)
    stop = text.find(DEFAULTS_END)
    if start < 0 or stop < 0 or stop <= start:
        raise AssertionError("README.md is missing generated defaults markers")
    return text[start:stop]


def _defaults_row(setting: str) -> str:
    prefix = f"| {setting} |"
    for line in _generated_defaults().splitlines():
        if line.startswith(prefix):
            return line
    raise AssertionError(f"missing generated defaults row {setting!r}")


def _hub(cache: Path) -> Path:
    return cache / "hub" / HUB_DIRNAME


def _resolve(hf_cache: str, **extra: str) -> subprocess.CompletedProcess[str]:
    env = _env(**extra)
    env.pop("VALIDATE_ONLY", None)
    env["RESOLVE_SNAPSHOT_ONLY"] = "1"
    env["HF_CACHE"] = hf_cache
    env["MODEL"] = extra.get("MODEL", HUB_MODEL)
    env["SNAPSHOT_SHA"] = extra.get("SNAPSHOT_SHA", HUB_REV)
    return subprocess.run(
        _script("run.sh"),
        check=False,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        env=env,
    )


def _bash_array(name: str) -> list[str]:
    run = _read("run.sh")
    m = re.search(rf"^\s*{name}=\((.*?)^\s*\)", run, re.M | re.S)
    if m is None:
        raise AssertionError(f"run.sh has no {name}=( ... ) array")
    return m.group(1).split()


def _forward_envs() -> dict[str, str]:
    """FORWARD_ENVS in run.sh as {NAME: default}."""
    return dict(item.split("=", 1) for item in _bash_array("FORWARD_ENVS"))


def _worker_config() -> list[str]:
    return _bash_array("worker_config")


def _gateway_envs() -> list[str]:
    """GATEWAY_ENVS in run.sh: the API gateway container's env names."""
    return _bash_array("GATEWAY_ENVS")


# Env names read under docker/patch/ that are deliberately NOT forwarded.
PATCH_ENV_NOT_FORWARDED = {
    "DSV41_VL_MODEL_PATH": "g8_stream_feed install-time path override (offline tests), not a serve knob",
    "NCCL_GRAPH_MIXING_SUPPORT": "written by nccl_eager_twin only when its twin is armed; alone it is unsafe here",
    "DSV41_SKIP_SITECUSTOMIZE": "internal escape hatch for subprocesses/tools that must bypass sitecustomize",
}
# Forwarded names nothing under docker/patch/ reads: vLLM, vllm_exl3 or NCCL read them.
FORWARDED_ENGINE_ENVS = {
    "VLLM_EXL3_MOE_KERNEL",
    "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB",
    "VLLM_MAX_STOP_STRINGS",
    "VLLM_USE_BREAKABLE_CUDAGRAPH",
    "VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN",
    "MM_ENCODER_TP_MODE",
    "NCCL_MIN_NCHANNELS",
    "NCCL_MAX_NCHANNELS",
    "NCCL_NTHREADS",
    "NCCL_BUFFSIZE",
    "NCCL_LL128_BUFFSIZE",
    "NCCL_PROTO",
    "NCCL_LAUNCH_CACHE",
    "NCCL_CROSS_NIC",
    "NCCL_IB_MERGE_NICS",
}
_ENV_READ = re.compile(
    r"""(?:environ\.get|getenv|env\.get)\(\s*\\?["']([A-Z][A-Z0-9_]*)\\?["']"""
    r"""|environ\[\s*\\?["']([A-Z][A-Z0-9_]*)"""
    r"""|\\?["']([A-Z][A-Z0-9_]*)\\?["']\s+(?:not\s+)?in\s+[\w.]*environ"""
    r"""|^\w*ENV\w*\s*=\s*["']([A-Z][A-Z0-9_]*)["']""",
    re.M,
)


def _patch_env_reads(subdir: str = "docker/patch") -> set[str]:
    names = set()
    for path in (ROOT / subdir).glob("*.py"):
        for m in _ENV_READ.finditer(path.read_text()):
            names.add(next(g for g in m.groups() if g))
    return names


def _harness():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_sh_harness as h

    return h.container_env, h.dry_run, h.image_and_args


class EnvForwardingTests(unittest.TestCase):
    """Other packages extend FORWARD_ENVS in run.sh; these keep it honest."""

    def test_every_patch_env_read_is_forwarded(self) -> None:
        reads = _patch_env_reads()
        self.assertIn("DSV41_ENGRAM_WILLNEED", reads)
        self.assertIn("DSV41_ENGRAM_WILLNEED_MIN_ROWS", reads)
        self.assertIn("DSV41_ENGRAM_GATHER_V2_MAX_ROWS", reads)
        self.assertIn("LANGUAGE_MODEL_ONLY", reads)
        self.assertIn("DSV41_LMHEAD_MXFP8", reads)
        missing = sorted(reads - set(_forward_envs()) - set(PATCH_ENV_NOT_FORWARDED))
        self.assertEqual(missing, [], "add these to FORWARD_ENVS in run.sh")

    def test_forwarded_names_are_read_by_something(self) -> None:
        dead = sorted(set(_forward_envs()) - _patch_env_reads() - FORWARDED_ENGINE_ENVS)
        self.assertEqual(dead, [], "nothing reads these; drop them or name the reader")

    def test_forward_envs_are_unique(self) -> None:
        names = [item.split("=", 1)[0] for item in _bash_array("FORWARD_ENVS")]
        self.assertEqual(len(names), len(set(names)))

    def test_gateway_envs_are_what_the_gateway_reads(self) -> None:
        """GATEWAY_ENVS lists every env gateway/*.py reads, and only those; they reach the gateway alone."""
        reads = _patch_env_reads("gateway")
        self.assertEqual(reads, {"DSV41_GATEWAY_UPSTREAM", "DSV41_GATEWAY_MAX_MODEL_LEN", "DSV41_GATEWAY_STRICT",
                                 "DSV41_GATEWAY_BLOCK_PRIVATE_URLS"})
        self.assertEqual(sorted(_gateway_envs()), sorted(reads), "GATEWAY_ENVS in run.sh lists what gateway/*.py reads")
        self.assertEqual(reads & set(_forward_envs()), set(), "the vLLM ranks never get the gateway's env")
        container_env, dry_run, _ = _harness()
        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        self.assertEqual(set(container_env(res["gateway"])),
                         reads | {"PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "MALLOC_MMAP_THRESHOLD_"})
        for role in ("head", "worker"):
            self.assertEqual(reads & set(container_env(res[role])), set(), role)

    def test_every_recipe_knob_reaches_the_worker(self) -> None:
        # NUM_SPECULATIVE_TOKENS_PER_BATCH: the head turns it into SPEC_CONFIG and COMPILATION_CONFIG.
        head_only = {"WORKER_HOST", "ORCHESTRATE", "AUDIT", "WARMUP", "NUM_SPECULATIVE_TOKENS_PER_BATCH"}
        # The API gateway's container runs on the head only.
        head_only |= {"GATEWAY_CONTAINER_NAME", "GATEWAY_MEMORY", "GATEWAY_WHEEL_URL", "GATEWAY_WHEEL_SHA256"}
        head_only |= set(_gateway_envs())
        reach = set(_worker_config()) | set(_forward_envs())
        missing = sorted(set(_recipe()["serve"]["env"]) - reach - head_only)
        self.assertEqual(missing, [])

    def test_dry_run_head_and_worker_get_the_same_env(self) -> None:
        container_env, dry_run, image_and_args = _harness()

        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        head, worker = container_env(res["head"]), container_env(res["worker"])
        self.assertNotEqual(head.pop("VLLM_HOST_IP"), worker.pop("VLLM_HOST_IP"))
        self.assertEqual(head, worker)
        for name, default in _forward_envs().items():
            if default:
                self.assertEqual(head.get(name), default, name)
        self.assertNotIn("HF_TOKEN", head)
        (_, head_args), (_, worker_args) = image_and_args(res["head"]), image_and_args(res["worker"])
        self.assertIn("--headless", worker_args)
        head_tail = list(head_args[head_args.index("--max-model-len") :])
        worker_tail = list(worker_args[worker_args.index("--max-model-len") :])
        # Headless worker sets --mm-processor-cache-gb 0 to reclaim unused processor RAM; all other serve args match.
        self.assertEqual(head_tail[head_tail.index("--mm-processor-cache-gb") + 1], "0.25")
        self.assertEqual(worker_tail[worker_tail.index("--mm-processor-cache-gb") + 1], "0")
        worker_tail[worker_tail.index("--mm-processor-cache-gb") + 1] = "0.25"
        self.assertEqual(head_tail, worker_tail)

    def test_patch_strict_is_forwarded_to_both_ranks(self) -> None:
        container_env, dry_run, _ = _harness()
        self.assertEqual(_forward_envs()["DSV41_PATCH_STRICT"], "1")
        res = dry_run()
        for role in ("head", "worker"):
            self.assertEqual(container_env(res[role])["DSV41_PATCH_STRICT"], "1", role)
        res = dry_run(DSV41_PATCH_STRICT="0")
        for role in ("head", "worker"):
            self.assertEqual(container_env(res[role])["DSV41_PATCH_STRICT"], "0", role)

    def test_dry_run_forwards_overrides_and_quoted_values(self) -> None:
        container_env, dry_run, image_and_args = _harness()

        extra = '--override-generation-config {"note":"it\'s"} --enable-prompt-tokens-details'
        with tempfile.TemporaryDirectory() as patch_dir:
            res = dry_run(
                DSV41_PATCH_DIR=patch_dir,
                DSV41_ENGRAM_GATHER_V2_MAX_ROWS="256",
                NCCL_NTHREADS="128",
                EXTRA_ARGS=extra,
            )
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        self.assertTrue(
            any(cmd[-4:] == ["-q", "-r", patch_dir, "dryrun-no-such-host:.cache/dsv41-patch"] for cmd in res["scp"]),
            res["scp"],
        )
        for role in ("head", "worker"):
            env = container_env(res[role])
            self.assertEqual(env["DSV41_ENGRAM_GATHER_V2_MAX_ROWS"], "256", role)
            self.assertEqual(env["DSV41_ENGRAM_WILLNEED"], "1", role)  # on since round 34 (s4 E1)
            self.assertEqual(env["DSV41_ENGRAM_WILLNEED_MIN_ROWS"], "512", role)
            self.assertEqual(env["NCCL_NTHREADS"], "128", role)
            _, args = image_and_args(res[role])
            self.assertEqual(
                args[-3:],
                ["--override-generation-config", '{"note":"it\'s"}', "--enable-prompt-tokens-details"],
                role,
            )

    def test_dual_rail_nccl_env_reaches_both_ranks(self) -> None:
        """dual-rail-nccl: rail-matched CROSS_NIC=0 and MERGE_NICS must match on both ranks."""
        container_env, dry_run, _ = _harness()

        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        for role in ("head", "worker"):
            env = container_env(res[role])
            self.assertEqual(env["NCCL_CROSS_NIC"], "0", role)
            self.assertNotIn("NCCL_IB_MERGE_NICS", env, role)
        res = dry_run(HCA="rocep1s0f1,roceP2p1s0f1", NCCL_CROSS_NIC="0", NCCL_IB_MERGE_NICS="0")
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        for role in ("head", "worker"):
            env = container_env(res[role])
            self.assertEqual(env["NCCL_IB_HCA"], "rocep1s0f1,roceP2p1s0f1", role)
            self.assertEqual(env["NCCL_CROSS_NIC"], "0", role)
            self.assertEqual(env["NCCL_IB_MERGE_NICS"], "0", role)


def _docker(res: dict, role: str, verb: str) -> list[list[str]]:
    return [c["argv"] for c in res["calls"] if c["tool"] == "docker" and c["role"] == role and c["argv"][:1] == [verb]]


def _call_index(res: dict, pred) -> int:
    for i, c in enumerate(res["calls"]):
        if pred(c):
            return i
    return -1


def _is_run(role: str):
    return lambda c: c["tool"] == "docker" and c["role"] == role and c["argv"][:1] == ["run"]


def _worker_log(res: dict) -> str:
    logs = [text for name, text in res["run_state"].items() if name.startswith("worker-")]
    return logs[0] if len(logs) == 1 else f"expected one worker-*.log, got {sorted(res['run_state'])}"


ENGAGED_LOG = "\n".join(
    [
        "(Worker_TP0 pid=1) dsv41: lm_head mxfp8 enabled (b12x, (64640, 5120))",
        "(Worker_TP0 pid=1) dsv41: engram prefetch v3 armed (ngram=4)",
        "(Worker_TP0 pid=1) [dsv41-drop-page-cache] dropped page cache of 48 shard files",
        "(Worker_TP0 pid=1) [woa-requant] fp8 einsum engaged: (4, 1024, 4096)",
        "(Worker_TP0 pid=1) INFO [breakable_cudagraph.py:290] Breakable CUDA graph enabled",
        "(Worker_TP0 pid=1) dsv41: engram gather v2 self-check bit-exact (r=120)",
        # Round 35 defaults (k3 round-3 kernel bundle)
        "(Worker_TP0 pid=1) dsv41: p2b coop dataflow kernel engaged (DSV41_P2B_COOP=2)",
        "(Worker_TP0 pid=1) dsv41: dense GEMV armed: qkv_a",
        "(Worker_TP0 pid=1) dsv41: mhc det engaged: target: 81 fn packed",
        "(Worker_TP0 pid=1) dsv41: mhc prefill fused self-check bit-exact (T=64)",
        "(Worker_TP0 pid=1) dsv41: engram native stage self-check bit-exact",
        "(Worker_TP0 pid=1) dsv41: engram early hash matches the stock hash",
        "(Worker_TP0 pid=1) dsv41: attention t2r dedup reuse bit-exact",
        "(Worker_TP0 pid=1) dsv41: swa metadata fused self-check bit-exact",
        "(Worker_TP0 pid=1) dsv41: swa metadata batched self-check bit-exact (groups 43, decode tokens 4, valid tokens False)",
        "(Worker_TP0 pid=1) dsv41: moe prep fused self-check bit-exact",
        "(Worker_TP0 pid=1) dsv41: candidate mask bounded self-check bit-exact",
        "(Worker_TP0 pid=1) dsv41: indexer weights_proj GEMV self-check bit-exact",
        # widen_p2b_kbits.py plugin line, one per routed-expert layer (the stub pack is K 2/2)
        "(Worker_TP0 pid=1) dsv41: exl3 routed experts K_gu/K_d=2/2 layer 0 (bits)",
        # 1017 chat-encoder parity (sitecustomize, every process)
        "dsv41: chat encoder 1017 parity engaged (encoding rewritten, tokenizer rewritten)",
        # api-parity 16-bit grayscale images, DSV41_IMAGE_16BIT_GRAY=1 (sitecustomize, every process)
        "dsv41: image 16-bit gray engaged (image.py rewritten, mm_preprocess.py rewritten)",
        # PR #60996 packed KV groups and the lazy indexer table (sitecustomize, every process)
        "dsv41: kv packed groups engaged (kv_cache_utils rewritten)",
        "dsv41: indexer expanded block table lazy engaged (indexer rewritten)",
        # perf2 prefill-moe: tensor-core routed-MoE prefill kernel, DSV41_MOE_PREFILL_TC=1 (each worker)
        "(Worker_TP0 pid=1) dsv41: moe prefill tc self-check ok (synthetic 256 rows vs stock: max_rel 0.000474, "
        "rms_rel 0.000825; K_gu/K_d 2/2; min rows 9, verify 2)",
        # perf2 engram-io: Engram prefill read-ahead, DSV41_ENGRAM_PREFILL_AHEAD=1 (each worker)
        "(Worker_TP0 pid=1) dsv41: engram prefill ahead armed (2 tables, read-ahead 8192 tokens = 96.0 MiB pinned "
        "at first use, threads=8, cpus=any, verify=4, dontneed=1, above 64 tokens)",
        # decoder replay, DSV41_DECODER_REPLAY_ROWS=2670 (every worker's model state)
        "(Worker_TP0 pid=1) dsv41: decoder replay armed (W=2670 exact (exact from 2414), cut=20)",
        # perf2 prefill-mem: empty-cache hold and the shared vllm_exl3 fat scratch (every process)
        "[dsv41-prefill-empty-cache] armed (threshold 8192 tokens, release when MemAvailable < 4.0 GiB; "
        "hold mid-prefill, release there below 3.0 GiB or on 150 MiB of pool growth the step peaks do not explain)",
        "dsv41: fat scratch shared engaged (one scratch set of 2048 rows for every row bucket and K)",
        # prefix-end fallback, DSV41_PREFIX_END_FALLBACK=1 (every process)
        "(EngineCore pid=1) dsv41: prefix-end fallback armed (SWA prefix-cache tails at b and b-128 for every reachable boundary b)",
        # prefix reply retention, DSV41_PREFIX_REPLY_RETAIN=1 (every process)
        "(EngineCore pid=1) dsv41: prefix reply retain armed (SWA blocks at or past the prompt end are cached as they fill)",
        # perf2 prefill-mem round 2: prefill transient cuts (model.py rewrite in every process; runtime patches)
        "dsv41: model loop release engaged (model.py rewritten)",
        "dsv41: attention out defer engaged (o_padded after the indexer above 64 eager rows)",
        "dsv41: engram post engaged (in place on, wkv rows full, above 64 eager rows, self-check 2 calls)",
        # perf2 dspark-adaptive: DSV41_DSPARK_ADAPTIVE=1 at k=5, the per-batch tiers' largest k (each worker)
        "(Worker_TP0 pid=1) dsv41: dspark adaptive verify armed (tau=0.15 verify_max=5 k=5, masking; "
        "masked rows reuse their anchor's experts in 40 MoE layers)",
        # perf2 decode levers: round-35 KP add-ons on since perf2 (every process / each worker)
        "dsv41: pm qos engaged: /dev/cpu_dma_latency <= 20 us, held by pid 1",
        "(Worker_TP0 pid=1) dsv41: engram wkv column-parallel self-check bit-exact (language_model.model.layers.1.engram.wkv: "
        "12800 of 25600 rows per rank, M 1/4/8/64)",
        "(Worker_TP0 pid=1) dsv41: mhc det overlap engaged: target: layer_input right after the post; prenorm GEMM + "
        "sinkhorn forked under the next all-reduce; split path bitwise equal to stock (fork and in place, T 1/4/16/24)",
        # perf2 c4-sched: DSV41_SCHED_PREFILL_CAP=2048, DSV41_SCHED_DECODE_STEPS=1 (sitecustomize, every process)
        "dsv41: sched prefill cap armed (cap 2048 tokens per prefilling request while the scheduler holds > 1 request; "
        "1 decode-only step(s) after each step that carried prefill while a request decodes)",
        # perf5 defaults: split NCCL graph/eager communicators + Blackwell MXFP4 DSpark MoE GEMV
        "(Worker_TP0 pid=1) dsv41: nccl eager twin engaged (graph maxCTAs=4)",
        "(Worker_TP0 pid=1) dsv41: dspark mxfp4 moe gemv armed (verify=1)",
        # perf7 Wave 1/2 startup + UMA + decode defaults
        "(Worker_TP0 pid=1) dsv41: fast weight load armed (O(1) dispatch, async mcg/copy, lazy inners + strided ptrs)",
        "dsv41: boot self-test cache: miss (full self-tests armed) sig=0123456789abcdef",
        "(Worker_TP0 pid=1) dsv41: dspark block2 worker armed (tau_b1=0.80, tau_b2_tok=0.00)",
        "(Worker_TP0 pid=1) dsv41: vision rank0-only: rank 0 owns full Vision+Aligner (local encode + RoCE broadcast)",
    ]
)
# The API gateway container's startup (gateway/dsv41_gateway.py LOG_ENGAGED, then uvicorn).
GATEWAY_LOG = (
    "dsv41-gateway: engaged deepseek-recipe 0.2.0 upstream=http://127.0.0.1:8001 model=deepseek-ai/DeepSeek-V4.1-Flash-1017\n"
    "INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)"
)


class OrchestrationTests(unittest.TestCase):
    """run.sh two-node flow with docker/ssh stubbed (tests/run_sh_harness.py)."""

    def test_preflight_both_nodes_before_any_container(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        preflight = _call_index(res, lambda c: c["tool"] == "ssh" and "PREFLIGHT_ONLY=1" in " ".join(c["argv"]))
        head_image = _call_index(res, lambda c: c["tool"] == "docker" and c["role"] == "head" and c["argv"][:2] == ["image", "inspect"])
        worker_run, head_run = _call_index(res, _is_run("worker")), _call_index(res, _is_run("head"))
        self.assertTrue(0 <= head_image < preflight < worker_run < head_run, (head_image, preflight, worker_run, head_run))
        self.assertEqual(_docker(res, "worker", "rm"), [], "a good boot must not remove the worker")
        self.assertEqual(res["run_state"].get("worker_host", "").strip(), "dryrun-no-such-host")
        self.assertNotIn("sleep 25", _read("run.sh"))
        self.assertIn("connecting to", res["stdout"])

    def test_worker_preflight_failure_starts_nothing(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run(STUB_WORKER_NO_IMAGE="1")
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIn("Preflight failed on dryrun-no-such-host", res["stderr"])
        self.assertIsNone(res["head"])
        self.assertIsNone(res["worker"])

    def test_head_preflight_failure_starts_nothing(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run(make_snapshot=False, SKIP_DOWNLOAD="1")
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIn("Pinned snapshot missing", res["stderr"])
        self.assertIsNone(res["head"])
        self.assertIsNone(res["worker"])
        self.assertEqual(res["scp"], [])

    def test_worker_exit_before_launch_saves_logs_and_removes_it(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run(STUB_WORKER_PS_OK="0", STUB_LOGS_WORKER="CUDA out of memory on rank 1")
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIsNotNone(res["worker"])
        self.assertIsNone(res["head"], "head must not start after the worker died")
        self.assertIn("CUDA out of memory on rank 1", _worker_log(res))
        self.assertIn("CUDA out of memory on rank 1", res["stderr"])
        self.assertTrue(any("rm" == a[0] and "-f" in a for a in _docker(res, "worker", "rm")))
        self.assertEqual(_docker(res, "head", "rm"), [], "no head was started, none is removed")

    def test_worker_death_during_wait_ready_fails_fast(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run(
            STUB_WORKER_PS_OK="1",
            STUB_CURL_FAIL="1",
            STUB_LOGS_WORKER="Launching vLLM headless multiproc executor\nworker died: NCCL error",
            STUB_LOGS_HEAD="head waiting on the rendezvous",
        )
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIsNotNone(res["head"])
        self.assertIn("is not running", res["stderr"])
        self.assertIn("NCCL error", _worker_log(res))
        self.assertNotIn("Timed out", res["stderr"], "worker death must not wait out the 1 h ready loop")
        # The loaded head rank goes too, after its logs are saved.
        head_logs = [text for name, text in res["run_state"].items() if name.startswith("head-")]
        self.assertEqual(head_logs, ["head waiting on the rendezvous\n"])
        logs = _call_index(res, lambda c: c["tool"] == "docker" and c["role"] == "head" and c["argv"][:1] == ["logs"])
        rm = _call_index(res, lambda c: c["tool"] == "docker" and c["role"] == "head" and c["argv"][:2] == ["rm", "-f"])
        self.assertTrue(0 <= logs < rm, (logs, rm))
        self.assertIn("dsv41-dryrun-harness", res["calls"][rm]["argv"])

    def test_head_failure_trap_saves_worker_logs_then_removes_worker(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run(
            STUB_CURL_FAIL="1",
            STUB_HEAD_EXITS="1",
            STUB_LOGS_WORKER="Launching vLLM headless multiproc executor\nworker stack trace",
        )
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIn("Container exited early", res["stderr"])
        self.assertIn("worker stack trace", _worker_log(res))
        logs = _call_index(res, lambda c: c["tool"] == "docker" and c["role"] == "worker" and c["argv"][:1] == ["logs"] and len(c["argv"]) == 2)
        rm = _call_index(res, lambda c: c["tool"] == "docker" and c["role"] == "worker" and c["argv"][:1] == ["rm"])
        self.assertTrue(0 <= logs < rm, (logs, rm))

    def test_container_gets_no_hub_token_and_runs_offline(self) -> None:
        container_env, dry_run, _ = _harness()
        res = dry_run(HF_TOKEN="hf_dummy_not_a_token")
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        for role in ("head", "worker"):
            env = container_env(res[role])
            self.assertNotIn("HF_TOKEN", env, role)
            self.assertNotIn("HUGGING_FACE_HUB_TOKEN", env, role)
            self.assertEqual(env["HF_HUB_OFFLINE"], "1", role)
            self.assertNotIn("hf_dummy_not_a_token", " ".join(res[role]), role)
        # The gateway mounts the HF hub only: the cache's token file stays out of it.
        self.assertNotIn("hf_dummy_not_a_token", " ".join(res["gateway"]))
        self.assertNotIn("HF_TOKEN", container_env(res["gateway"]))
        mounts = [v for f, v in zip(res["gateway"], res["gateway"][1:]) if f == "-v"]
        self.assertIn(f"{res['env']['HF_CACHE']}/hub:/cache/huggingface/hub:ro", mounts)
        self.assertFalse(any(m.startswith(f"{res['env']['HF_CACHE']}:") for m in mounts), mounts)
        self.assertNotIn("token_env", _read("run.sh"))

    def test_worker_patch_dir_is_per_user(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run()
        self.assertTrue(any(a[-1] == "dryrun-no-such-host:.cache/dsv41-patch" for a in res["scp"]), res["scp"])
        ssh_cmds = [c["argv"][-1] for c in res["calls"] if c["tool"] == "ssh"]
        start = [c for c in ssh_cmds if c.endswith("bash /tmp/dsv41-exl3-run.sh") and "PREFLIGHT_ONLY" not in c]
        self.assertEqual(len(start), 1)
        self.assertIn("DSV41_PATCH_DIR=$HOME/.cache/dsv41-patch ", start[0])

    def test_refuse_busy_port_points_at_stop_sh(self) -> None:
        self.assertIn("./stop.sh", _func_body(_read("run.sh"), "refuse_busy_port"))

    def test_run_state_follows_the_script_not_cwd(self) -> None:
        self.assertIn('RUN_STATE="$SCRIPT_DIR/.run-state"', _read("run.sh"))
        self.assertNotIn("${PWD}", _read("run.sh"))
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            (tmp / "repo" / ".run-state").mkdir(parents=True)
            (tmp / "repo" / ".run-state" / "worker_host").write_text("state-host-xyz\n")
            stop = tmp / "repo" / "stop.sh"
            stop.write_text(_read("stop.sh"))
            stop.chmod(0o755)
            bindir = tmp / "bin"
            bindir.mkdir()
            for name, body in {"docker": "#!/bin/sh\nexit 0\n", "ssh": "#!/bin/sh\nexit 255\n", "hostname": "#!/bin/sh\necho spark1\n"}.items():
                (bindir / name).write_text(body)
                (bindir / name).chmod(0o755)
            env = _env(PATH=f"{bindir}{os.pathsep}{os.environ['PATH']}", ORCHESTRATE="auto", CONTAINER_NAME="dsv41-ops-test-none")
            env.pop("WORKER_HOST", None)
            proc = subprocess.run([str(stop)], cwd=str(tmp), env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("state-host-xyz", proc.stderr)

    def test_validate_only_rejects_unknown_audit_mode(self) -> None:
        proc = _run_sh(AUDIT="loud")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("AUDIT=loud", proc.stderr)
        for mode in ("warn", "strict", "off"):
            self.assertEqual(_run_sh(AUDIT=mode).returncode, 0, mode)

    def test_post_ready_audit_warn_strict_and_clean(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run(AUDIT="warn", STUB_LOGS_HEAD="dsv41: lm_head mxfp8 self-disarmed (no key)")
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        self.assertIn("WARNING audit head: missing", res["stderr"])
        self.assertIn("WARNING audit head: dsv41: lm_head mxfp8 self-disarmed", res["stderr"])
        self.assertIn("WARNING audit worker: missing", res["stderr"])
        self.assertEqual(_docker(res, "worker", "rm"), [], "an audit warning must not tear down the serve")
        res = dry_run(AUDIT="strict")
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIn("AUDIT=strict", res["stderr"])
        self.assertEqual(_docker(res, "worker", "rm"), [], "strict audit reports; ./stop.sh tears down")
        clean = dict(
            AUDIT="strict",
            STUB_LOGS_HEAD=(
                ENGAGED_LOG
                + "\ndsv41: fast kv planner armed (memoized per-spec & split-plan memory search)"
                + "\ndsv41: startup zygote engaged (forkserver preloaded 6 CUDA-clean modules, 0 nvidia fds)"
            ),
            STUB_LOGS_WORKER=(
                ENGAGED_LOG
                + "\nLaunching vLLM headless multiproc executor"
                + "\ndsv41: headless in-process worker: armed in pid=1 rank=1 (no child spawn, reclaims ~1.12 GiB PSS)"
            ),
        )
        res = dry_run(**clean, STUB_LOGS_GATEWAY=GATEWAY_LOG)
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        self.assertIn("audit ok", res["stdout"])
        self.assertTrue(any(n.startswith("audit-head-") for n in res["run_state"]))
        self.assertTrue(any(n.startswith("audit-worker-") for n in res["run_state"]))
        self.assertEqual([t for n, t in res["run_state"].items() if n.startswith("audit-gateway-")], [GATEWAY_LOG + "\n"])
        # API_GATEWAY=1: strict needs the gateway's startup line in the gateway's own log.
        res = dry_run(**clean, STUB_LOGS_GATEWAY="INFO:     Uvicorn running on http://0.0.0.0:8000")
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIn("WARNING audit gateway: missing 'dsv41-gateway: engaged deepseek-recipe'", res["stderr"])
        res = dry_run(**clean, API_GATEWAY="0")
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        self.assertFalse(any(n.startswith("audit-gateway-") for n in res["run_state"]))

    def test_warmup_failure_warns_but_keeps_the_serve(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run(WARMUP="1")
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        self.assertIn("Warmup:", res["stdout"])
        self.assertIn("WARNING: warmup failed", res["stderr"])


GATEWAY_WHEEL = "deepseek_recipe-0.2.0-cp310-abi3-manylinux_2_28_aarch64.whl"
GATEWAY_WHEEL_SHA256 = "7c31fa6ed6ff8319670fa6efdf682e724f4e78f76218f6d08dfc4c0d6f47a071"
GATEWAY_SITE = "deepseek_recipe-0.2.0"  # under ~/.cache/dsv41-gateway/


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _fake_wheel() -> tuple[bytes, str]:
    """A wheel-shaped zip and its sha256: the provisioning tests never fetch the real wheel."""
    import hashlib
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("deepseek_recipe/__init__.py", "__version__ = '0.2.0'\n")
        z.writestr("deepseek_recipe-0.2.0.dist-info/METADATA", "Name: deepseek-recipe\nVersion: 0.2.0\n")
    return buf.getvalue(), hashlib.sha256(buf.getvalue()).hexdigest()


def _is_gateway_run(res: dict):
    name = res["env"]["GATEWAY_CONTAINER_NAME"]
    return lambda c: c["tool"] == "docker" and c["argv"][:1] == ["run"] and name in c["argv"]


class ApiGatewayTests(unittest.TestCase):
    """API_GATEWAY=1 (default): the DeepSeek API gateway on PORT, in front of vLLM on 127.0.0.1:VLLM_PORT."""

    def test_wheel_pin_and_defaults_are_one_value_in_recipe_and_scripts(self) -> None:
        recipe, env = _recipe(), _recipe()["serve"]["env"]
        url, sha = recipe["gateway"]["wheel_url"], recipe["gateway"]["wheel_sha256"]
        self.assertEqual((env["GATEWAY_WHEEL_URL"], env["GATEWAY_WHEEL_SHA256"]), (url, sha))
        self.assertTrue(url.startswith("https://files.pythonhosted.org/packages/"), url)
        self.assertEqual(url.rsplit("/", 1)[1], GATEWAY_WHEEL)
        self.assertEqual(sha, GATEWAY_WHEEL_SHA256)
        run = _read("run.sh")
        self.assertIn(f'GATEWAY_WHEEL_URL="${{GATEWAY_WHEEL_URL:-{url}}}"', run)
        self.assertIn(f'GATEWAY_WHEEL_SHA256="${{GATEWAY_WHEEL_SHA256:-{sha}}}"', run)
        self.assertEqual([env[k] for k in ("API_GATEWAY", "PORT", "VLLM_PORT", "GATEWAY_CONTAINER_NAME", "GATEWAY_MEMORY")],
                         ["1", "8000", "8001", "dsv41-api-gateway", "3g"])
        self.assertEqual((env["DSV41_GATEWAY_STRICT"], env["DSV41_GATEWAY_BLOCK_PRIVATE_URLS"]), ("0", "0"))
        self.assertIn(f'GATEWAY_CONTAINER_NAME="${{GATEWAY_CONTAINER_NAME:-{env["GATEWAY_CONTAINER_NAME"]}}}"',
                      _read("stop.sh"))
        self.assertIn("(`API_GATEWAY=1`)", _defaults_row("API gateway"))

    def test_gateway_container_command(self) -> None:
        container_env, dry_run, image_and_args = _harness()
        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        env = res["env"]
        repo = Path(env["STUB_RUN_SH"]).parent
        self.assertEqual(res["gateway"], [
            "run", "-d", "--name", env["GATEWAY_CONTAINER_NAME"], "--restart", "on-failure:3", "--network", "host",
            "--memory", "3g", "--cpus", "4",
            "-v", "/dev/null:/usr/lib/python3.12/sitecustomize.py:ro",
            "-v", f"{env['HOME']}/.cache/dsv41-gateway/{GATEWAY_SITE}:/opt/dsr:ro",
            "-v", f"{repo}/gateway:/opt/dsv41-gateway:ro",
            "-v", f"{env['HF_CACHE']}/hub:/cache/huggingface/hub:ro",
            "-e", "PYTHONPATH=/opt/dsr", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "MALLOC_MMAP_THRESHOLD_=131072",
            "-e", f"DSV41_GATEWAY_UPSTREAM=http://127.0.0.1:{env['VLLM_PORT']}",
            "-e", "DSV41_GATEWAY_MAX_MODEL_LEN=500000",
            "-e", "DSV41_GATEWAY_STRICT=0", "-e", "DSV41_GATEWAY_BLOCK_PRIVATE_URLS=0",
            "--entrypoint", "python3", IMAGE_TAG, "/opt/dsv41-gateway/dsv41_gateway.py",
            "--host", "0.0.0.0", "--port", env["PORT"],
            "--tokenizer", f"/cache/huggingface/hub/{HUB_DIRNAME}/snapshots/{HUB_REV}/tokenizer.json",
            "--served-model-name", SERVED_NAME,
        ])
        # vLLM binds 127.0.0.1:VLLM_PORT. Both ranks get the token-in route and 21 logprobs, so they stay identical.
        _, args = image_and_args(res["head"])
        i = args.index("--host")
        self.assertEqual(args[i : i + 4], ["--host", "127.0.0.1", "--port", env["VLLM_PORT"]])
        for role in ("head", "worker"):
            _, args = image_and_args(res[role])
            self.assertEqual(container_env(res[role])["VLLM_ENABLE_SCALE_OUT_ENDPOINTS"], "1", role)
            self.assertEqual(args[args.index("--max-logprobs") + 1], "21", role)
        # The gateway container starts in parallel right after head launch; its readiness wait runs after vLLM is ready.
        curls = [(i, c["argv"][-1]) for i, c in enumerate(res["calls"]) if c["tool"] == "curl"]
        vllm_ready = min(i for i, url in curls if url == f"http://127.0.0.1:{env['VLLM_PORT']}/v1/models")
        gateway_polls = [i for i, url in curls if f"127.0.0.1:{env['PORT']}/" in url]
        head_run = _call_index(res, _is_run("head"))
        gw_run = _call_index(res, _is_gateway_run(res))
        self.assertTrue(head_run < gw_run < min(gateway_polls))
        self.assertTrue(vllm_ready < min(gateway_polls))
        self.assertIn(f"Ready -> http://127.0.0.1:{env['PORT']}/v1", res["stdout"])

    def test_api_gateway_0_is_the_legacy_topology(self) -> None:
        """API_GATEWAY=0: vLLM on 0.0.0.0:PORT, no gateway. =1 differs from it by the gateway's items only."""
        container_env, dry_run, image_and_args = _harness()
        ports = {"PORT": str(_free_port()), "VLLM_PORT": str(_free_port())}
        off, on = dry_run(API_GATEWAY="0", **ports), dry_run(**ports)
        self.assertEqual((off["returncode"], on["returncode"]), (0, 0), off["stderr"] + on["stderr"])
        self.assertIsNone(off["gateway"])
        self.assertFalse([c for c in off["calls"] if c["tool"] == "curl" and f":{ports['VLLM_PORT']}/" in c["argv"][-1]])
        _, args = image_and_args(off["head"])
        i = args.index("--host")
        self.assertEqual(args[i : i + 4], ["--host", "0.0.0.0", "--port", ports["PORT"]])

        def norm(res: dict, role: str) -> list[str]:
            return [a.replace(res["env"]["HOME"], "<home>") for a in res[role]]

        def without_gateway_items(argv: list[str], head: bool) -> list[str]:
            argv = list(argv)
            i = argv.index("VLLM_ENABLE_SCALE_OUT_ENDPOINTS=1")
            del argv[i - 1 : i + 1]
            i = argv.index("--max-logprobs")
            del argv[i : i + 2]
            if head:
                argv[argv.index("--host") + 1] = "0.0.0.0"
                argv[argv.index("--port") + 1] = ports["PORT"]
            return argv

        for role in ("head", "worker"):
            legacy = norm(off, role)
            self.assertNotIn("VLLM_ENABLE_SCALE_OUT_ENDPOINTS=1", legacy, role)
            self.assertNotIn("--max-logprobs", legacy, role)
            self.assertEqual(without_gateway_items(norm(on, role), role == "head"), legacy, role)

    def test_wheel_is_checked_before_it_is_unpacked(self) -> None:
        _, dry_run, _ = _harness()
        data, sha = _fake_wheel()
        placed = {f".cache/dsv41-gateway/{GATEWAY_WHEEL}": data}
        unpacked = {GATEWAY_WHEEL, f"{GATEWAY_SITE}/.sha256", f"{GATEWAY_SITE}/deepseek_recipe/__init__.py",
                    f"{GATEWAY_SITE}/deepseek_recipe-0.2.0.dist-info/METADATA"}
        # A wheel already in the cache: checked, unpacked, recorded and mounted; nothing fetched.
        res = dry_run(gateway_site=False, home_files=placed, GATEWAY_WHEEL_SHA256=sha)
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        self.assertEqual(set(res["gateway_cache"]), unpacked)
        self.assertEqual(res["gateway_cache"][f"{GATEWAY_SITE}/.sha256"], f"{sha}\n".encode())
        self.assertIn(f"{res['env']['HOME']}/.cache/dsv41-gateway/{GATEWAY_SITE}:/opt/dsr:ro", res["gateway"])
        self.assertFalse([c for c in res["calls"] if c["tool"] == "curl" and "-o" in c["argv"]])
        # Missing: fetched from GATEWAY_WHEEL_URL into a .part file, then checked and unpacked.
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / GATEWAY_WHEEL).write_bytes(data)
            res = dry_run(gateway_site=False, GATEWAY_WHEEL_SHA256=sha, STUB_CURL_FILE=str(Path(d) / GATEWAY_WHEEL))
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        part = f"{res['env']['HOME']}/.cache/dsv41-gateway/{GATEWAY_WHEEL}.part"
        self.assertEqual([c["argv"] for c in res["calls"] if c["tool"] == "curl" and "-o" in c["argv"]],
                         [["-fsSL", "--retry", "3", "-o", part, _recipe()["gateway"]["wheel_url"]]])
        self.assertEqual(set(res["gateway_cache"]), unpacked)
        # Not the pinned wheel: refused in the head's preflight, before any container or the worker copy.
        res = dry_run(gateway_site=False, home_files=placed)
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIn(f"has sha256 {sha}, not the pinned {GATEWAY_WHEEL_SHA256}. Not unpacking it", res["stderr"])
        self.assertEqual(set(res["gateway_cache"]), {GATEWAY_WHEEL})
        self.assertEqual((res["head"], res["worker"], res["gateway"], res["scp"]), (None, None, None, []))
        # SKIP_DOWNLOAD=1 never fetches.
        res = dry_run(gateway_site=False, SKIP_DOWNLOAD="1")
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIn("SKIP_DOWNLOAD=1 and the gateway wheel", res["stderr"])
        self.assertFalse([c for c in res["calls"] if c["tool"] == "curl"])
        self.assertIsNone(res["head"])
        # A dir unpacked from another wheel is refused, not reused.
        stale = {f".cache/dsv41-gateway/{GATEWAY_SITE}/.sha256": b"0" * 64 + b"\n"}
        res = dry_run(gateway_site=False, home_files=stale)
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIn(f"unpacked from a wheel with sha256 {'0' * 64}, not the pinned", res["stderr"])
        self.assertIsNone(res["head"])

    def test_gateway_failures_clean_up_like_the_head(self) -> None:
        _, dry_run, _ = _harness()
        port = str(_free_port())
        for stub, reason in (({"STUB_GATEWAY_EXITS": "1"}, "Container exited early: dsv41-dryrun-gateway"),
                             ({}, "Timed out waiting for API")):
            res = dry_run(PORT=port, STUB_CURL_FAIL_PORT=port, STUB_LOGS_GATEWAY="gateway traceback", **stub)
            self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
            self.assertIn(reason, res["stderr"])
            self.assertIn("gateway traceback", res["stderr"])
            self.assertEqual([t for n, t in res["run_state"].items() if n.startswith("gateway-")], ["gateway traceback\n"])
            self.assertTrue(any(n.startswith("head-") for n in res["run_state"]), sorted(res["run_state"]))
            for role, name in (("head", res["env"]["GATEWAY_CONTAINER_NAME"]), ("head", res["env"]["CONTAINER_NAME"]),
                               ("worker", res["env"]["CONTAINER_NAME"])):
                self.assertTrue(any(name in a for a in _docker(res, role, "rm")), (role, name))
        # Never healthy: a minute (240 polls 0.25 s apart) after vLLM was ready.
        polls = [c for c in res["calls"] if c["tool"] == "curl" and c["argv"][-1] == f"http://127.0.0.1:{port}/health"]
        self.assertEqual(len(polls), 240)

    def test_busy_vllm_port_is_refused_before_anything_starts(self) -> None:
        _, dry_run, _ = _harness()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen(1)
            busy = str(s.getsockname()[1])
            res = dry_run(VLLM_PORT=busy)
            self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
            self.assertIn(f"Port {busy} is already in use", res["stderr"])
            self.assertEqual((res["head"], res["worker"], res["gateway"]), (None, None, None))
            res = dry_run(VLLM_PORT=busy, API_GATEWAY="0")  # vLLM is on PORT then
            self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])

    def test_a_gateway_left_from_an_earlier_boot_cannot_block_the_next_boot(self) -> None:
        """Docker restarts a crashed or OOM-killed gateway (on-failure:3), so one can outlive its head. It is ours
        (its image env names NVIDIA; not a foreign GPU serve), and without its head it serves nothing: the next
        ./run.sh removes it before the port check. With the head up the serve is live: refused, nothing removed."""
        _, dry_run, _ = _harness()
        import run_sh_harness as h

        inspect = 'null null ["NVIDIA_VISIBLE_DEVICES=all"]'
        res = dry_run(running={"head": [h.GATEWAY]}, STUB_INSPECT=inspect)
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        self.assertIn(f"Removing {h.GATEWAY} left from an earlier boot", res["stdout"])
        rm = _call_index(res, lambda c: c["tool"] == "docker" and c["argv"][:2] == ["rm", "-f"] and h.GATEWAY in c["argv"])
        preflight = _call_index(res, lambda c: c["tool"] == "ssh" and "PREFLIGHT_ONLY=1" in " ".join(c["argv"]))
        self.assertTrue(0 <= rm < preflight < _call_index(res, _is_gateway_run(res)), (rm, preflight))
        with socket.socket() as s:  # a live vLLM behind it
            s.bind(("127.0.0.1", 0))
            s.listen(1)
            vllm = str(s.getsockname()[1])
            res = dry_run(running={"head": [h.CONTAINER, h.GATEWAY]}, STUB_INSPECT=inspect, VLLM_PORT=vllm)
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIn(f"Port {vllm} is already in use", res["stderr"])
        self.assertEqual(_docker(res, "head", "rm"), [], "a live serve's gateway is not removed")
        res = dry_run(running={"head": ["someone-elses-vllm"]}, STUB_INSPECT=inspect)
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIn("someone-elses-vllm is using GPUs", res["stderr"])

    def test_validate_only_checks_the_gateway_knobs(self) -> None:
        proc = _run_sh(API_GATEWAY="2")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("API_GATEWAY=2 (want 1", proc.stderr)
        proc = _run_sh(PORT="8001", VLLM_PORT="8001")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("VLLM_PORT=8001 is PORT", proc.stderr)
        self.assertEqual(_run_sh(PORT="8001", VLLM_PORT="8001", API_GATEWAY="0").returncode, 0)

    def test_stop_sh_removes_the_gateway_then_the_head(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "docker.log"
            stub = Path(d) / "docker"
            stub.write_text('#!/bin/sh\necho "$*" >>"$STUB_DOCKER_LOG"\n'
                            '[ "$1" = ps ] && printf "dsv41-flash-exl3\\ndsv41-api-gateway\\n"\nexit 0\n')
            stub.chmod(0o755)
            env = _env(PATH=f"{d}{os.pathsep}{os.environ['PATH']}", ORCHESTRATE="0", STUB_DOCKER_LOG=str(log))
            env.pop("CONTAINER_NAME", None)
            env.pop("GATEWAY_CONTAINER_NAME", None)
            proc = subprocess.run(_script("stop.sh"), capture_output=True, text=True, cwd=str(ROOT), env=env)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            rms = [line for line in log.read_text().splitlines() if line.startswith("rm ")]
        self.assertEqual(rms, ["rm -f dsv41-api-gateway", "rm -f dsv41-flash-exl3"])
        self.assertIn("Stopped local dsv41-api-gateway", proc.stdout)


class RecipeOpsTests(unittest.TestCase):
    def test_real_stop_sh_runs_never_name_the_live_gateway(self) -> None:
        # A suite run on a host with a live serve once removed its gateway (stop.sh run for real, gateway name unset).
        self.assertEqual(_env()["GATEWAY_CONTAINER_NAME"], "dsv41-ops-test-gateway")
        self.assertNotEqual(_env()["GATEWAY_CONTAINER_NAME"], _recipe()["serve"]["env"]["GATEWAY_CONTAINER_NAME"])

    def test_stop_sh_ssh_probe_has_else_exit_1(self) -> None:
        stop = _read("stop.sh")
        self.assertRegex(
            stop,
            r"ssh -o BatchMode=yes.*\n(?:.*\n)*?\s+else\n(?:.*\n)*?\s+exit 1",
        )
        self.assertIn(">&2", stop)

    def test_stop_sh_reads_worker_host_state_then_default(self) -> None:
        stop = _read("stop.sh")
        self.assertIn('RUN_STATE="$(cd "$(dirname "$0")" && pwd)/.run-state"', stop)
        self.assertIn('"$RUN_STATE/worker_host"', stop)
        self.assertNotIn("${PWD}", stop)
        self.assertLess(stop.find("$RUN_STATE/worker_host"), stop.find('WORKER_HOST:-spark2'))

    def test_stop_sh_orchestrate_zero_is_local_only(self) -> None:
        stop = _read("stop.sh")
        self.assertRegex(stop, re.compile(r'ORCHESTRATE" == "0".*exit 0', re.S))
        proc = subprocess.run(
            _script("stop.sh"),
            check=False,
            capture_output=True,
            text=True,
            cwd=str(ROOT),
            env=_env(
                ORCHESTRATE="0",
                CONTAINER_NAME="dsv41-ops-test-no-such-container",
            ),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_stop_sh_ssh_probe_fails_loud_when_not_spark2(self) -> None:
        host = socket.gethostname().split(".", 1)[0].lower()
        if host.startswith("spark2"):
            self.skipTest("this host is spark2")
        proc = subprocess.run(
            _script("stop.sh"),
            check=False,
            capture_output=True,
            text=True,
            cwd=str(ROOT),
            env=_env(
                ORCHESTRATE="auto",
                WORKER_HOST="no-such-host-xyz",
                CONTAINER_NAME="dsv41-ops-test-no-such-container",
            ),
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(proc.stderr.strip())

    def test_run_sh_worker_ssh_forwards_snapshot_and_revision(self) -> None:
        run = _read("run.sh")
        config = _worker_config()
        for name in ("SNAPSHOT_SHA", "HF_CACHE", "MODEL", "QUANTIZATION", "EXTRA_ARGS", "COMPILATION_CONFIG"):
            self.assertIn(name, config)
        self.assertIn('worker_env="ROLE=worker ORCHESTRATE=0 DSV41_PATCH_DIR=\\$HOME/$WORKER_PATCH_DIR"', run)
        self.assertIn('worker_ssh "$worker_env SKIP_LOCAL_PREFLIGHT=1 bash /tmp/dsv41-exl3-run.sh"', run)
        self.assertIn('scp "${SSH_MUX_OPTS[@]}" -q -r "$PATCH_DIR" "${WORKER_HOST}:$WORKER_PATCH_DIR"', run)
        self.assertNotIn("/tmp/dsv41-patch", run)
        self.assertNotIn('scp -q -r "$SCRIPT_DIR/docker/patch"', run)
        self.assertIn("/opt/dsv41-patch:ro", run)
        self.assertIn("/usr/lib/python3.12/sitecustomize.py:ro", run)
        self.assertIn('--revision "$SNAPSHOT_SHA"', run)
        self.assertIn('"$RUN_STATE/worker_host"', run)
        self.assertNotIn("starting local rank only", run)

    def test_run_sh_does_not_default_disable_xet(self) -> None:
        run = _read("run.sh")
        self.assertNotIn('HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"', run)
        self.assertIn("unset HF_HUB_DISABLE_XET", run)
        self.assertIn("HF_XET_HIGH_PERFORMANCE", run)
        self.assertIn('HF_HUB_CACHE="${HF_CACHE}/hub"', run)
        self.assertIn('--revision "$SNAPSHOT_SHA"', run)
        body = _func_body(run, "resolve_snapshot")
        self.assertIn("/refs/", body)
        self.assertIn("/snapshots/", body)
        self.assertLess(body.find('-f "$refs"'), body.find('-d "$named"'))

    def test_resolve_model_does_not_fall_back_to_hub_id(self) -> None:
        body = _func_body(_read("run.sh"), "resolve_model")
        self.assertNotIn("$MODEL", body)
        self.assertIn("$SNAPSHOT_IN_CONTAINER", body)

    def test_dockerfile_from_is_digest_pinned(self) -> None:
        from_line = ""
        for line in _read("docker/Dockerfile").splitlines():
            if line.startswith("FROM "):
                from_line = line.split(None, 1)[1].strip()
                break
        self.assertEqual(from_line, PINNED_FROM)
        self.assertIn("@sha256:", from_line)
        df = _read("docker/Dockerfile")
        self.assertIn("EXLLAMAV3_REF=5be886578ec80324c2c715269387be2058724b6e", df)
        self.assertIn("patch_exllamav3_aarch64.py", df)
        self.assertIn("sitecustomize.py", df)
        self.assertIn('ENTRYPOINT ["vllm", "serve"]', df)
        self.assertIn("load_general_plugins", _read("docker/patch/sitecustomize.py"))
        self.assertIn(
            "deepseek_v4_sparse_mla_attention_warmup",
            _read("docker/patch/sitecustomize.py"),
        )
        self.assertIn("compile_or_warm_up_model", _read("docker/patch/sitecustomize.py"))
        site = _read("docker/patch/sitecustomize.py")
        self.assertIn("coerce_swa_block_size", site)
        self.assertIn("DeepseekV41Config", site)
        self.assertIn("from sm120_page import", site)
        self.assertTrue((ROOT / "docker/patch/sm120_page.py").is_file())
        self.assertIn("prefer_b12x_mxfp8", site)
        self.assertTrue((ROOT / "docker/patch/prefer_b12x_mxfp8.py").is_file())
        # The b12x pip package is deliberately NOT installed: with it,
        # vLLM routes dense MXFP8 through the package kernels and prose
        # decode measured 5-9% slower (2026-09-19 A/B).
        self.assertNotIn('b12x==1.3.0', df)
        self.assertIn('b12x package kernels', df)
        self.assertIn("libcusparse-dev-13-0", df)
        self.assertIn("VLLM_EXL3_MOE_KERNEL=native", df)
        self.assertIn("widen_p2b_shapes.py", df)
        self.assertIn("widen_p2b_mrow.py", df)
        self.assertIn("widen_p2b_cfg1.py", df)
        self.assertIn("widen_p2b_codebook.py", df)
        self.assertLess(df.find("widen_p2b_cfg1.py"), df.find("widen_p2b_codebook.py"))
        self.assertNotIn("widen_p2b_fma.py", df)
        self.assertNotIn("widen_p2b_pf4.py", df)
        self.assertNotIn("widen_p2b_nocoop.py", df)
        self.assertNotIn("widen_p2b_cpasync.py", df)
        self.assertNotIn("widen_p2b_ldg.py", df)
        self.assertNotIn("widen_p2b_cp16.py", df)
        self.assertIn("p2b_fused_moe", df)
        self.assertIn("exl3_moe", df)

    def test_readme_assembles_with_build_pack_1017(self) -> None:
        readme = _read("README.md")
        self.assertIn("python3 tools/build_pack_1017.py assemble", readme)
        self.assertNotIn("assemble_pack.sh", readme)
        self.assertTrue((ROOT / "tools/build_pack_1017.py").is_file())

    def test_head_preflight_before_worker_scp(self) -> None:
        run = _read("run.sh")
        idx = run.find('ORCHESTRATE" == "auto" && "$ROLE" == "head"')
        self.assertGreater(idx, 0)
        block = run[idx:]
        scp = block.find("scp ")
        self.assertGreater(scp, 0)
        self.assertGreater(block.find("refuse_foreign_serve"), -1)
        self.assertGreater(block.find("refuse_busy_port"), -1)
        self.assertLess(block.find("refuse_foreign_serve"), scp)
        self.assertLess(block.find("refuse_busy_port"), scp)
        wait = _func_body(run, "wait_ready")
        self.assertIn("$SERVED_NAME", wait)
        self.assertIn("/health", wait)

    def test_run_sh_is_tracked_executable(self) -> None:
        proc = subprocess.run(
            ["git", "ls-files", "--stage", "--", "run.sh"],
            check=True,
            capture_output=True,
            text=True,
            cwd=str(ROOT),
        )
        self.assertTrue(proc.stdout.startswith("100755 "), proc.stdout)
        self.assertTrue(os.access(ROOT / "run.sh", os.X_OK))

    def test_validate_only_defaults_pass(self) -> None:
        proc = _run_sh()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("validate-only", proc.stdout)
        self.assertIn("quant=exl3", proc.stdout)
        self.assertIn("engram_disk=1", proc.stdout)
        self.assertIn("spec=dspark", proc.stdout)
        k = _recipe()["serve"]["env"]["NUM_SPECULATIVE_TOKENS"]
        self.assertEqual(k, "5")  # uniform k=5 default (NUM_SPECULATIVE_TOKENS_PER_BATCH=0)
        self.assertEqual(_recipe()["serve"]["env"]["NUM_SPECULATIVE_TOKENS_PER_BATCH"], "0")
        self.assertIn("spec_tokens=5", proc.stdout)
        self.assertIn('"cudagraph_capture_sizes":[1,5,6,10,12,15,18,20,24]', proc.stdout)
        self.assertIn("seqs=4", proc.stdout)
        self.assertIn("eager=0", proc.stdout)
        self.assertIn("lm_only=0", proc.stdout)
        self.assertNotIn("--language-model-only", proc.stdout)

    def test_validate_only_refuses_max_num_seqs(self) -> None:
        # Sec 9 (No Arbitrary Limits): positive integer MAX_NUM_SEQS > 4 is allowed; non-positive/invalid fails.
        for bad in ("0", "-1", "abc"):
            proc = _run_sh(MAX_NUM_SEQS=bad, NUM_SPECULATIVE_TOKENS_PER_BATCH="0")
            self.assertNotEqual(proc.returncode, 0, bad)
        for seqs in ("1", "4", "5", "8"):
            self.assertEqual(_run_sh(MAX_NUM_SEQS=seqs, NUM_SPECULATIVE_TOKENS_PER_BATCH="0").returncode, 0, seqs)
        self.assertEqual(_run_sh(MAX_NUM_SEQS="4").returncode, 0)

    def test_validate_only_refuses_spec_tokens_above_block(self) -> None:
        # Sec 9 (No Arbitrary Limits): k >= 1 is allowed (enabling Block-2/SAM > 5); 0 and non-integers fail.
        for bad in ("0", "-2", "3.5"):
            proc = _run_sh(SPEC="dspark", NUM_SPECULATIVE_TOKENS=bad, NUM_SPECULATIVE_TOKENS_PER_BATCH="0")
            self.assertNotEqual(proc.returncode, 0, bad)
        for k in ("6", "10"):
            proc = _run_sh(SPEC="dspark", NUM_SPECULATIVE_TOKENS=k, NUM_SPECULATIVE_TOKENS_PER_BATCH="0")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn(f"spec_tokens={k}", proc.stdout)

    def test_validate_only_spec_tokens_in_block_pass(self) -> None:
        for k in ("1", "3", "5"):
            proc = _run_sh(SPEC="dspark", NUM_SPECULATIVE_TOKENS=k, NUM_SPECULATIVE_TOKENS_PER_BATCH="0")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn(f"spec_tokens={k}", proc.stdout)

    def test_validate_only_capture_sizes_follow_k_and_seqs(self) -> None:
        cases = {
            ("3", "4"): "[1,3,4,6,8,9,12,16]",
            ("3", "2"): "[1,3,4,6,8]",
            ("5", "2"): "[1,5,6,10,12]",
            ("2", "2"): "[1,2,3,4,6]",
            ("3", "1"): "[1,3,4]",
        }
        for (k, seqs), sizes in cases.items():
            proc = _run_sh(NUM_SPECULATIVE_TOKENS=k, MAX_NUM_SEQS=seqs, NUM_SPECULATIVE_TOKENS_PER_BATCH="0")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn(f'"cudagraph_capture_sizes":{sizes}', proc.stdout, (k, seqs))
        # Turning on DSV41_SHORT_PROMPT_GRAPH_SIZE=32 adds the optional T=32 short-prompt graph.
        proc = _run_sh(NUM_SPECULATIVE_TOKENS="3", MAX_NUM_SEQS="4", NUM_SPECULATIVE_TOKENS_PER_BATCH="0",
                       DSV41_SHORT_PROMPT_GRAPH_SIZE="32")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('"cudagraph_capture_sizes":[1,3,4,6,8,9,12,16,32]', proc.stdout)
        explicit = '{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2]}'
        proc = _run_sh(COMPILATION_CONFIG=explicit)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn(f"compilation_config={explicit}", proc.stdout)

    def test_validate_only_refuses_26gib_kv_pin(self) -> None:
        proc = _run_sh(KV_CACHE_MEMORY="27917287424")
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(proc.stderr.strip())

    def test_validate_only_refuses_window_above_1m(self) -> None:
        proc = _run_sh(MAX_MODEL_LEN="2097152")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("cannot hold --max-model-len", proc.stderr)

    def test_validate_only_refuses_native_quant(self) -> None:
        proc = _run_sh(QUANTIZATION="fp8")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("EXL3", proc.stderr)

    def test_validate_only_refuses_engram_resident(self) -> None:
        proc = _run_sh(DSV41_ENGRAM_DISK="0")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Engram", proc.stderr)

    def test_image_default_is_the_readme_build_tag(self) -> None:
        env = _recipe()["serve"]["env"]
        self.assertEqual(env["IMAGE"], IMAGE_TAG)
        self.assertEqual(_recipe()["image"]["local_tag"], IMAGE_TAG)
        self.assertIn(f"docker build -f docker/Dockerfile -t {IMAGE_TAG} docker", _read("README.md"))
        self.assertIn('LABEL dsv41.recipe.patches="', _read("docker/Dockerfile"))
        self.assertIn('"dsv41.recipe.patches"', _func_body(_read("run.sh"), "ensure_image"))

    def test_image_without_recipe_label_warns_but_boots(self) -> None:
        container_env, dry_run, image_and_args = _harness()
        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stderr"])
        self.assertIn("WARNING", res["stderr"])
        self.assertIn("dsv41.recipe.patches", res["stderr"])
        res = dry_run(STUB_IMAGE_LABELS='{"dsv41.recipe.patches":"x"}')
        self.assertEqual(res["returncode"], 0, res["stderr"])
        self.assertNotIn("dsv41.recipe.patches", res["stderr"])

    def test_defaults_match_promoted_boot(self) -> None:
        """A plain ./run.sh reproduces the promoted boot (PROMOTED_BOOT), and the boot names every lever.

        results/2026-10-19-1017-c4/boot.sh exports the defaults of the perf2 stack (its header lists
        what each perf2 change moved against the D1/r1 release boot). Every export must equal what
        the dry-run head container and argv get, and every DSV41_* default in recipe.yaml serve.env
        must be exported there with that value: a change that adds or moves a lever default writes
        it into the promoted boot. DSV41_ALLOW_CUDA_GRAPHS is the CUDA-graph switch, not a lever.
        The only allowed delta is FORCE_UNSAFE_CTX, should a boot script ever set it: the default
        stays 0 (ARMS.md). results/2026-10-18-1017/boot.sh stays as the D1/r1 evidence copy
        (MAX_NUM_SEQS=2, 1M).
        """
        import json
        import shlex

        allowed = {"FORCE_UNSAFE_CTX"}
        boot = {}
        for line in _read(PROMOTED_BOOT).splitlines():
            if line.startswith("export "):
                name, _, value = line[len("export ") :].partition("=")
                boot[name] = shlex.split(value)[0]
        self.assertIn("NCCL_PROTO", boot)
        container_env, dry_run, image_and_args = _harness()
        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        image, args = image_and_args(res["head"])
        effective = container_env(res["head"])
        # The API gateway: its container's env, and whether run.sh started it.
        effective.update(container_env(res["gateway"] or []), API_GATEWAY="1" if res["gateway"] else "0")
        effective.update(
            IMAGE=image,
            SNAPSHOT_SHA=Path(args[1]).name,
            MAX_NUM_BATCHED_TOKENS=args[args.index("--max-num-batched-tokens") + 1],
            KV_CACHE_MEMORY=args[args.index("--kv-cache-memory") + 1],
            MAX_MODEL_LEN=args[args.index("--max-model-len") + 1],
            MAX_NUM_SEQS=args[args.index("--max-num-seqs") + 1],
            MM_PROCESSOR_CACHE_GB=args[args.index("--mm-processor-cache-gb") + 1],
            PREFIX_CACHE_RETENTION_INTERVAL=args[args.index("--prefix-cache-retention-interval") + 1],
            UTIL=args[args.index("--gpu-memory-utilization") + 1],
            COMPILATION_CONFIG=args[args.index("--compilation-config") + 1],
            NUM_SPECULATIVE_TOKENS=str(
                json.loads(args[args.index("--speculative-config") + 1])["num_speculative_tokens"]
            ),
            NUM_SPECULATIVE_TOKENS_PER_BATCH=",".join(
                f"{lo}-{hi}:{k}" for lo, hi, k in json.loads(args[args.index("--speculative-config") + 1]).get(
                    "num_speculative_tokens_per_batch_size", [])
            ) or "0",
        )
        for name, value in boot.items():
            if name in allowed:
                continue
            self.assertEqual(effective.get(name), value, name)
        levers = {k: v for k, v in _recipe()["serve"]["env"].items()
                  if k.startswith("DSV41_") and k not in ("DSV41_ALLOW_CUDA_GRAPHS", "DSV41_SHORT_PROMPT_GRAPH_SIZE")}
        self.assertEqual({k: boot.get(k) for k in levers}, levers)

    def test_force_unsafe_defaults_are_off(self) -> None:
        env = _recipe()["serve"]["env"]
        for name in ("FORCE_UNSAFE_CTX", "FORCE_UNSAFE_ENGRAM", "FORCE_UNSAFE_QUANT"):
            self.assertEqual(env[name], "0", name)

    def test_patch_sources_compile_without_warnings(self) -> None:
        import warnings

        for path in sorted((ROOT / "docker/patch").glob("*.py")):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                compile(path.read_text(), str(path), "exec")

    def test_gitignore_run_state(self) -> None:
        self.assertIn(".run-state/", _read(".gitignore"))

    def test_smoke_requires_content(self) -> None:
        smoke = _read("smoke_chat.py")
        self.assertIn("choices", smoke)
        self.assertIn("content", smoke)
        self.assertIn("thinking", smoke)

    def test_smoke_vision_uses_image_url(self) -> None:
        smoke = _read("smoke_vision.py")
        self.assertIn("image_url", smoke)
        self.assertIn(SERVED_NAME, smoke)
        self.assertIn("is not a multimodal model", smoke)
        self.assertNotIn("from PIL", smoke)
        self.assertNotIn("import PIL", smoke)

    def test_parsers_are_v41(self) -> None:
        run = _read("run.sh")
        self.assertIn("--tokenizer-mode deepseek_v41", run)
        self.assertIn("--tool-call-parser deepseek_v41", run)
        self.assertIn("--reasoning-parser deepseek_v41", run)
        self.assertIn('"thinking":false', run)
        self.assertIn('VLLM_PLUGINS=vllm_exl3', run)
        self.assertIn("--quantization", run)
        self.assertIn("--entrypoint vllm", run)
        serve_idx = run.find("--entrypoint vllm")
        self.assertIn("serve", run[serve_idx : serve_idx + 400])
        self.assertIn('BLOCK_SIZE="${BLOCK_SIZE:-64}"', run)
        spec = _recipe()["serve"]["env"]["SPEC"]
        self.assertIn(f'SPEC="${{SPEC:-{spec}}}"', run)
        self.assertEqual(spec, "dspark")
        k = _recipe()["serve"]["env"]["NUM_SPECULATIVE_TOKENS"]
        self.assertEqual(k, "5")
        self.assertIn(f'NUM_SPECULATIVE_TOKENS="${{NUM_SPECULATIVE_TOKENS:-{k}}}"', run)
        self.assertIn('ENFORCE_EAGER="${ENFORCE_EAGER:-0}"', run)
        self.assertIn('LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"', run)
        self.assertIn("enable_flashinfer_autotune", run)
        self.assertIn("enable_jit_warmup", run)

    def test_dspark_default_draft_sample_method_is_greedy(self) -> None:
        run = _read("run.sh")
        self.assertIn('"draft_sample_method":"greedy"', run)
        self.assertNotIn('"draft_sample_method":"probabilistic"', run)

    def test_default_language_model_only_is_off(self) -> None:
        self.assertEqual(_recipe()["serve"]["env"]["LANGUAGE_MODEL_ONLY"], "0")
        run = _read("run.sh")
        body = _func_body(run, "start_local")
        self.assertIn('lm_args+=(--language-model-only)', body)
        self.assertIn('LANGUAGE_MODEL_ONLY" == "1"', body)
        self.assertIn("LANGUAGE_MODEL_ONLY", _forward_envs())
        self.assertIn('--mm-encoder-tp-mode', body)
        self.assertIn('MM_ENCODER_TP_MODE', body)
        proc = _run_sh()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("lm_only=0", proc.stdout)
        self.assertNotIn("--language-model-only", proc.stdout)

    def test_default_prefill_batch_is_8192_and_hub_rev_is_mcg_1017(self) -> None:
        env = _recipe()["serve"]["env"]
        self.assertEqual(env["MAX_NUM_BATCHED_TOKENS"], "8192")
        self.assertEqual(env["MM_ENCODER_TP_MODE"], "data")
        self.assertEqual(env["SNAPSHOT_SHA"], HUB_REV)
        self.assertEqual(env["MODEL"], HUB_MODEL)
        self.assertEqual(env["SERVED_NAME"], SERVED_NAME)
        self.assertIn("mcg", HUB_REV)
        self.assertNotIn("mul1", HUB_REV)
        run = _read("run.sh")
        self.assertIn('MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"', run)
        self.assertIn('MM_ENCODER_TP_MODE="${MM_ENCODER_TP_MODE:-data}"', run)
        row = _defaults_row("`--max-num-batched-tokens`")
        self.assertIn("8192", row)
        self.assertIn("data", _defaults_row("`--mm-encoder-tp-mode`"))
        readme = _read("README.md")
        self.assertIn("`2048` is the override", readme)
        self.assertIn(f"hf download {HUB_MODEL} --revision {HUB_REV}", readme)

    def test_four_session_defaults(self) -> None:
        """MAX_NUM_SEQS=4 at a 500,000-token window, packed KV groups, batched SWA metadata (perf2).

        4 x 500K fits the 3.875 GiB pool at MAX_NUM_BATCHED_TOKENS=8192 without preemption (CPU:
        3.82 GiB needed); 4 x 524,288 does not (3.99), so the window is 500,000, not 2^19.
        """
        env = _recipe()["serve"]["env"]
        self.assertEqual(env["MAX_NUM_SEQS"], "4")
        self.assertEqual(env["MAX_MODEL_LEN"], "500000")
        self.assertEqual(env["MAX_NUM_BATCHED_TOKENS"], "8192")
        self.assertEqual(env["DSV41_KV_PACKED_GROUPS"], "1")
        self.assertEqual(env["DSV41_INDEXER_EXPANDED_TABLE_LAZY"], "1")
        self.assertEqual(env["DSV41_SWA_META_BATCHED"], "1")
        self.assertEqual(env["DSV41_SWA_META_FUSED"], "1")  # the batched path rides on it
        self.assertEqual(env["MM_PROCESSOR_CACHE_GB"], "0.25")
        self.assertEqual(env["PREFIX_CACHE_RETENTION_INTERVAL"], "4096")
        self.assertEqual(int(env["PREFIX_CACHE_RETENTION_INTERVAL"]) % 128, 0)  # scheduler block 128
        self.assertEqual(_defaults_row("`--max-num-seqs`"), "| `--max-num-seqs` | 4 |")
        self.assertEqual(_defaults_row("`--max-model-len`"), "| `--max-model-len` | 500000 |")
        self.assertIn("DSV41_KV_PACKED_GROUPS=1", _defaults_row("KV cache groups"))

    def test_mm_cache_and_prefix_retention_flags_reach_both_ranks(self) -> None:
        container_env, dry_run, image_and_args = _harness()
        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        for role in ("head", "worker"):
            _, args = image_and_args(res[role])
            want_mm_cache = "0.25" if role == "head" else "0"
            self.assertEqual(args[args.index("--mm-processor-cache-gb") + 1], want_mm_cache, role)
            self.assertEqual(args[args.index("--prefix-cache-retention-interval") + 1], "4096", role)
            env = container_env(res[role])
            self.assertEqual(env["DSV41_KV_PACKED_GROUPS"], "1", role)
            self.assertEqual(env["DSV41_SWA_META_BATCHED"], "1", role)
        res = dry_run(MM_PROCESSOR_CACHE_GB="2", PREFIX_CACHE_RETENTION_INTERVAL="8192")
        for role in ("head", "worker"):
            _, args = image_and_args(res[role])
            want_mm_cache = "2" if role == "head" else "0"
            self.assertEqual(args[args.index("--mm-processor-cache-gb") + 1], want_mm_cache, role)
            self.assertEqual(args[args.index("--prefix-cache-retention-interval") + 1], "8192", role)
        # An empty value keeps the default (generated block); 0 is vLLM's own default policy.
        res = dry_run(LANGUAGE_MODEL_ONLY="1", PREFIX_CACHE_RETENTION_INTERVAL="0")
        for role in ("head", "worker"):
            _, args = image_and_args(res[role])
            self.assertNotIn("--mm-processor-cache-gb", args, role)
            self.assertEqual(args[args.index("--prefix-cache-retention-interval") + 1], "0", role)
        self.assertIn("MM_PROCESSOR_CACHE_GB", _worker_config())
        self.assertIn("PREFIX_CACHE_RETENTION_INTERVAL", _worker_config())

    def test_api_parity_serve_defaults_reach_both_ranks(self) -> None:
        """api-parity 2/5: serve defaults that move toward the DeepSeek API, the same on both ranks.

        No default effort (thinking on without one gets the encoder's high, 75, the API default),
        tool_choice "none" renders no tools, xgrammar pinned (under auto, a first json_schema that falls
        back to guidance breaks every later required or named tool_choice until restart), cached-token
        usage, and the API's 16 stop strings (vLLM's default is 4).
        """
        import json

        self.assertEqual(_recipe()["serve"]["env"]["VLLM_MAX_STOP_STRINGS"], "16")
        container_env, dry_run, image_and_args = _harness()
        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        for role in ("head", "worker"):
            _, args = image_and_args(res[role])
            self.assertEqual(json.loads(args[args.index("--default-chat-template-kwargs") + 1]), {"thinking": False}, role)
            self.assertEqual(json.loads(args[args.index("--structured-outputs-config") + 1]), {"backend": "xgrammar"}, role)
            self.assertIn("--exclude-tools-when-tool-choice-none", args, role)
            self.assertIn("--enable-prompt-tokens-details", args, role)
            self.assertEqual(container_env(res[role])["VLLM_MAX_STOP_STRINGS"], "16", role)
        res = dry_run(VLLM_MAX_STOP_STRINGS="4")
        for role in ("head", "worker"):
            self.assertEqual(container_env(res[role])["VLLM_MAX_STOP_STRINGS"], "4", role)
        self.assertIn("`high` (75)", _defaults_row("Default thinking"))
        self.assertIn("`VLLM_MAX_STOP_STRINGS=16`", _defaults_row("Stop strings"))

    def test_default_kv_cache_memory_is_the_release_pool(self) -> None:
        self.assertEqual(_recipe()["serve"]["env"]["KV_CACHE_MEMORY"], RELEASE_KV_CACHE_MEMORY)
        self.assertIn(
            f'KV_CACHE_MEMORY="${{KV_CACHE_MEMORY:-{RELEASE_KV_CACHE_MEMORY}}}"', _read("run.sh")
        )
        self.assertIn(RELEASE_KV_CACHE_MEMORY, _defaults_row("`--kv-cache-memory`"))

    def test_locator_prefers_refs_commit_over_named_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d)
            hub = _hub(cache)
            commit = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            (hub / "refs").mkdir(parents=True)
            (hub / "refs" / HUB_REV).write_text(commit + "\n")
            named = hub / "snapshots" / HUB_REV
            named.mkdir(parents=True)
            (named / "config.json").write_text("{}")
            snap = hub / "snapshots" / commit
            snap.mkdir(parents=True)
            (snap / "config.json").write_text("{}")
            proc = _resolve(str(cache))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), str(snap))

    def test_locator_falls_back_to_named_snapshot_when_refs_absent(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d)
            hub = _hub(cache)
            named = hub / "snapshots" / HUB_REV
            named.mkdir(parents=True)
            (named / "config.json").write_text("{}")
            proc = _resolve(str(cache))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), str(named))

    def test_locator_falls_back_to_named_snapshot_when_commit_dir_missing(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d)
            hub = _hub(cache)
            (hub / "refs").mkdir(parents=True)
            (hub / "refs" / HUB_REV).write_text("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n")
            named = hub / "snapshots" / HUB_REV
            named.mkdir(parents=True)
            (named / "config.json").write_text("{}")
            proc = _resolve(str(cache))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), str(named))

    def test_resolve_snapshot_only_exits_1_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            proc = _resolve(d)
            self.assertEqual(proc.returncode, 1)
            self.assertTrue(proc.stderr.strip())
            self.assertFalse(proc.stdout.strip())


class PublishPackTests(unittest.TestCase):
    def test_allow_omits_official_non_serve_trees(self) -> None:
        pub = _load_tool("tools/publish_pack.py", "publish_pack")
        for bad in ("inference/", "encoding/", "evaluation/", "assets/", "README.md"):
            self.assertNotIn(bad, pub.ALLOW)
        with tempfile.TemporaryDirectory() as d:
            src = Path(d)
            (src / "config.json").write_text("{}")
            (src / "LICENSE").write_text("MIT")
            (src / "tokenizer.json").write_text("{}")
            (src / "model-00001-of-00048.safetensors").write_bytes(b"x")
            for rel in (
                "README.md",
                "inference/run.py",
                "encoding/enc.bin",
                "evaluation/eval.py",
                "assets/logo.png",
            ):
                path = src / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("official")
            allowed = {p.relative_to(src).as_posix() for p in pub.iter_allowed(src)}
        self.assertEqual(
            allowed,
            {"config.json", "LICENSE", "tokenizer.json", "model-00001-of-00048.safetensors"},
        )


class ReadmeHowToTests(unittest.TestCase):
    def test_readme_stranger_serve_path(self) -> None:
        readme = _read("README.md")
        pack = _recipe()["links"]["pack"]
        self.assertEqual(pack, HUB_PACK_URL)
        self.assertIn(pack, readme)
        self.assertIn("git clone", readme)
        self.assertIn("hf download", readme)
        self.assertIn("docker build", readme)
        self.assertIn("./run.sh", readme)
        self.assertIn("python3 smoke_chat.py", readme)
        self.assertIn("python3 smoke_vision.py", readme)
        self.assertIn("python3 bench_decode.py", readme)
        self.assertIn("./stop.sh", readme)
        self.assertIn(f"hf download {HUB_MODEL} --revision {HUB_REV}", readme)
        self.assertIn(f"docker build -f docker/Dockerfile -t {IMAGE_TAG} docker", readme)
        self.assertIn("tools/build_pack_1017.py plan", readme)
        self.assertIn("--alloc tools/calib/alloc/expert_bits_2.70.json", readme)
        self.assertIn("--hessian-mode real", readme)
        for sept in ("--codebook mul1", "2.0bpw-mul1", "assemble_pack.sh"):
            self.assertNotIn(sept, readme)
        self.assertNotIn("once published", readme)
        self.assertNotIn("docker exec dsv41-quant", readme)

    def test_readme_clone_uses_github_default_main(self) -> None:
        readme = _read("README.md")
        clones = [
            line.strip()
            for line in readme.splitlines()
            if line.strip().startswith("git clone")
        ]
        repo = _recipe()["links"]["repo"]
        self.assertEqual(clones, [f"git clone {repo}.git"])
        self.assertIn(f"cd {repo.rsplit('/', 1)[1]}", readme)
        self.assertIn("The default branch is `main`.", readme)
        self.assertNotIn("recipe/dsv41-flash-exl3", readme)

    def test_measured_prose_c1_is_a_number_with_evidence(self) -> None:
        rows = _recipe()["measured"]["decode"]["rows"]
        row = next(
            r
            for r in rows
            if r["phase"] == "prose" and str(r["concurrency"]) == "1"
        )
        decode = float(row["decode"])
        self.assertGreater(decode, 0.0)
        evidence = row.get("evidence") or ""
        self.assertTrue(evidence, "measured prose c=1 needs an evidence path")
        self.assertTrue((ROOT / evidence).is_file(), evidence)

    def test_measured_lail_prose_c1_has_evidence(self) -> None:
        rows = _recipe()["measured"]["decode"]["rows"]
        row = next(
            r
            for r in rows
            if r["phase"] == "lail_prose" and str(r["concurrency"]) == "1"
        )
        decode = float(row["decode"])
        self.assertGreater(decode, 0.0)
        evidence = row.get("evidence") or ""
        self.assertTrue(evidence, "measured lail_prose c=1 needs an evidence path")
        self.assertTrue((ROOT / evidence).is_file(), evidence)

    def test_generated_speculative_row_matches_recipe(self) -> None:
        spec = _recipe()["serve"]["env"]["SPEC"]
        tokens = _recipe()["serve"]["env"]["NUM_SPECULATIVE_TOKENS"]
        row = _defaults_row("Speculative")
        self.assertIn(f"`SPEC={spec}`", row)
        if spec == "none":
            self.assertNotIn("DSpark", row)
        elif spec == "dspark":
            self.assertIn("DSpark", row)
            self.assertIn(tokens, row)
        else:
            self.fail(f"unexpected SPEC={spec!r}")


if __name__ == "__main__":
    unittest.main()
