> [!NOTE]
> **Newer flagship available:** Run [DeepSeek-V4.1-Flash-1214 EXL3 (58.61 tok/s C1 prose, 5,000 tok/s 64K prefill, 50.7 s cold boot)](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark).
> Browse all 1x and 2x NVIDIA DGX Spark recipes in [**spark-recipes**](https://github.com/sfxnz/spark-recipes).

# DeepSeek-V4.1-Flash-1017 EXL3 (2.7 bpw) on 2× DGX Spark

Serve [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) across two NVIDIA DGX Spark (GB10) nodes at tensor-parallel 2 using vLLM, DSpark speculative decoding, and the full DeepSeek API gateway (Chat Completions, Anthropic Messages, OpenAI Responses, tool calls, vision, reasoning).

- **Weight pack:** [sfxnz/DeepSeek-V4.1-Flash-1017-EXL3](https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3) @ `2.7bpw-mcg-hq` (mixed-K 2/3/4 EXL3 MCG routed experts, source MXFP8 dense/lm_head, NVMe Engram)
- **Image:** `dsv41-flash-exl3-sm121:e22-perf7` | **Served model:** `deepseek-ai/DeepSeek-V4.1-Flash-1017`
- **Headline (`e22-perf7`):** **3.04M lossless FP8 KV tokens** (`8.0 GiB`, `6.08×` @ 500K, `+33.3%`) | **2,684 / 4,059 / 4,499-4,572 tok/s** cold prefill (4K / 16K / 64K, `+14.3%` / `+16.1%`) | **53.9 / 120.9 tok/s** C1 greedy (**41.2** L.A.I.L) | **279.3 tok/s** C4 structured & **102.4** C4 prose | **91.0 ms** short TTFT (`:8000`) | **66.0 s** ready @ 8 GiB (**60.8 s** @ 6 GiB, `18.87 GB/s = 99.3%` co-load SOL) | **14/14 full / 8/8 API / GSM8K 98% / MMLU 92.5% / 9/9 needles / 0 sanitizer errors**

## Quick Start

Clone on the head node (`spark1`) and run `./run.sh`. The default branch is `main`.

```bash
git clone https://github.com/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark.git
cd DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark
./run.sh
```

That is all you need to run. On first launch, `./run.sh` automatically:
1. Builds `dsv41-flash-exl3-sm121:e22-perf7` on the head node (or layers `Dockerfile.e22` if `e21-perf6` is already present) and streams it to the worker (`spark2`). Set `AUTO_BUILD_IMAGE=0` to disable auto-build/sync.
2. Downloads the `2.7bpw-mcg-hq` weight pack (405.1 GB) on both nodes via `hf` with xet enabled (`SKIP_DOWNLOAD=1` skips downloads).
3. Downloads and sha256-verifies the pinned `deepseek-recipe` 0.2.0 API gateway wheel on the head node.
4. Launches TP=2 vLLM (on `127.0.0.1:8001`) + the DeepSeek API gateway (on `0.0.0.0:8000`), audits every patch, and runs warmup.

### Prerequisites
- Two DGX Spark nodes with exclusive GPUs, Docker, and `hf` (or `huggingface-cli`) installed on both nodes.
- Passwordless SSH from head to worker (`WORKER_HOST=spark2`) and ~450 GB free disk per node.
- Direct ConnectX link up between the two nodes. Defaults assume `HEAD_IP=10.100.8.1`, `WORKER_HOST=spark2`, `IFACE=enp1s0f1np1`, and dual-rail RoCE `HCA=rocep1s0f1,roceP2p1s0f1` (`NCCL_CROSS_NIC=0`). Export those variables before `./run.sh` if your fabric differs (check active `(Up)` devices with `ibdev2netdev`).

### Verify and Stop

```bash
python3 smoke_chat.py
python3 smoke_vision.py
python3 bench_decode.py --phase prose --concurrency 1
python3 tools/measure_lail_prose.py
```

Stop both nodes and the gateway from the head node:

```bash
./stop.sh
```

## Performance (2× DGX Spark)

Measured on `e22-perf7` (`2026-12-04`, `DROP_HOST_CACHES=1 SKIP_DOWNLOAD=1 AUDIT=strict WARMUP=1 ./run.sh`, steady 2,200 MHz host GPU clock lock; receipts in `results/2026-12-03-1017-perf7/`):

| Metric | `e22-perf7` (current) | `e21-perf6` | `e20-perf5` |
|---|---|---|---|
| **C1 Prose Decode** (L.A.I.L 512 tok, t=0.2) | **41.2 tok/s** (`41.0-42.5`, `+0.8%`) | 40.9 tok/s (40.3-41.9) | 39.4-42.2 tok/s |
| **C1 Greedy** (`bench_decode.py` prose / structured) | **53.9 / 120.9 tok/s** (pk **59.3 / 124.2**, `+6.5% / +17.1%`) | 50.6 / 103.2 tok/s (52.3 / 57.0 ms/step) | 51.7 / 105.5 tok/s (52.1 / 55.7 ms/step) |
| **C4 Aggregate** (4 distinct streams, prose / structured) | **102.4 / 279.3 tok/s** (96.9 / 85.1 ms/step, `+0.5% / +1.9%`) | 101.9 / 274.2 tok/s (TTFT 233 ms) | 98.1-107.1 / 275.3-276.2 tok/s (TTFT 226 ms) |
| **Cold Prefill** (`pp_novel`, 4K / 16K / 64K) | **2,684 / 4,059 / 4,499-4,572 tok/s** (`+2.0% / +14.3% / +16.1%`) | 2,632 / 3,550 / 3,876-3,888 tok/s | 2,405 / 3,326 / 3,568-3,661 tok/s |
| **Short-Prompt Cold TTFT** (`max_tokens=1`, `:8000` words=2 / 6) | **91.0 / 118.1 ms** (min **89.1 ms**, `-12.2%`; 0 DSpark kernels) | 103.6 / 119.2 ms (15-26 tok) | 135.3 ms (27 tok) |
| **KV Cache Capacity** (500K window, batch 8192) | **3,038,615 tokens** (`8.0 GiB` lossless FP8, `6.08×`, `+33.3%`; 4x256K soak PASS, 0 B `spark2` swap) | 2,278,965 tokens (`6.0 GiB`, `4.56×`; soak 304.1 s) | 2,278,965 tokens (`6.0 GiB`, `4.56×`; soak 338.5 s) |
| **Cold Startup** (`DROP_HOST_CACHES=1`, `WARMUP=1`) | **66.0 s** ready / **82.3 s** total @ 8 GiB (**60.8 s / 73.6 s** @ 6 GiB, `-24.5%`; co-load **18.87 GB/s = 99.3% SOL**) | 80.5 s ready / 87.2 s idle | 91.3 s ready / 96.7 s idle |
| **Quality & Hardware Audit** (`--full` + `--api` + sanitizer + soak) | **PASS** (14/14 full, 8/8 API, NLL `0.14583`, GSM8K `98%`, think `97.5%`, MMLU `92.54%` [211/228], tools `100%`, needle `9/9`, vision `Red`, `served_kl 0.0260`, `0/0` sanitizer errors, `1.024M`-tok soak PASS) | PASS (14/14 full, 8/8 API, NLL `0.144616`, GSM8K `97%`, MMLU `90.8%`, needle `9/9`) | PASS (NLL `0.144748`, GSM8K `98%`, MMLU `92.1%`, needle `9/9`) |

<!-- BEGIN generated measured from recipe.yaml — edit recipe.yaml and run kit/render.py -->
| Phase | Concurrency | Decode tok/s (median per stream) | Aggregate tok/s | TTFT p50 |
|---|---|---:|---:|---:|
| prose | 1 | 53.9 | 53.9 | 0.18 s |
| prose | 2 | 38.5 | 74.6 | 0.21 s |
| structured | 1 | 120.9 | 120.9 | 0.16 s |
| structured | 2 | 91.7 | 183.4 | 0.20 s |
| prose_distinct | 4 | 26.9 | 102.4 | 0.28 s |
| structured_distinct | 4 | 69.8 | 279.3 | 0.23 s |
| lail_prose | 1 | 41.2 | 41.2 | 0.22 s |
<!-- END generated measured -->

## API & Thinking

Port `8000` serves the DeepSeek API via `dsv41-api-gateway` (`deepseek-recipe` 0.2.0) in front of vLLM on `127.0.0.1:8001`. Set `API_GATEWAY=0` to expose vLLM directly on port `8000`.

| Route | Protocol |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions |
| `POST /v1/messages` | Anthropic Messages |
| `POST /v1/responses` | OpenAI Responses |

- **Thinking:** Off by default. Enable per request with `"thinking": {"type": "enabled"}` (or `chat_template_kwargs`).
- **Reasoning effort:** `minimal`/`low` = 50, `medium`/`high`/`xhigh` = 75 (default when thinking is on), `ultra`/`max` = 100.
- **Fallback:** vLLM-only fields (`structured_outputs`, `guided_*`, `prompt_logprobs`, etc.) pass through to vLLM automatically (`x-dsv41-gateway: fallback`; set `DSV41_GATEWAY_STRICT=1` to disallow fallback).
- **Concurrency cap:** `MAX_NUM_SEQS=4`, `MAX_MODEL_LEN=500000`, `MAX_NUM_BATCHED_TOKENS=8192` (`2048` is the override for long-prompt-heavy workloads). Read unified memory with `free -h` (never `nvidia-smi`).

## Memory & KV Cache

Model weights take `96.38 GiB` resident per rank (Engram tables stay on NVMe via `DSV41_ENGRAM_DISK=1`, Vision + Aligner `925.55 MiB` load on-demand via `DSV41_VISION_LAZY_LOAD=1` + `DSV41_VISION_RANK0_ONLY=1` and free immediately after encoding, and Engram `W_kv` collapses 5x via `DSV41_ENGRAM_WKV_COLLAPSE=1`). Combined with packed KV groups (`DSV41_KV_PACKED_GROUPS=1`), in-process headless worker (`DSV41_HEADLESS_INPROC=1`, reclaiming `1.12 GiB` on `spark2`), CUDA-clean Zygote CoW fork (`DSV41_STARTUP_ZYGOTE=1`), `MM_PROCESSOR_CACHE_GB=0.25`, and post-load/post-capture memory trimming, **`8.0 GiB`** (`KV_CACHE_MEMORY=8589934592`) is the default verified swap-free lossless FP8 KV budget:

| `KV_CACHE_MEMORY` | KV Tokens (500K ctx) | 500K Concurrency | Min `MemAvailable` (`spark1 / spark2`) | Soak Result |
|---|---:|---:|---|---|
| `6.00 GiB` (`6442450944`, `e21-perf6`) | `2,278,965` | `4.56×` | `4.28 / 3.85 GiB` | PASS (4x256K soak, 0 preemptions, 0 B `spark2` swap-out) |
| **`8.00 GiB` (`8589934592`, default)** | **`3,038,615`** | **`6.08×`** | **`4.57 / 4.40 GiB`** | **PASS (`e22-perf7`: 4x256K 1.024M-tok soak in `420.4 s`, 0 preemptions, 0 B `spark2` swap-out; post-soak Lazy Vision `Red` clean)** |

Pareto options at the same `8.0 GiB` UMA budget (zero extra RAM): set `PREFIX_CACHE_RETENTION_INTERVAL=8192` (~`3.67M` tokens) or `0` (~`4.61M` tokens, trading prefix-cache checkpoint density for higher total token capacity), or opt into `DSV41_NVME_KV_OFFLOAD=1` for contiguous `O_DIRECT` NVMe KV slab tiering beyond 128 GB UMA.

## Reference & Advanced Usage

<details>
<summary>Manual image build, pack download, and quality evaluation commands</summary>

If you prefer to pre-stage the pack or image manually instead of letting `./run.sh` handle it:

```bash
# 1. Download the 2.70 bpw pack (405.1 GB; keep xet enabled)
unset HF_HUB_DISABLE_XET
export HF_XET_HIGH_PERFORMANCE=1
hf download sfxnz/DeepSeek-V4.1-Flash-1017-EXL3 --revision 2.7bpw-mcg-hq

# 2. Build the full image from scratch (or layer Dockerfile.e22 on e21-perf6)
docker pull vllm/vllm-openai:deepseekv41-flash-0909@sha256:d84a123255b822fc22508635218000187221794f59c0694c33b0650d1e377d58
docker build -f docker/Dockerfile -t dsv41-flash-exl3-sm121:e22-perf7 docker
# Layered upgrade from e21-perf6:
# docker build -f docker/Dockerfile.e22 -t dsv41-flash-exl3-sm121:e22-perf7 docker
```

Quality and API parity gates:

```bash
# Full quality eval against vLLM directly (port 8001)
python3 tests/quality_eval.py --full --url http://127.0.0.1:8001 --out /tmp/q.json \
  --baseline results/2026-10-18-1017/quality-baseline/full.json

# DeepSeek API parity suite against gateway (port 8000)
python3 tests/quality_eval.py --api --baseline results/2026-10-22-1017-api-parity/APIG/api.json

# Isolated prefill/decode micro-bench
benches/micro.sh --contexts 4096 16384 65536 --runs 2
```

</details>

<details>
<summary>All serve defaults (generated from recipe.yaml)</summary>

<!-- BEGIN generated defaults from recipe.yaml — edit recipe.yaml and run kit/render.py -->
| Setting | Value |
|---|---|
| Image | `dsv41-flash-exl3-sm121:e22-perf7` |
| Model | `sfxnz/DeepSeek-V4.1-Flash-1017-EXL3` revision `2.7bpw-mcg-hq` |
| `--tensor-parallel-size` / `--nnodes` | 2 / 2 |
| `--max-model-len` | 500000 |
| `--max-num-seqs` | 4 |
| `--max-num-batched-tokens` | 8192 |
| `--kv-cache-dtype` | `fp8` |
| `--kv-cache-memory` | 8589934592 |
| KV cache groups | packed, one layer-pattern repeat per group (`DSV41_KV_PACKED_GROUPS=1`, vLLM PR #60996): 50 groups on 46,080-byte blocks; `0` restores the image's 18 groups on 138,240-byte blocks |
| `--quantization` | `exl3` |
| Engram | disk (`DSV41_ENGRAM_DISK=1`) |
| `--block-size` | 64 |
| `--prefix-cache-retention-interval` | 4096 (sliding-window prefix-cache checkpoint every 4096 tokens; vLLM's default 0 keeps only the replay boundary) |
| Speculative | DSpark (`SPEC=dspark`): uniform `k=5` (`NUM_SPECULATIVE_TOKENS_PER_BATCH=0`) with adaptive verify `DSV41_DSPARK_ADAPTIVE=1` (TAU 0.15) and Blackwell zero-padding MXFP4 MoE GEMV `DSV41_DSPARK_MXFP4_GEMV=1`; set `NUM_SPECULATIVE_TOKENS_PER_BATCH=1-2:5,3-4:3 DSV41_DSPARK_PER_BATCH_DRAFT=1` for the lower-ITL C4 prose Pareto point |
| CUDA graphs | `FULL_AND_PIECEWISE`, capture sizes {1} ∪ {s·k, s·(k+1)} plus optional short-prompt graph `DSV41_SHORT_PROMPT_GRAPH_SIZE=0` (`[1,5,6,10,12,15,18,20,24]` at uniform k=5, `s <= --max-num-seqs`; 4 target FULL sizes `{6,12,18,24}`, routing `T >= 25` to eager `moe_prefill_tc_fp8`), or {1} ∪ {s·K} ∪ {s·(k_c+1) : s ≤ c} when per-batch tiers are set (`ENFORCE_EAGER=0`, `DSV41_ALLOW_CUDA_GRAPHS=1`) |
| Engram prefetch / census / gather | `DSV41_ENGRAM_PREFETCH=1` `DSV41_ENGRAM_CENSUS=1` `DSV41_ENGRAM_GATHER_V2=1` |
| Engram prefill read-ahead | `DSV41_ENGRAM_WILLNEED=1` (gv2 calls with >= 512 rows fadvise their pages before the preadv loop) `DSV41_ENGRAM_PREFILL_AHEAD=1` (the next chunk's rows are read on 8 threads while the current chunk computes, and used only where they match the GPU's hash ids; `DSV41_ENGRAM_ASYNC_CHUNK0=1` default overlaps uncovered chunk-0 Table 0 with Layer 0 and Table 1 with Layers 0..13) `DSV41_ENGRAM_PREFILL_DIRECT=1` (512B O_DIRECT + Linux AIO QD=64 + in-block dedup for cold prefill rows, leaving page cache untouched; `0` restores buffered RWF_NOWAIT+DONTNEED) |
| lm_head | MXFP8 (`DSV41_LMHEAD_MXFP8=1`), needs an lm_head-MXFP8 pack (`2.7bpw-mcg-hq` is one: `tools/build_pack_1017.py` converts source shard 43); self-disarms on a bf16-head pack |
| Weight-load stream feed | `DSV41_STREAM_FEED=1` `DSV41_ODIRECT_LOAD=1` `DSV41_ODIRECT_COLOAD=1` `DSV41_FAST_LOAD=1` `DSV41_DIRECT_LOADER=1` (striped 2-node 4K-aligned pinned 128 MiB O_DIRECT + direct-CUDA RoCE co-load with C++17 direct-slot EXL3 scatter: 18.87 GB/s = 99.3% of 19.0 GB/s SOL, 0 safe_open fallbacks; `DSV41_ODIRECT_COLOAD=0` reads every shard locally) |
| Decode levers | `DSV41_WOA_PREPACK=1` (needs the `dsv41-flash-exl3-sm121:e22-perf7` o_proj stage) `DSV41_DSPARK_SPARSE_MARKOV=1` `DSV41_DSPARK_SPARSE_MARKOV_TOPK=1024` `DSV41_DSPARK_MXFP4_GEMV=1` `DSV41_DSPARK_PER_BATCH_DRAFT=0` |
| Round-3 kernel bundle | `DSV41_P2B_COOP=2` (coop dataflow MoE kernel widened to `P2B_WIDE_ROWS=32` in `dsv41-flash-exl3-sm121:e22-perf7`) `DSV41_DENSE_GEMV=1` (`engram_wkv_tp`, `wo_b`, `wo_a M<=20`, `shared_down M<=24`) `DSV41_MHC_DET_SPLITS=16` (`T<=32`) `DSV41_ENGRAM_NATIVE_STAGE=1` (`DSV41_ENGRAM_NATIVE_MAX_TOKENS=32`, threaded for `n>=16`) `DSV41_ENGRAM_EARLY_HASH=1` `DSV41_ATTN_T2R_DEDUP=1` `DSV41_SWA_META_FUSED=1` `DSV41_SWA_META_BATCHED=1` `DSV41_MOE_PREP_FUSED=1` `DSV41_CANDIDATE_MASK_BOUNDED=1` `DSV41_INDEXER_WP_GEMV=1` (set one to `0` to turn it off) |
| KP add-ons (round 35, on since perf2) | `DSV41_PM_QOS_US=20` (a CPU wake-up latency request through `/dev/cpu_dma_latency`, host-wide while the serve runs) `DSV41_ENGRAM_WKV_TP=1` (Engram wkv column-parallel, half the rows per rank) `DSV41_MHC_DET_OVERLAP=1` (det mHC prenorm GEMM + sinkhorn under the next all-reduce); `0` turns one off |
| Prefill MoE | `DSV41_MOE_PREFILL_TC=1` `DSV41_MOE_PREFILL_BF16_OUT=1` `DSV41_MOE_PREFILL_FP8=1` (tensor-core EXL3 routed-MoE kernel with fused Cauchy-Schwarz per-row FP8 E4M3 `m16n8k32` v4 gate/up and down kernels, 2-CTA/SM occupancy, L2-slab pre-rotation, and Blackwell hardware bf16x2 `REDG` output epilogue for calls of >= 9 rows, prebuilt in `dsv41-flash-exl3-sm121:e22-perf7`; self-checked and verified against the stock path at boot; `DSV41_MOE_PREFILL_FP8=0` restores fp16 `m16n8k16`, `DSV41_MOE_PREFILL_TC=0` restores stock `exl3_moe` / fat path) |
| Startup & UMA hygiene | `DSV41_ENGRAM_TOKMAP_CACHE=1` (disk-cached compressed Engram token map), `DSV41_APISERVER_PREWARM=1` (background APIServer prewarm + deferred `freeze_gc_heap`), `DSV41_POST_LOAD_TRIM=1` (post-load + post-capture `gc.collect()` + `malloc_trim(0)`), `DSV41_STARTUP_ZYGOTE=1` (CUDA-clean forkserver zygote), `DSV41_FAST_KV_PLANNER=1` (memoized KV planner), `DSV41_BOOT_SELFTEST_CACHE=1` (content-addressed boot self-test cache), `DSV41_HEADLESS_INPROC=1` (in-process follower worker), `DSV41_VISION_RANK0_ONLY=1` + `DSV41_VISION_LAZY_LOAD=1` (on-demand O_DIRECT Vision + RoCE broadcast), `DSV41_ENGRAM_WKV_COLLAPSE=1` (5x Engram W_kv key collapse) |
| Prefill mHC fusion | `DSV41_MHC_PREFILL_FUSED=1` (bit-exact fused `mhc_prefill_mega` + `li_mega` + `post_only`/`li_only` + Sinkhorn coef cubin for eager prefill T >= 25, prebuilt in `dsv41-flash-exl3-sm121:e22-perf7`; zero TileLang JIT on warmup; self-checked bitwise at boot; `0` = stock TileLang) |
| Decoder replay (CED prefill skip) | `DSV41_DECODER_REPLAY_ROWS=2670`: in eager prefill steps layer 20 writes its KV for every row and layers 20-39 run on kept rows only: W >= 2414 keeps each prompt's last W rows (exact), 128 keeps each chunk's last 128 rows (the upstream/DeepSeek approximation), 0 is off; SWA blocks of skipped rows stay out of the prefix cache, so a later prompt reuses a trimmed prompt's KV only if it diverges no earlier than 64 tokens before the prompt's last 128-token boundary (with the prefix-end fallback), or at a shared-prefix junction: the second request sharing a system prompt keeps up to 2542 more decoder rows ending there and the third hits it, as with stock e15 |
| Prefix-end fallback | `DSV41_PREFIX_END_FALLBACK=1`: SWA groups also keep the prefix-cache tail one 128-token hit unit below each prompt end (and shared-prefix junction), so every resend or follow-up that diverges at the prompt end hits within 192 tokens; e15 alone misses for about half of all prompt lengths (0 = stock) |
| Prefix reply retention | `DSV41_PREFIX_REPLY_RETAIN=1`: SWA blocks filled during decode enter the prefix cache as they fill, so a follow-up that repeats the assistant reply verbatim hits within 192 tokens of the shared end instead of prefilling the reply again (0 = stock) |
| Prefill sharing | `DSV41_SCHED_PREFILL_CAP=2048` `DSV41_SCHED_DECODE_STEPS=1`: while the scheduler holds more than one request, each prefilling request takes at most CAP tokens per step and STEPS decode-only steps follow each step that carried prefill, so the other sessions keep decoding through a long prefill; a request alone in the scheduler is scheduled as stock (0 = stock) |
| NCCL AR-tail set | `HCA=rocep1s0f1,roceP2p1s0f1` `NCCL_CROSS_NIC=0` `NCCL_BUFFSIZE=1048576` `NCCL_LL128_BUFFSIZE=262144` `NCCL_PROTO=^LL128` `NCCL_MAX_NCHANNELS=8` `DSV41_NCCL_EAGER_TWIN=1` `DSV41_NCCL_GRAPH_MAX_CTAS=4` (split NCCL communicators: 4-CTA graph comm for decode, 8-CTA eager comm for prefill) |
| Memory hygiene | `DSV41_DROP_PAGE_CACHE=1` `DSV41_INDEXER_PREFILL_FACTOR=1` `DSV41_INDEXER_EXPANDED_TABLE_LAZY=1` `DSV41_PREFILL_EMPTY_CACHE_TOKENS=8192` `DSV41_PREFILL_EMPTY_CACHE_MEMAVAIL_GIB=4` `DSV41_PREFILL_EMPTY_CACHE_HOLD=1` (no release while a prompt is in flight unless MemAvailable < `DSV41_PREFILL_EMPTY_CACHE_FLOOR_GIB=3` GiB or the held pool grows more than `DSV41_PREFILL_EMPTY_CACHE_GROWTH_MIB=150` MiB beyond what the steps' peak need explains) `DSV41_PREFILL_EMPTY_CACHE_COUNT_PCP=1` (those MemAvailable rules count the free pages on the kernel's per-CPU lists) `DSV41_FAT_SCRATCH_SHARED=1` (one vllm_exl3 fat-expert scratch set) `DSV41_MODEL_LOOP_RELEASE=1` `DSV41_ATTN_OUT_DEFER=1` `DSV41_ENGRAM_POST_INPLACE=1` (prefill transient cuts, bit-identical) `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256` |
| Tokenizers / tools / reasoning | `deepseek_v41` |
| Vision | on (`LANGUAGE_MODEL_ONLY=0`) |
| `--mm-encoder-tp-mode` | data |
| `--mm-processor-cache-gb` | 0.25 (vLLM default 4, mirrored in the API server and EngineCore on the head) |
| 16-bit grayscale images | scaled to 8-bit by 1/257, as the DeepSeek API does (`DSV41_IMAGE_16BIT_GRAY=1`); Pillow alone clamps them to 255, almost white (0 = stock) |
| Default thinking | `thinking=false`, no default effort: a request that turns thinking on without `reasoning_effort` gets `high` (75), the DeepSeek API default |
| `tool_choice: none` | renders no tools (`--exclude-tools-when-tool-choice-none`), as the DeepSeek API does |
| Structured outputs | xgrammar, pinned (`--structured-outputs-config '{"backend":"xgrammar"}'`): under `auto` the first structured request fixes the engine's only backend, and a `json_schema` that falls back to guidance makes every later required or named `tool_choice` fail until restart; a schema xgrammar cannot compile is a 400 instead |
| Stop strings | up to 16 per request (`VLLM_MAX_STOP_STRINGS=16`, the DeepSeek API's limit; at vLLM's default of 4, a fifth stop string is a 400) |
| Usage | `prompt_tokens_details.cached_tokens` (`--enable-prompt-tokens-details`); on `/v1/messages`, cached tokens move from `input_tokens` to `cache_read_input_tokens` |
| API gateway | on (`API_GATEWAY=1`): `dsv41-api-gateway` on the head (no GPU, `--memory 3g`, `--restart on-failure:3`) serves the DeepSeek API (deepseek-recipe 0.2.0: Chat Completions, Anthropic Messages, Responses) on port 8000, in front of vLLM on `127.0.0.1:8001` (`VLLM_ENABLE_SCALE_OUT_ENDPOINTS=1` and `--max-logprobs 21` on both ranks); a request the API rejects or one with a vLLM-only field goes to vLLM unchanged (`x-dsv41-gateway: fallback`); `API_GATEWAY=0` serves vLLM on `0.0.0.0:8000` without either |
| Gateway options | `DSV41_GATEWAY_STRICT=0` (1: the API's error instead of the vLLM fallback) `DSV41_GATEWAY_BLOCK_PRIVATE_URLS=0` (1: refuse image URLs that resolve to loopback, private, link-local, multicast or reserved addresses, redirects included) |
| deepseek-recipe wheel | the PyPI wheel pinned by URL and sha256 in recipe.yaml (`GATEWAY_WHEEL_URL`, `GATEWAY_WHEEL_SHA256`), fetched on the head at the first gateway boot (never with `SKIP_DOWNLOAD=1`; a wheel already in `~/.cache/dsv41-gateway/` is used) and sha256-checked before it is unpacked there |
| Post-ready | engagement audit of both ranks' logs and the gateway's (`AUDIT=warn`; `strict` fails the boot, `off` skips), then greedy, t=0.7, ~3k/~1k/~300-token nonce prefill and small-image warmup requests through port 8000 (`WARMUP=1`) |
| API | `http://<head>:8000/v1` |
| Container | `dsv41-flash-exl3` (vLLM, both nodes), `dsv41-api-gateway` (API gateway, head) |
| Master port | 29524 |
<!-- END generated defaults -->

</details>

<details>
<summary>How the 2.70 bpw pack was made & how to rebuild it</summary>

Only the routed experts (40 layers × 384) are re-encoded from source MXFP4 to mixed-K EXL3 MCG trellis (`K ∈ {2, 3, 4}`, mean `2.70 bpw`, `tools/calib/alloc/expert_bits_2.70.json`) using ExLlamaV3 1.5.1 with real activation Hessians (`410,542` tokens). Dense/attention/shared/indexer weights stay source MXFP8, `lm_head` is MXFP8, DSpark drafter weights stay source MXFP4, and Engram tables stay FP8 on NVMe.

Served KL against the native unquantized 1017 model (`tools/served_kl.py`, 72 held-out rows / 92,818 tokens): **0.025 nats/token** overall (`95.3%` top-1 agreement; Code `0.008`, Tool calls `0.009`, Math `0.010`, Chat `0.022`).

To rebuild the pack from scratch (~14 h on 2× Spark using `docker/Dockerfile.quant151`):

```bash
python3 tools/download_official.py
python3 tools/calib/data/build.py --out <data dir>/calib
python3 tools/build_pack_1017.py plan --alloc tools/calib/alloc/expert_bits_2.70.json --hessian-mode real
python3 tools/phase_c.py split --alloc tools/calib/alloc/expert_bits_2.70.json
# Run phase_c.py run on spark1 and spark2, then assemble:
python3 tools/build_pack_1017.py assemble --node spark1 --out <out dir> \
  --src ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170
```

</details>

## Licenses and credits

See [NOTICE](NOTICE) for full third-party attribution and upstream license notices.

| Component | Source / Pin | License |
|---|---|---|
| Recipe scripts, patches, harnesses | This repository (`LICENSE`) | MIT |
| Source model weights | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) @ `1bae0e1088993b9b82de08f59de5be5a34e42170` | MIT |
| EXL3 2.70 bpw weight pack | [sfxnz/DeepSeek-V4.1-Flash-1017-EXL3](https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3) @ `2.7bpw-mcg-hq` | MIT |
| Base container & vLLM backports | `vllm/vllm-openai:deepseekv41-flash-0909` (`sha256:d84a1232...`, `v0.1.dev20904+g179dd0fa9`); [vllm-project/vllm](https://github.com/vllm-project/vllm) PR #60996, v0.32rc1, CED replay, `fused_inv_rope_fp8_quant.py` | Apache-2.0 (vLLM) + NVIDIA CUDA EULA |
| `vllm-exl3` plugin & p2b kernels | [vcruz305/vllm-exl3](https://github.com/vcruz305/vllm-exl3) @ `d3cfd394920360d69f820d2dc96f8292a9e10283` | AGPL-3.0-only (network-serving source obligation applies to patched builds) |
| `exllamav3` kernels & headers | [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) @ `5be886578ec80324c2c715269387be2058724b6e` | MIT (Copyright (c) 2025 Turboderp) |
| FlashInfer (`mm_mxfp8` cuDNN & `sparse_mla_sm120/prefill_kernel.cuh`) | [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) `v0.6.18` @ `39c024e2b5a17679ce442c7a31fd10e13e07df2b` (`mla_prefill_fused_f8.{cuh,cu,py}`) | Apache-2.0 + NVIDIA BSD-3-Clause |
| `deepseek-recipe` API gateway wheel | [deepseek-ai/deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) `0.2.0` (`sha256:7c31fa6e...`) | MIT |
| Vendored eval suites | GSM8K (OpenAI), MMLU (Hendrycks et al.), Project Gutenberg (`tests/quality/README.md`) | MIT / Public Domain |

Community inspirations and algorithmic references credited in `NOTICE`: [Snowflake ArcticInference](https://github.com/snowflakedb/ArcticInference) (`aca5d9a8a62474035c15d114d40a01abc8c94b51`, Apache-2.0) and Blumer et al. (1985) for Suffix Automaton speculative drafting, MiaAI-Lab (post-load shard page-cache drop and prefix-cache retention interval observations on GB10 UMA), and Tech2Wild / Kai (disk-backed Engram safetensors read pattern).
