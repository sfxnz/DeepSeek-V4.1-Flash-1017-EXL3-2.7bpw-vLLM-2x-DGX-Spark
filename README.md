# DeepSeek-V4.1-Flash-1017 EXL3 (2.7 bpw) on 2× DGX Spark

Serve [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) across two NVIDIA DGX Spark (GB10) nodes at tensor-parallel 2 using vLLM, DSpark speculative decoding, and the full DeepSeek API gateway (Chat Completions, Anthropic Messages, OpenAI Responses, tool calls, vision, reasoning).

- **Weight pack:** [sfxnz/DeepSeek-V4.1-Flash-1017-EXL3](https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3) @ `2.7bpw-mcg-hq` (mixed-K 2/3/4 EXL3 MCG routed experts, source MXFP8 dense/lm_head, NVMe Engram)
- **Image:** `dsv41-flash-exl3-sm121:e20-perf5` | **Served model:** `deepseek-ai/DeepSeek-V4.1-Flash-1017`
- **Headline (`e20-perf5`):** **2.28M KV tokens** (`6.0 GiB`, `4.56×` @ 500K) | **2,405 / 3,326 / 3,568-3,661 tok/s** cold prefill (4K / 16K / 64K) | **51.7 / 105.5 tok/s** C1 greedy (**39.4-42.2** L.A.I.L) | **275.3-276.2 tok/s** C4 structured (`+34.4%`) & **98.1-107.1** C4 prose | **135-145 ms** short TTFT (`-20%` to `-27%`) | **91.3 s** ready / **96.7 s** cold boot (`13.07 GB/s` RoCE co-load) | **GSM8K 98% / MMLU 92.1% / 9/9 needles / 8/8 API parity**

## Quick Start

Clone on the head node (`spark1`) and run `./run.sh`. The default branch is `main`.

```bash
git clone https://github.com/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark.git
cd DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark
./run.sh
```

That is all you need to run. On first launch, `./run.sh` automatically:
1. Builds `dsv41-flash-exl3-sm121:e20-perf5` on the head node (or layers `Dockerfile.e20` if `e19-perf4` is already present) and streams it to the worker (`spark2`). Set `AUTO_BUILD_IMAGE=0` to disable auto-build/sync.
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

Measured on `e20-perf5` (`2026-12-01`, `DROP_HOST_CACHES=1 SKIP_DOWNLOAD=1 AUDIT=strict WARMUP=1 ./run.sh`, steady host GPU clock lock; receipts in `results/2026-12-01-1017-perf5/`):

| Metric | `e20-perf5` (current) | `e19-perf4` | `e18-perf3` |
|---|---|---|---|
| **C1 Prose Decode** (L.A.I.L 512 tok, t=0.2) | **39.4-42.2 tok/s** (`-1.4 ms/step`) | 39.5-41.0 tok/s | 40.0 tok/s |
| **C1 Greedy** (`bench_decode.py` prose / structured) | **51.7 / 105.5 tok/s** (**52.1 / 55.7 ms/step**) | 50.1 / 103.1 tok/s (53.1 / 57.1 ms/step) | 51.7 / 104.3 tok/s |
| **C4 Aggregate** (4 distinct streams, prose / structured) | **98.1-107.1 / 275.3-276.2 tok/s** (uniform k=5; TTFT **226 ms**) | 101.1-105.1 / 204.9-207.1 tok/s (TTFT 363 ms) | 100.9 / 200.5 tok/s |
| **C4 Low-ITL Pareto Toggle** (`1-2:5,3-4:3`, `PER_BATCH_DRAFT=1`) | **105.1 / 211.4 tok/s** (**84.7 / 75.1 ms/step**) | 101.1-105.1 / 204.9-207.1 tok/s | 100.9 / 200.5 tok/s |
| **Cold Prefill** (`pp_novel`, 4K / 16K / 64K) | **2,405 / 3,326 / 3,568-3,661 tok/s** | 2,291 / 3,133 / 3,290-3,337 tok/s | 2,101 / 2,882 / 3,144-3,168 tok/s |
| **Warm Prefill** (`pp_warm`, 64K) | **3,337-3,479 tok/s** | 3,072-3,251 tok/s | 2,825 tok/s |
| **Short-Prompt Cold TTFT** (27 unique tok, `:8001` / `:8000`) | **145.0 / 135.3 ms** (`-19.8%` / `-26.8%`) | 180.9 / 184.8 ms (25 tok) | 159.9 / 164.7 ms |
| **KV Cache Capacity** (500K window, batch 8192) | **2,278,965 tokens** (`6.0 GiB`, `4.56×`) | 1,899,132 tokens (`5.0 GiB`, `3.80×`) | 1,471,832 tokens (`3.875 GiB`) |
| **Cold Startup** (`DROP_HOST_CACHES=1`, `WARMUP=1`) | **96.7 s** idle (`91.3 s` ready, **4.8 s** warmup) / **105.3 s** back-to-back | 113.0 s (`101.0 s` ready, 9.5 s warmup) | 119.3 s (`92.9 s` ready, 25.1 s warmup) |
| **Quality & Soak** (`--full` + `--api` + 4x256K soak) | **PASS** (14/14 full, 8/8 API, NLL `0.144748`, GSM8K `98/100`, MMLU `210/228`, tools `100%`, needle `9/9`, `1.024M`-tok soak PASS) | PASS (NLL `0.143957`, GSM8K `98/100`, MMLU `211/228`, needle `9/9`, soak PASS) | PASS (NLL `0.143918`, GSM8K `98/100`, MMLU `212/228`, needle `9/9`) |

<!-- BEGIN generated measured from recipe.yaml — edit recipe.yaml and run kit/render.py -->
| Phase | Concurrency | Decode tok/s (median per stream) | Aggregate tok/s | TTFT p50 |
|---|---|---:|---:|---:|
| prose | 1 | 51.7 | 51.7 | 0.18 s |
| prose | 2 | 38.5 | 74.6 | 0.21 s |
| structured | 1 | 105.5 | 105.5 | 0.19 s |
| structured | 2 | 91.7 | 183.4 | 0.20 s |
| prose_distinct | 4 | 26.7 | 98.1 | 0.27 s |
| structured_distinct | 4 | 68.9 | 275.3 | 0.23 s |
| lail_prose | 1 | 39.4 | 39.4 | 0.24 s |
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

Model weights take `97.73 GiB` per rank (Engram tables stay on NVMe via `DSV41_ENGRAM_DISK=1`). In `e20-perf5`, lazy `sitecustomize` hooks + uniform `k=5` 4-size FULL graph capture + explicit `odirect_loader` scratch release push the default packed KV pool (`DSV41_KV_PACKED_GROUPS=1`) to **`6.0 GiB`** (`KV_CACHE_MEMORY=6442450944`):

| `KV_CACHE_MEMORY` | KV Tokens (500K ctx) | 500K Concurrency | Min `MemAvailable` (`spark1 / spark2`) | Soak Result |
|---|---:|---:|---|---|
| `5.00 GiB` (`5368709120`, `e19-perf4`) | `1,899,132` | `3.80×` | `5.16 / 5.01 GiB` | PASS (4x256K soak, 0 preemptions) |
| **`6.00 GiB` (`6442450944`, default)** | **`2,278,965`** | **`4.56×`** | **`5.49 / 4.12 GiB`** | **PASS (4x256K 1.024M-tok soak, 0 preemptions, 0 B swap-out on spark2)** |

Pareto options at the same `6.0 GiB` UMA budget (zero extra RAM): set `PREFIX_CACHE_RETENTION_INTERVAL=8192` (~`2.75M` tokens) or `0` (~`3.46M` tokens, trading prefix-cache checkpoint density for higher total token capacity).

## Reference & Advanced Usage

<details>
<summary>Manual image build, pack download, and quality evaluation commands</summary>

If you prefer to pre-stage the pack or image manually instead of letting `./run.sh` handle it:

```bash
# 1. Download the 2.70 bpw pack (405.1 GB; keep xet enabled)
unset HF_HUB_DISABLE_XET
export HF_XET_HIGH_PERFORMANCE=1
hf download sfxnz/DeepSeek-V4.1-Flash-1017-EXL3 --revision 2.7bpw-mcg-hq

# 2. Build the full image from scratch (or layer Dockerfile.e20 on e19-perf4)
docker pull vllm/vllm-openai:deepseekv41-flash-0909@sha256:d84a123255b822fc22508635218000187221794f59c0694c33b0650d1e377d58
docker build -f docker/Dockerfile -t dsv41-flash-exl3-sm121:e20-perf5 docker
# Layered upgrade from e19-perf4:
# docker build -f docker/Dockerfile.e20 -t dsv41-flash-exl3-sm121:e20-perf5 docker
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
| Image | `dsv41-flash-exl3-sm121:e20-perf5` |
| Model | `sfxnz/DeepSeek-V4.1-Flash-1017-EXL3` revision `2.7bpw-mcg-hq` |
| `--tensor-parallel-size` / `--nnodes` | 2 / 2 |
| `--max-model-len` | 500000 |
| `--max-num-seqs` | 4 |
| `--max-num-batched-tokens` | 8192 |
| `--kv-cache-dtype` | `fp8` |
| `--kv-cache-memory` | 6442450944 |
| KV cache groups | packed, one layer-pattern repeat per group (`DSV41_KV_PACKED_GROUPS=1`, vLLM PR #60996): 50 groups on 46,080-byte blocks; `0` restores the image's 18 groups on 138,240-byte blocks |
| `--quantization` | `exl3` |
| Engram | disk (`DSV41_ENGRAM_DISK=1`) |
| `--block-size` | 64 |
| `--prefix-cache-retention-interval` | 4096 (sliding-window prefix-cache checkpoint every 4096 tokens; vLLM's default 0 keeps only the replay boundary) |
| Speculative | DSpark (`SPEC=dspark`): uniform `k=5` (`NUM_SPECULATIVE_TOKENS_PER_BATCH=0`) with adaptive verify `DSV41_DSPARK_ADAPTIVE=1` (TAU 0.15) and Blackwell zero-padding MXFP4 MoE GEMV `DSV41_DSPARK_MXFP4_GEMV=1`; set `NUM_SPECULATIVE_TOKENS_PER_BATCH=1-2:5,3-4:3 DSV41_DSPARK_PER_BATCH_DRAFT=1` for the lower-ITL C4 prose Pareto point |
| CUDA graphs | `FULL_AND_PIECEWISE`, capture sizes {1} ∪ {s·k, s·(k+1)} plus the short-prompt graph `DSV41_SHORT_PROMPT_GRAPH_SIZE=32` (`[1,5,6,10,12,15,18,20,24,32]` at uniform k=5, `s <= --max-num-seqs`; 4 target FULL sizes `{6,12,18,24}`), or {1} ∪ {s·K} ∪ {s·(k_c+1) : s ≤ c} when per-batch tiers are set (`ENFORCE_EAGER=0`, `DSV41_ALLOW_CUDA_GRAPHS=1`) |
| Engram prefetch / census / gather | `DSV41_ENGRAM_PREFETCH=1` `DSV41_ENGRAM_CENSUS=1` `DSV41_ENGRAM_GATHER_V2=1` |
| Engram prefill read-ahead | `DSV41_ENGRAM_WILLNEED=1` (gv2 calls with >= 512 rows fadvise their pages before the preadv loop) `DSV41_ENGRAM_PREFILL_AHEAD=1` (the next chunk's rows are read on 8 threads while the current chunk computes, and used only where they match the GPU's hash ids; `DSV41_ENGRAM_ASYNC_CHUNK0=1` default overlaps uncovered chunk-0 Table 0 with Layer 0 and Table 1 with Layers 0..13) `DSV41_ENGRAM_PREFILL_DIRECT=1` (512B O_DIRECT + Linux AIO QD=64 + in-block dedup for cold prefill rows, leaving page cache untouched; `0` restores buffered RWF_NOWAIT+DONTNEED) |
| lm_head | MXFP8 (`DSV41_LMHEAD_MXFP8=1`), needs an lm_head-MXFP8 pack (`2.7bpw-mcg-hq` is one: `tools/build_pack_1017.py` converts source shard 43); self-disarms on a bf16-head pack |
| Weight-load stream feed | `DSV41_STREAM_FEED=1` `DSV41_ODIRECT_LOAD=1` `DSV41_ODIRECT_COLOAD=1` (striped 2-node 4K-aligned pinned 128 MiB O_DIRECT + direct-CUDA RoCE co-load: each rank reads half the shards locally and exchanges over dual-rail RoCE at 13.07 GB/s target / 19.56 GB/s DSpark, 0 safe_open fallbacks; `DSV41_ODIRECT_COLOAD=0` reads every shard locally) |
| Decode levers | `DSV41_WOA_PREPACK=1` (needs the `dsv41-flash-exl3-sm121:e20-perf5` o_proj stage) `DSV41_DSPARK_SPARSE_MARKOV=1` `DSV41_DSPARK_SPARSE_MARKOV_TOPK=1024` `DSV41_DSPARK_MXFP4_GEMV=1` `DSV41_DSPARK_PER_BATCH_DRAFT=0` |
| Round-3 kernel bundle | `DSV41_P2B_COOP=2` (coop dataflow MoE kernel widened to `P2B_WIDE_ROWS=32` in `dsv41-flash-exl3-sm121:e20-perf5`) `DSV41_DENSE_GEMV=1` (`engram_wkv_tp`, `wo_b`, `wo_a M<=20`, `shared_down M<=24`) `DSV41_MHC_DET_SPLITS=16` (`T<=32`) `DSV41_ENGRAM_NATIVE_STAGE=1` (`DSV41_ENGRAM_NATIVE_MAX_TOKENS=32`, threaded for `n>=16`) `DSV41_ENGRAM_EARLY_HASH=1` `DSV41_ATTN_T2R_DEDUP=1` `DSV41_SWA_META_FUSED=1` `DSV41_SWA_META_BATCHED=1` `DSV41_MOE_PREP_FUSED=1` `DSV41_CANDIDATE_MASK_BOUNDED=1` `DSV41_INDEXER_WP_GEMV=1` (set one to `0` to turn it off) |
| KP add-ons (round 35, on since perf2) | `DSV41_PM_QOS_US=20` (a CPU wake-up latency request through `/dev/cpu_dma_latency`, host-wide while the serve runs) `DSV41_ENGRAM_WKV_TP=1` (Engram wkv column-parallel, half the rows per rank) `DSV41_MHC_DET_OVERLAP=1` (det mHC prenorm GEMM + sinkhorn under the next all-reduce); `0` turns one off |
| Prefill MoE | `DSV41_MOE_PREFILL_TC=1` `DSV41_MOE_PREFILL_BF16_OUT=1` (tensor-core EXL3 routed-MoE kernel with 2-CTA/SM cooperative gu_kernel, L2-slab pre-rotation, and Blackwell hardware bf16x2 `REDG` output epilogue for calls of >= 9 rows, prebuilt in `dsv41-flash-exl3-sm121:e20-perf5`; self-checked and verified against the stock path at boot; `0` = stock `exl3_moe` / fat path) |
| Prefill mHC fusion | `DSV41_MHC_PREFILL_FUSED=1` (bit-exact fused `mhc_prefill_mega` + `li_mega` + `post_only`/`li_only` + Sinkhorn coef cubin for eager prefill T >= 25, prebuilt in `dsv41-flash-exl3-sm121:e20-perf5`; zero TileLang JIT on warmup; self-checked bitwise at boot; `0` = stock TileLang) |
| Decoder replay (CED prefill skip) | `DSV41_DECODER_REPLAY_ROWS=2670`: in eager prefill steps layer 20 writes its KV for every row and layers 20-39 run on kept rows only: W >= 2414 keeps each prompt's last W rows (exact), 128 keeps each chunk's last 128 rows (the upstream/DeepSeek approximation), 0 is off; SWA blocks of skipped rows stay out of the prefix cache, so a later prompt reuses a trimmed prompt's KV only if it diverges no earlier than 64 tokens before the prompt's last 128-token boundary (with the prefix-end fallback), or at a shared-prefix junction: the second request sharing a system prompt keeps up to 2542 more decoder rows ending there and the third hits it, as with stock e15 |
| Prefix-end fallback | `DSV41_PREFIX_END_FALLBACK=1`: SWA groups also keep the prefix-cache tail one 128-token hit unit below each prompt end (and shared-prefix junction), so every resend or follow-up that diverges at the prompt end hits within 192 tokens; e15 alone misses for about half of all prompt lengths (0 = stock) |
| Prefix reply retention | `DSV41_PREFIX_REPLY_RETAIN=1`: SWA blocks filled during decode enter the prefix cache as they fill, so a follow-up that repeats the assistant reply verbatim hits within 192 tokens of the shared end instead of prefilling the reply again (0 = stock) |
| Prefill sharing | `DSV41_SCHED_PREFILL_CAP=2048` `DSV41_SCHED_DECODE_STEPS=1`: while the scheduler holds more than one request, each prefilling request takes at most CAP tokens per step and STEPS decode-only steps follow each step that carried prefill, so the other sessions keep decoding through a long prefill; a request alone in the scheduler is scheduled as stock (0 = stock) |
| NCCL AR-tail set | `HCA=rocep1s0f1,roceP2p1s0f1` `NCCL_CROSS_NIC=0` `NCCL_BUFFSIZE=1048576` `NCCL_LL128_BUFFSIZE=262144` `NCCL_PROTO=^LL128` `NCCL_MAX_NCHANNELS=8` `DSV41_NCCL_EAGER_TWIN=1` `DSV41_NCCL_GRAPH_MAX_CTAS=4` (split NCCL communicators: 4-CTA graph comm for decode, 8-CTA eager comm for prefill) |
| Memory hygiene | `DSV41_DROP_PAGE_CACHE=1` `DSV41_INDEXER_PREFILL_FACTOR=1` `DSV41_INDEXER_EXPANDED_TABLE_LAZY=1` `DSV41_PREFILL_EMPTY_CACHE_TOKENS=8192` `DSV41_PREFILL_EMPTY_CACHE_MEMAVAIL_GIB=4` `DSV41_PREFILL_EMPTY_CACHE_HOLD=1` (no release while a prompt is in flight unless MemAvailable < `DSV41_PREFILL_EMPTY_CACHE_FLOOR_GIB=3` GiB or the held pool grows more than `DSV41_PREFILL_EMPTY_CACHE_GROWTH_MIB=150` MiB beyond what the steps' peak need explains) `DSV41_PREFILL_EMPTY_CACHE_COUNT_PCP=1` (those MemAvailable rules count the free pages on the kernel's per-CPU lists) `DSV41_FAT_SCRATCH_SHARED=1` (one vllm_exl3 fat-expert scratch set) `DSV41_MODEL_LOOP_RELEASE=1` `DSV41_ATTN_OUT_DEFER=1` `DSV41_ENGRAM_POST_INPLACE=1` (prefill transient cuts, bit-identical) `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256` |
| Tokenizers / tools / reasoning | `deepseek_v41` |
| Vision | on (`LANGUAGE_MODEL_ONLY=0`) |
| `--mm-encoder-tp-mode` | data |
| `--mm-processor-cache-gb` | 1 (vLLM default 4, mirrored in the API server and EngineCore on the head) |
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
| Base container & vLLM backports | `vllm/vllm-openai:deepseekv41-flash-0909` (`sha256:d84a1232...`); [vllm-project/vllm](https://github.com/vllm-project/vllm) PR #60996, v0.32rc1, CED replay | Apache-2.0 (vLLM) + NVIDIA CUDA EULA |
| `vllm-exl3` plugin & p2b kernels | [vcruz305/vllm-exl3](https://github.com/vcruz305/vllm-exl3) @ `d3cfd394920360d69f820d2dc96f8292a9e10283` | AGPL-3.0-only (network-serving source obligation applies to patched builds) |
| `exllamav3` kernels & headers | [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) @ `5be886578ec80324c2c715269387be2058724b6e` | MIT (Copyright (c) 2025 Turboderp) |
| `deepseek-recipe` API gateway wheel | [deepseek-ai/deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) `0.2.0` (`sha256:7c31fa6e...`) | MIT |
| Vendored eval suites | GSM8K (OpenAI), MMLU (Hendrycks et al.), Project Gutenberg (`tests/quality/README.md`) | MIT / Public Domain |

Community inspirations credited in `NOTICE`: MiaAI-Lab (post-load shard page-cache drop and prefix-cache retention interval observations on GB10 UMA) and Tech2Wild / Kai (disk-backed Engram safetensors read pattern).
