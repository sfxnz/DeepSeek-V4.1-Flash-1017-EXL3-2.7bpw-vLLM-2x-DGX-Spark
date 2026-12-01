# Serve DeepSeek-V4.1-Flash-1017 EXL3 2.7 bpw on 2× DGX Spark

Serve an EXL3 pack of [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (source commit `1bae0e1088993b9b82de08f59de5be5a34e42170`, MIT) across two NVIDIA DGX Spark (GB10) nodes at tensor-parallel 2 with vLLM. The pack is [sfxnz/DeepSeek-V4.1-Flash-1017-EXL3](https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3) at revision `2.7bpw-mcg-hq`. The image is `dsv41-flash-exl3-sm121:e19-perf4`. The served model name is `deepseek-ai/DeepSeek-V4.1-Flash-1017`.

Native MXFP4 and MXFP8 weights are about 510 GB and do not fit 2× Spark UMA. The pack re-encodes only the routed experts (40 layers × 384, source MXFP4) as EXL3 MCG trellis with an integer K in {2, 3, 4} per layer and projection group (GU = gate+up, D = down). The routed mean is exactly 2.70 bpw. K is not uniform: the allocation puts the bits where the measured sensitivity of the official 1017 model is highest. Jointly perturbed, the chosen allocation scores KL_eq 0.050, against 0.088 for uniform 3/2 at 2.67 bpw and 0.137 for uniform 2/2 at 2.0 bpw ([How the pack was made](#how-the-pack-was-made)). The experts are encoded with real activation Hessians. Everything else keeps the source dtypes, the lm_head is MXFP8, and the Engram tables stay on NVMe (`DSV41_ENGRAM_DISK=1`).

With the current `e19-perf4` defaults (2026-12-01, `results/2026-12-01-1017-perf4/`), the pack cold-boots in **113 s** (`101 s` vLLM ready, `9.5 s` zero-TileLang-JIT warmup, `0` `safe_open` fallbacks; `5.8x` faster than `e16`), allocates **1,899,132 KV tokens** from a **5.0 GiB** packed KV pool (`3.80x` @ 500K, `+29.0%` over `e18-perf3`), prefills novel prompts at **2,291 tok/s (4K) / 3,133 tok/s (16K) / 3,290-3,337 tok/s (64K)**, and decodes at **39.5-41.0 tok/s** on L.A.I.L prose (`50.1 tok/s` greedy prose, `103.1 tok/s` structured at c=1) and **101.1-105.1 tok/s** prose / **204.9-207.1 tok/s** structured aggregate at c=4 (`88.1 / 77.1 ms/step`). It passes the full quality eval (`tests/quality_eval.py --full`: NLL `0.143957`, GSM8K `98/100`, GSM8K with thinking `39/40`, MMLU `211/228`, tools `22/22` & `8/8`, needle `9/9`, vision `Red`) and holds four concurrent 256K sessions (`1.02M` resident tokens) with `0` preemptions and `>= 5.01 GiB` `MemAvailable` on both nodes ([Memory and context](#memory-and-context)). Earlier `perf2` (`results/2026-10-19-1017-perf2/FINAL/`) and release `boot D1` (`2026-10-18`, 256K/500K/1M needles, 0.0253 nats/token served KL across all 72 panel rows, 60-minute soak) baselines are kept below for history.

This recipe replaces the September recipe for `deepseek-ai/DeepSeek-V4.1-Flash` (2.0 bpw pack, rounds 1-36): [sfxnz/DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark](https://github.com/sfxnz/DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark) @ `3de9146`. Its numbers are history, not this pack's.

Clients talk to the DeepSeek API: a gateway built on DeepSeek's deepseek-recipe sits in front of vLLM and serves Chat Completions, Anthropic Messages and Responses ([API](#api)). Default thinking is off. Turn it on per request with `"thinking": {"type": "enabled"}`, or with `chat_template_kwargs` as before. `reasoning_effort` takes the API's names: `minimal` and `low` give 50, `medium`, `high` and `xhigh` 75, `ultra` and `max` 100. Thinking on without an effort gets 75, the DeepSeek API default. With thinking on, a small `max_tokens` can return empty `content`.

## Prerequisites

You need:

- Two DGX Spark nodes
- Passwordless SSH from the head to `WORKER_HOST` (default `spark2`)
- Exclusive GPUs on both nodes. Do not start the serve while another `--gpus all` container is up.
- About 450 GB free disk per node: the pack is 405.1 GB (377.2 GiB) and the image about 24 GB. The source model is not needed to serve.
- Hugging Face `hf` (or `huggingface-cli`) and Docker on both nodes
- On the head, `curl` and HTTPS access to `files.pythonhosted.org` at the first boot, for the API gateway's pinned deepseek-recipe wheel ([API](#api))

- The two Sparks' direct ConnectX link up, with an IPv4 address on the same subnet on `IFACE` on both nodes

The recipe defaults are `HEAD_IP=10.100.8.1` (the head's address on `IFACE`), `WORKER_HOST=spark2`, `IFACE=enp1s0f1np1`, and dual-rail RoCE `HCA=rocep1s0f1,roceP2p1s0f1` with `NCCL_CROSS_NIC=0`. If your fabric has only a single active ConnectX rail or different device names, export `HEAD_IP`, `WORKER_HOST`, `IFACE`, and `HCA` before `./run.sh`. `run.sh` pins `NCCL_IB_HCA` from `HCA` and the socket interfaces from `IFACE`; exporting `NCCL_IB_HCA` directly has no effect. GB10 exposes four HCAs and two are DOWN: pick the `(Up)` devices `ibdev2netdev` maps to your ConnectX links. Read unified memory with `free -h`. Never read VRAM from `nvidia-smi`.

In this README spark1 is the head and spark2 the worker.

## Clone the recipe

Clone on both nodes at the same commit (the worker needs `docker/` to build the image). `./run.sh` and `./stop.sh` run from the head's checkout; `run.sh` copies its patch directory to the worker. The default branch is `main`.

```bash
git clone https://github.com/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark.git
cd DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark
```

## Download the pack

Run the download on both nodes. Keep Hugging Face xet enabled. Do not set `HF_HUB_DISABLE_XET`. The revision is 405.1 GB (48 shards plus sidecars).

```bash
unset HF_HUB_DISABLE_XET
export HF_XET_HIGH_PERFORMANCE=1
hf download sfxnz/DeepSeek-V4.1-Flash-1017-EXL3 --revision 2.7bpw-mcg-hq
```

`hf download` writes `refs/2.7bpw-mcg-hq` and `snapshots/<commit>/`. `./run.sh` resolves that layout under `HF_CACHE` (default `~/.cache/huggingface`, the same path on both nodes); it does not read `HF_HOME`. If you download elsewhere, `export HF_CACHE=<that HF_HOME>` before `./run.sh`. A pack assembled locally at `snapshots/2.7bpw-mcg-hq` (Rebuild the pack) also works. If both exist, `run.sh` uses the Hub commit snapshot. If the pack is already in the Hub cache on a node, skip the download on that node.

## Build the image

On both nodes, from this repo:

```bash
docker pull vllm/vllm-openai:deepseekv41-flash-0909@sha256:d84a123255b822fc22508635218000187221794f59c0694c33b0650d1e377d58
docker build -f docker/Dockerfile -t dsv41-flash-exl3-sm121:e19-perf4 docker
```

If the image `dsv41-flash-exl3-sm121:e19-perf4` is already present, skip the pull and the build on that node. A node that already has `dsv41-flash-exl3-sm121:e18-perf3` can layer the perf4 stage on it instead of a full build: `docker build -f docker/Dockerfile.e19 -t dsv41-flash-exl3-sm121:e19-perf4 docker`. (`e18-perf3` layers `docker/Dockerfile.e18` on `e16-rows`, and `e16-rows` layers `docker/Dockerfile.e16` on `e15-kbits`.) `canonical-e14` alone cannot serve the mixed-K pack. `e15-kbits` serves it, but runs decode batches of 9..24 rows (three or four sessions) on the slower exllamav3 `exl3_moe` path.

Stock `vllm/vllm-openai` wheels do not load `DeepseekV41ForCausalLM`. The image starts from the pinned `deepseekv41-flash-0909` digest and overlays Engram-on-disk plus `vllm-exl3`. The K-bits stage (`docker/patch/widen_p2b_kbits.py`) builds the coop and dataflow MoE kernels at K 2/3/4 with K_gu ≠ K_d, reads `quantization_config.expert_bits` in the plugin, and runs mixed-K prefill on `exl3_moe_kmix`. Packs without `expert_bits` load as before. The rows stage (`docker/patch/widen_p2b_rows.py`) adds the dataflow MoE kernel for 9..24 decode rows, which three or four sessions verify at DSpark k=3 (`DSV41_P2B_WIDE=0` keeps the 8-row contract). The image also prebuilds the tensor-core prefill MoE extension (`docker/patch/moe_prefill_tc.py`, `DSV41_MOE_PREFILL_TC=1`); with edited kernel sources it compiles at first use (~1-2 min per rank). At boot each rank logs one `routed experts K_gu/K_d` line per layer, and the engagement audit checks them against the pack. The image carries a `dsv41.recipe.patches` label. `run.sh` warns, but still boots, when `IMAGE` lacks it.

## Run

If another `--gpus all` container is up, stop it first.

On the head node:

```bash
./run.sh
python3 smoke_chat.py
python3 smoke_vision.py
python3 bench_decode.py --phase prose --concurrency 1
python3 tools/measure_lail_prose.py
```

`./run.sh` starts the worker, then the head, then (once vLLM answers on `127.0.0.1:8001`) the API gateway, and returns when the serve is ready. It prints `==> Ready → http://127.0.0.1:8001/v1  (context=500000)` for vLLM and `==> Ready → http://127.0.0.1:8000/v1  (context=500000)` for the gateway, then `==> audit ok`, the warmup replies, and `==> Stop with: ./stop.sh`. Run the smokes after that. Follow the head with `docker logs -f dsv41-flash-exl3` and the gateway with `docker logs -f dsv41-api-gateway`.

The API is `http://127.0.0.1:8000/v1` ([API](#api)). The served model is `deepseek-ai/DeepSeek-V4.1-Flash-1017`. Cap is `MAX_NUM_SEQS=4`. Do not send a fifth stream. On `e19-perf4`, steady-state cold boot (`DROP_HOST_CACHES=1`, `WARMUP=1`) takes about **113 s** (`101 s` vLLM ready, `9.5 s` warmup, `~24 s` `O_DIRECT` model load, `0` `safe_open` fallbacks; first boot of a brand-new image ID populates the persistent host JIT cache in `~223 s`, down from `~11 minutes` on original boot D1).

The `smoke_chat.py` default prompt is `What is 17*19? Return only the integer.` Thinking is off. The pass is `content` matching `323` (`--expect ''` accepts any non-empty content). `smoke_vision.py` sends a 64x64 solid-red PNG as OpenAI `image_url`. It must not return HTTP 400 `is not a multimodal model`, and the answer must contain `red`. `bench_decode.py` is streamed greedy, thinking off, 200 completion tokens, 3-run median by default (the headline cell uses `--runs 9`).

If `ORCHESTRATE=auto` (the default) and SSH to `WORKER_HOST` fails, `run.sh` exits 1. It does not start a TP=2 head rank alone.

When you are done:

```bash
./stop.sh
```

Run it on the head. It removes the gateway `dsv41-api-gateway` and `dsv41-flash-exl3` on the head, then `dsv41-flash-exl3` on the worker over ssh. If it reports `Cannot SSH to <worker>`, run `docker rm -f dsv41-flash-exl3` on the worker.

The serve levers are the ones the September recipe promoted, all default-on: DSpark (perf2: the verify width per batch size, `NUM_SPECULATIVE_TOKENS_PER_BATCH=1-2:5,3-4:3`, with adaptive verify, `DSV41_DSPARK_ADAPTIVE=1`; `NUM_SPECULATIVE_TOKENS_PER_BATCH=0` restores one k, `NUM_SPECULATIVE_TOKENS=3`) with cudagraph capture sizes derived from the widths and `MAX_NUM_SEQS` (`[1,4,5,6,8,10,12,15,16,20]` at 4 sessions), `MAX_NUM_BATCHED_TOKENS=8192` (`2048` is the override for long-prompt-heavy workloads), the NCCL AR-tail set, the mem-hygiene bundle, Engram prefetch + gather v2 + census + `DSV41_ENGRAM_WILLNEED`, lm_head MXFP8 (`DSV41_LMHEAD_MXFP8=1`), `DSV41_STREAM_FEED`, `DSV41_WOA_PREPACK`, `DSV41_DSPARK_SPARSE_MARKOV` with `DSV41_DSPARK_SPARSE_MARKOV_TOPK=1024`, and the round-3 kernel bundle (`DSV41_P2B_COOP=2`, `DSV41_DENSE_GEMV=1`, `DSV41_MHC_DET_SPLITS=16`, `DSV41_ENGRAM_NATIVE_STAGE=1`, `DSV41_ENGRAM_EARLY_HASH=1`, `DSV41_ATTN_T2R_DEDUP=1`, `DSV41_SWA_META_FUSED=1`, `DSV41_MOE_PREP_FUSED=1`, `DSV41_CANDIDATE_MASK_BOUNDED=1`, `DSV41_INDEXER_WP_GEMV=1`), plus three of round 35's KP add-ons since perf2 (`DSV41_PM_QOS_US=20`, `DSV41_ENGRAM_WKV_TP=1`, `DSV41_MHC_DET_OVERLAP=1`). Set any `DSV41_*` lever to `0` to turn it off (`DSV41_DSPARK_SPARSE_MARKOV_TOPK=256` restores the round-34 top-k; `SPEC=none` turns speculative decoding off). `flags.md` has the per-flag record; the September A/B evidence is in the September recipe.

The 4-session defaults add packed KV groups (`DSV41_KV_PACKED_GROUPS=1`, vLLM PR #60996 on the image's planner), batched SWA decode metadata (`DSV41_SWA_META_BATCHED=1`, needs `DSV41_SWA_META_FUSED=1`), a ragged-batch guard in the sparse indexer (always on, from vLLM 0.32rc1), the indexer's expanded block table on first use only (`DSV41_INDEXER_EXPANDED_TABLE_LAZY=1`), `--mm-processor-cache-gb 1` and `--prefix-cache-retention-interval 4096`. Boot I3 ran them with the later perf2 levers off: c=1 prose 50.3 tok/s at 52.7 ms/step (the config-only 4-session baseline B0: 49.0 at 52.7), c=4 distinct prose 62.3 tok/s aggregate (B0 61.4), quick quality PASS (`results/2026-10-19-1017-perf2/I3/`).

## API

`./run.sh` serves the DeepSeek API through a gateway (`API_GATEWAY=1`, the default). The gateway, `gateway/dsv41_gateway.py`, runs on [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) 0.2.0, the library DeepSeek's API front end is built on. It runs in its own container on the head, `dsv41-api-gateway`: the serve image without its vLLM patches, no GPU. `--memory 3g` bounds image bursts; the gateway itself uses about 120-150 MiB. If it crashes or hits that cap, Docker restarts it, up to 3 times (`--restart on-failure:3`), so port 8000 comes back while vLLM is up. The next `./run.sh` removes a gateway whose vLLM container is gone. It answers on port 8000 (`PORT`). vLLM moves to `127.0.0.1:8001` (`VLLM_PORT`) and gives the gateway its token-in, token-out route `/inference/v1/generate` (`VLLM_ENABLE_SCALE_OUT_ENDPOINTS=1`). Both ranks also get `--max-logprobs 21`: the gateway asks vLLM for one logprob more than `top_logprobs`, so 20 stays exact.

The gateway serves three protocols:

| Route | Protocol |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions |
| `POST /v1/messages` | Anthropic Messages |
| `POST /v1/responses` | OpenAI Responses |

For each request it does what the DeepSeek API does. It validates the request, renders the V4.1 prompt and encodes it with the pack's tokenizer; a special-token spelling inside request text stays text. vLLM generates from those token IDs. The gateway parses the output (reasoning, DSML tool calls, stop sequences, logprobs, usage) into the API's response body or SSE stream. Images still go through vLLM's image processor, bound in the order of the prompt's placeholders.

Thinking:

- `"thinking": {"type": "enabled"}` or `{"type": "disabled"}`, on all three protocols. Without it, thinking stays off (the recipe default) unless the request names an effort.
- `reasoning_effort`: `minimal` and `low` render effort 50; `medium`, `high` and `xhigh` 75; `ultra` and `max` 100. Thinking on without an effort gets 75, the API default. An effort other than `none` on a request without `thinking` turns thinking on, as the API does.
- `chat_template_kwargs` still works on Chat Completions. `thinking` or `enable_thinking` (true or false) and a string `reasoning_effort` become the fields above, unless the request sets those itself. Any other key sends the request to vLLM unchanged.

Sampling follows the API:

- Thinking on: temperature 1.0 and `top_p` at least 0.95, whatever the request asks.
- Thinking off: the request's temperature, with `top_p` 1.0.
- `max_tokens` unset: 8192 with thinking off, 65536 with thinking on, 131072 at effort `ultra` or `max`, capped by the context left. The API refuses more than 393216.
- Stop strings end the answer only. They do not match inside reasoning or tool-call markup.
- `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `min_tokens`, `ignore_eos` and `seed` pass through to vLLM as before.

Anything that worked before keeps working. These requests go to vLLM unchanged:

- a request the API would refuse;
- a request whose `chat_template_kwargs` holds a key other than the thinking switches and the effort;
- a request with a vLLM-only field that changes the prompt, the grammar or the output: `continue_final_message`, `add_generation_prompt`, `chat_template`, `structured_outputs`, `guided_*`, `prompt_logprobs`, `echo`, `return_token_ids` and the rest of `FALLBACK_FIELDS` in `gateway/dsv41_gateway.py`.

Every response on the three routes carries `x-dsv41-gateway: api` or `x-dsv41-gateway: fallback`, and the gateway logs each fallback with its reason. `DSV41_GATEWAY_STRICT=1` returns the API's error instead of falling back.

The gateway proxies every other route to vLLM unchanged: `/v1/models`, `/v1/completions`, `/tokenize`, `/detokenize`, `/metrics` and the rest. `GET /health` answers 200 only while vLLM's does. `POST /dsv41/render/{chat,messages,responses}` returns the prompt token IDs, sampling and `max_tokens` the gateway would send, without generating. The gateway fetches image URLs itself; `DSV41_GATEWAY_BLOCK_PRIVATE_URLS=1` refuses loopback, private, link-local, multicast and reserved destinations, redirects included.

Port 8000 is the gateway, on every interface. Port 8001 is vLLM, on loopback only; tools on the head can still reach it there (`curl http://127.0.0.1:8001/v1/models`). `run.sh` refuses to start while either port is in use.

On the head, `run.sh` downloads the pinned wheel, `deepseek_recipe-0.2.0-cp310-abi3-manylinux_2_28_aarch64.whl`, from PyPI at the first gateway boot. It checks the wheel's sha256 against `recipe.yaml` before it unpacks it into `~/.cache/dsv41-gateway/deepseek_recipe-0.2.0/`, which the gateway mounts read-only. With `SKIP_DOWNLOAD=1` it never downloads: put the wheel in `~/.cache/dsv41-gateway/` yourself. The worker never needs the wheel, and the image is not rebuilt.

`API_GATEWAY=0` serves vLLM directly, as before the gateway: vLLM listens on `0.0.0.0:8000`, and there is no gateway container, scale-out route or `--max-logprobs 21`. `run.sh` then runs the same two `docker run` commands as before. vLLM directly ignores the `thinking` field (use `chat_template_kwargs`), refuses the effort names `minimal`, `medium`, `xhigh` and `ultra`, and samples with the request's own settings.

## Memory and context

The model takes 97.73 GiB per TP rank. The default KV pool is `KV_CACHE_MEMORY=5368709120` (**5.0 GiB**), up from `3.875 GiB` (`4160749568`) in `perf2`/`perf3`. The image's planner splits the 43 sliding-window layers and 4 compressed-KV layers into 18 KV groups on 138,240-byte blocks, and the ratio-1 group pays a full block for 46,080 bytes of pages. Packed groups (`DSV41_KV_PACKED_GROUPS=1`) give 50 groups on 46,080-byte blocks. Per-layer page sizes and kernels do not change. At the 500,000-token window and `MAX_NUM_BATCHED_TOKENS=8192`:

- `5.0 GiB` default (`e19-perf4`): **1,899,132 KV tokens (3.80×)**, `+29.0%` (`+427,300` tokens) over `3.875 GiB`.
- `3.875 GiB` (`perf2`/`perf3` baseline): 1,471,832 tokens (2.94×) at `8192` (1,793,682 / 3.59× at `4096`); stock 18 groups gave 964,308 (1.93×).
- Four sessions growing to 500,000 tokens at once, with no preemption, need 3.82 GiB at 8192; `5.0 GiB` leaves comfortable headroom for prefix-cache retention and concurrent bursts.

Packing also adds attention-metadata buffers outside the KV pool (28 more SWA builders, 2 more indexer builders). Every indexer builder used to allocate an expanded block table (B × blocks of one max-length request × 4 bytes) that only the flattened decode path reads; SM120 decode is native, so `DSV41_INDEXER_EXPANDED_TABLE_LAZY=1` allocates it on first use only. Estimated from the builders' allocations, per rank at 500,000 and 8192: 513 MiB with the image's grouping and allocation, 985 MiB packed, 374 MiB packed with the lazy table (4096: 256 / 492 / 187 MiB).

The `5.0 GiB` KV pool is unlocked by `perf4`'s `sitecustomize.py` `multiprocessing.resource_tracker` / `forkserver` guard, which stops Python helper processes from importing torch/vLLM (`733 -> 5.7 MiB` RSS on `spark1`, `1,119 -> 11.8 MiB` on `spark2`, reclaiming `~0.8-1.1 GiB` UMA per node). Measured `e19-perf4` KV sweep under 64K cold prefill + 4-session resident soak (`0` preemptions, `0` `spark2` swap-out):

- `4.50 GiB` (`4831838208`): `1,709,216` tokens (`3.42×`), min `MemAvailable` `5.78 / 5.63 GiB` (`spark1 / spark2`, 4x128K soak)
- `4.75 GiB` (`5100273664`): `1,804,182` tokens (`3.61×`), min `MemAvailable` `4.76 / 5.52 GiB` (4x128K soak)
- `5.00 GiB` (`5368709120`, default): **`1,899,132` tokens (`3.80×`)**, min `MemAvailable` `4.18 / 5.18 GiB` (4x128K soak) and **`5.16 / 5.01 GiB`** (4x256K `1.02M`-token soak, `results/2026-12-01-1017-perf4/soak_4x256k.log`)

`MemAvailable` on boot D1 (`MAX_NUM_SEQS=2`, 1M window, 18 KV groups; spark1 / spark2):

- minimum during boot: 4.6 / 5.4 GiB
- after the smokes: 4.3 / 5.9 GiB
- normal serving, including the 128k needle: ≥ 3.8 GiB
- minimum under the quality eval: 3.17 GiB on spark1 for about 10 s, during `quality_eval.py`'s NLL component (full-vocab `prompt_logprobs` logits on the head)
- 256k and 1M needles: spark1 dips to 2.1–2.8 GiB for 2 s or less at prefill boundaries, and to 1.8 GiB for 2 s or less while the API server tokenizes a 1M-token prompt (the engine is idle then)
- release boot r1: 4.4 / 5.2 GiB after the smokes and 4.1 / 5.5 GiB after the 60-minute soak; spark2's lowest sample over all tests was 3.6 GiB

These short dips use page cache and swap headroom and did not OOM. The default window is 500,000 tokens. A 1M-token request needs `MAX_MODEL_LEN=1048576`; with packed groups the pool holds 1.73× of one such request (CPU planner), and two 1M-token requests do not fit at once. With the 4-session defaults, MemAvailable minima per phase are in each perf2 boot's `numbers.txt` (`results/2026-10-19-1017-perf2/`); boot I3's lowest was 2.0 GiB on spark1 during the prefill micro bench.

The memory watchdog (stop at under 1.5 GiB on either node for two 2 s samples) never tripped on the release boots or on the perf2 defaults (FINAL); the perf2 memory arms that changed the prefill path tripped it (flags.md). After a prefill step of 8192 tokens or more (`DSV41_PREFILL_EMPTY_CACHE_TOKENS=8192`), the allocator releases its unused cached blocks while available memory is below 4 GiB (`DSV41_PREFILL_EMPTY_CACHE_MEMAVAIL_GIB=4`). Available memory is `MemAvailable` plus the free pages on the kernel's per-CPU lists (`DSV41_PREFILL_EMPTY_CACHE_COUNT_PCP=1`).

`MemAvailable` under-reports free memory on kernels 6.7 and later with `vm.percpu_pagelist_high_fraction=0` (the kernel default). The kernel auto-tunes each CPU's free page list up to 1/8 of the zone split over the CPUs: 774 MiB per CPU on a Spark (20 CPUs). Pages on those lists are free, but `MemFree` and `MemAvailable` do not count them; they come back when an allocation enters direct reclaim. On spark1, in a perf2 boot with the release defaults, `MemAvailable` fell to 1,724 MiB during 64K-token prefills while the lists held 4,123 MiB in the same second, and `MemAvailable` plus the lists never fell below 4,047 MiB; spark2's lists peaked at 1,809 MiB. The prefill hook and the perf2 campaign watchdog count the lists. Host tuning is optional, the user's choice, and needs root: `sudo sysctl vm.percpu_pagelist_high_fraction=512` caps each list at about 12 MiB and turns the auto-tuning off (`=0` restores it). The recipe does not set it, and no boot has measured it (`flags.md`, "Per-CPU free page lists").

## Quality eval

`tests/quality_eval.py` measures output quality against a running serve. It is stdlib-only and uses HTTP only. `--quick` covers:

- teacher-forced NLL on 40 public-domain passages (`prompt_logprobs`, with BOS)
- a decode-vs-prefill logprob probe
- 30 tool-call items (JSON-valid, exact-args and no-call rates)
- needle recall at 8k/32k × 3 depths, on generated filler
- a 12×2 greedy self-consistency control
- a c=2 sanity check
- the red-PNG vision check

`--full` adds GSM8K-100 with thinking off, GSM8K-40 with thinking on, MMLU 4×57, and the needle at 128k. The run exits 1 when a gate fails.

```bash
python3 tests/quality_eval.py --full --out /tmp/q.json \
  --baseline results/2026-10-18-1017/quality-baseline/full.json
```

The 1017 baselines were recorded on vLLM directly. Its default URL, port 8000, is now the API gateway, where the thinking-on GSM8K requests sample at temperature 1.0 (the API's policy) instead of greedy. `--url http://127.0.0.1:8001` gates on vLLM directly, as the baselines were recorded.

`--api` checks the API gateway against the DeepSeek API as deepseek-recipe 0.2.0 encodes it. `render` posts 52 fixture requests to `/dsv41/render` and compares prompt token IDs and the resolved thinking, effort, sampling and `max_tokens`; `toolflow`, `reasoning`, `structured`, `stream`, `messages`, `responses` and `errors` check live answers on all three APIs. Every answer must come from the API path (`x-dsv41-gateway: api`), so against vLLM directly it fails by design. Each component's invariants must hold; scored items gate with the Wilson rule against the baseline recorded on boot APIG. `tools/api_eval_fixtures.py --check` (with deepseek-recipe 0.2.0 importable) verifies the committed fixtures.

```bash
python3 tests/quality_eval.py --api --baseline results/2026-10-22-1017-api-parity/APIG/api.json
```

With `--baseline`, it gates on the following:

| Metric | Gate |
|--------|------|
| NLL | ≤ baseline + max(0.01, 3× repeat noise) nats |
| Decode probe | median \|Δlogprob\| ≤ baseline + 0.05, and greedy-text NLL ≤ baseline + 0.15 |
| Rates | Wilson 95% upper bound with one item of slack ((k+1)/n) ≥ baseline rate |
| Needle | found ≥ baseline |
| Golden flip hazard | ≤ 2× max(baseline A/A hazard, 0.005); the run's own A/A hazard has the same limit |

The golden flip hazard compares greedy text with the baseline's own greedy run, so it applies only when the baseline ran the same pack (weights). It gates kernel and numerics levers. A pack change is judged on paired NLL over the fixed passages, paired task scores and A/A self-consistency, and then the baseline is re-recorded on the new pack (ARMS.md step 6). Vision and c=2 must always pass. `--result saved.json --baseline other.json` re-gates two saved runs offline with no traffic, which is how an A/B compares two boots. Run it serialized: never next to a bench, and never with a third stream. The vendored data and licenses are in `tests/quality/README.md`.

The 1017 baseline for `2.7bpw-mcg-hq` is `results/2026-10-18-1017/quality-baseline/`, recorded on boot D1. `full.json` passed:

| Component | Result |
|---|---|
| NLL (40 passages) | 0.1445 nats/token (repeat delta 0.0018) |
| Decode probe | median \|Δlogprob\| 0.00069 |
| Tools | 22/22 exact args, 8/8 no-call |
| Needle | 9/9 (8k / 32k / 128k × 3 depths) |
| Self-consistency | 5/12 identical |
| c=2, vision | pass |
| GSM8K-100, thinking off | 97/100 |
| GSM8K-40, thinking on | 39/40 |
| MMLU 4×57 | 208/228 (91.2%) |

The quick baseline (`quality-baseline/quick.json`) was recorded on release boot r1: PASS, NLL 0.1430, decode median |Δlogprob| 0.00096, tools exact, needle 6/6, c=2 and vision pass.

**Long context.** Needle at 256k: 3/3 depths (10% / 50% / 90%), about 400 s per request end to end, roughly 650 tok/s prefill. Needle at 1,047,432 prompt tokens: 3/3 depths, 1908–1999 s per request, roughly 530 tok/s prefill. One request at a time; the KV pool held 1.06× a 1M request on those boot D1 settings (`results/2026-10-18-1017/boot-d1/long-needle*.txt`).

**Served KL against the native model.** `tools/served_kl.py` scores the live serve's `prompt_logprobs` (top 20) against the native unquantized 1017 model's top-128 logits on 72 held-out text rows (92,818 tokens). It measures the whole served stack, so engine numerics count against it as well as the quantization. Eval boot: `MAX_NUM_BATCHED_TOKENS=512 LANGUAGE_MODEL_ONLY=1`, because `prompt_logprobs` materialises full-vocab logits per chunk on the head.

| Domain | Tokens | KL (nats/token) | ΔNLL | Top-1 agreement |
|---|---:|---:|---:|---:|
| All | 92,818 | 0.025 | +0.0059 (+0.63%) | 95.3% |
| Chat | 25,682 | 0.022 | +0.0042 | 95.0% |
| Code | 17,116 | 0.008 | +0.0042 | 97.3% |
| Math | 21,969 | 0.010 | +0.0052 | 96.6% |
| Tool calls | 6,825 | 0.009 | −0.0006 | 96.9% |
| Multilingual | 13,436 | 0.036 | +0.0044 | 94.4% |
| Encyclopedic | 7,790 | 0.114 | +0.0251 | 88.1% |

Encyclopedic text loses the most. Rare-fact recall lives in the routed experts that 2.70 bpw compresses hardest, and the native model is already least certain there (NLL 1.86 against 0.93 overall). Code, math and tool calls are close to native. Evidence: `results/2026-10-18-1017/boot-eval/`.

**Soak.** A 60-minute c=2 run of mixed, answer-checked traffic on release boot r1 (`results/2026-10-18-1017/boot-r1/soak.json`): 4,296 requests, 0 HTTP errors, 4,295 correct. Tool calls 891/891, vision 862/862, prose 844/844, 32k needle 6/6, arithmetic 1,692/1,693. The one miss was a model arithmetic error (561×54 answered 30300, expected 30294; thinking off). Latency p50: arithmetic 0.39 s, vision 0.44 s, tool 1.62 s, 300-token prose 4.64 s.

**Second boot.** Release boot r1 reproduced boot D1: L.A.I.L prose 39.6 tok/s, greedy prose 50.0 tok/s, structured 75.8 tok/s at c=1 (`results/2026-10-18-1017/boot-r1/`).

## Defaults

<!-- BEGIN generated defaults from recipe.yaml — edit recipe.yaml and run kit/render.py -->
| Setting | Value |
|---|---|
| Image | `dsv41-flash-exl3-sm121:e19-perf4` |
| Model | `sfxnz/DeepSeek-V4.1-Flash-1017-EXL3` revision `2.7bpw-mcg-hq` |
| `--tensor-parallel-size` / `--nnodes` | 2 / 2 |
| `--max-model-len` | 500000 |
| `--max-num-seqs` | 4 |
| `--max-num-batched-tokens` | 8192 |
| `--kv-cache-dtype` | `fp8` |
| `--kv-cache-memory` | 5368709120 |
| KV cache groups | packed, one layer-pattern repeat per group (`DSV41_KV_PACKED_GROUPS=1`, vLLM PR #60996): 50 groups on 46,080-byte blocks; `0` restores the image's 18 groups on 138,240-byte blocks |
| `--quantization` | `exl3` |
| Engram | disk (`DSV41_ENGRAM_DISK=1`) |
| `--block-size` | 64 |
| `--prefix-cache-retention-interval` | 4096 (sliding-window prefix-cache checkpoint every 4096 tokens; vLLM's default 0 keeps only the replay boundary) |
| Speculative | DSpark (`SPEC=dspark`): the verify width follows the running batch size, `NUM_SPECULATIVE_TOKENS_PER_BATCH=1-2:5,3-4:3` (k=5 at 1-2 requests, k=3 at 3-4; the DSpark block is the largest k), with adaptive verify `DSV41_DSPARK_ADAPTIVE=1` (TAU 0.15); `NUM_SPECULATIVE_TOKENS_PER_BATCH=0` gives one k, `NUM_SPECULATIVE_TOKENS=3` |
| CUDA graphs | `FULL_AND_PIECEWISE`, capture sizes {1} ∪ {s·K} ∪ {s·(k_c+1) : s ≤ c} for the block K and the width k_c at batch size c (`[1,4,5,6,8,10,12,15,16,20]` at `1-2:5,3-4:3`), {1} ∪ {s·k, s·(k+1)} with one k (`[1,3,4,6,8,9,12,16]` at k=3), s and c up to `--max-num-seqs` (`ENFORCE_EAGER=0`, `DSV41_ALLOW_CUDA_GRAPHS=1`) |
| Engram prefetch / census / gather | `DSV41_ENGRAM_PREFETCH=1` `DSV41_ENGRAM_CENSUS=1` `DSV41_ENGRAM_GATHER_V2=1` |
| Engram prefill read-ahead | `DSV41_ENGRAM_WILLNEED=1` (gv2 calls with >= 512 rows fadvise their pages before the preadv loop) `DSV41_ENGRAM_PREFILL_AHEAD=1` (the next chunk's rows are read on 8 threads while the current chunk computes, and used only where they match the GPU's hash ids; `DSV41_ENGRAM_ASYNC_CHUNK0=1` default overlaps uncovered chunk-0 Table 0 with Layer 0 and Table 1 with Layers 0..13) `DSV41_ENGRAM_PREFILL_DIRECT=1` (512B O_DIRECT + Linux AIO QD=64 + in-block dedup for cold prefill rows, leaving page cache untouched; `0` restores buffered RWF_NOWAIT+DONTNEED) |
| lm_head | MXFP8 (`DSV41_LMHEAD_MXFP8=1`), needs an lm_head-MXFP8 pack (`2.7bpw-mcg-hq` is one: `tools/build_pack_1017.py` converts source shard 43); self-disarms on a bf16-head pack |
| Weight-load stream feed | `DSV41_STREAM_FEED=1` `DSV41_ODIRECT_LOAD=1` (double-buffered 128 MiB O_DIRECT safetensors loader with big-tensor aligned chunks, Engram-skip, and DSpark/VL shard filter: 45+3 O_DIRECT shards, 0 safe_open fallbacks) |
| Decode levers | `DSV41_WOA_PREPACK=1` (needs the `dsv41-flash-exl3-sm121:e19-perf4` o_proj stage) `DSV41_DSPARK_SPARSE_MARKOV=1` `DSV41_DSPARK_SPARSE_MARKOV_TOPK=1024` |
| Round-3 kernel bundle | `DSV41_P2B_COOP=2` (coop dataflow MoE kernel, needs the `dsv41-flash-exl3-sm121:e19-perf4` build) `DSV41_DENSE_GEMV=1` `DSV41_MHC_DET_SPLITS=16` `DSV41_ENGRAM_NATIVE_STAGE=1` `DSV41_ENGRAM_EARLY_HASH=1` `DSV41_ATTN_T2R_DEDUP=1` `DSV41_SWA_META_FUSED=1` `DSV41_SWA_META_BATCHED=1` `DSV41_MOE_PREP_FUSED=1` `DSV41_CANDIDATE_MASK_BOUNDED=1` `DSV41_INDEXER_WP_GEMV=1` (set one to `0` to turn it off) |
| KP add-ons (round 35, on since perf2) | `DSV41_PM_QOS_US=20` (a CPU wake-up latency request through `/dev/cpu_dma_latency`, host-wide while the serve runs) `DSV41_ENGRAM_WKV_TP=1` (Engram wkv column-parallel, half the rows per rank) `DSV41_MHC_DET_OVERLAP=1` (det mHC prenorm GEMM + sinkhorn under the next all-reduce); `0` turns one off |
| Prefill MoE | `DSV41_MOE_PREFILL_TC=1` (tensor-core EXL3 routed-MoE kernel with 2-CTA/SM cooperative gu_kernel and L2-slab pre-rotation for calls of >= 9 rows, prebuilt in `dsv41-flash-exl3-sm121:e19-perf4`; self-checked and verified against the stock path at boot; `0` = stock `exl3_moe` / fat path) |
| Prefill mHC fusion | `DSV41_MHC_PREFILL_FUSED=1` (bit-exact fused mhc_post + layer_input RMSNorm + standalone post_only/li_only + Sinkhorn coef for eager prefill T >= 25, prebuilt in `dsv41-flash-exl3-sm121:e19-perf4`; zero TileLang JIT on warmup; self-checked bitwise at boot; `0` = stock TileLang) |
| Decoder replay (CED prefill skip) | `DSV41_DECODER_REPLAY_ROWS=2670`: in eager prefill steps layer 20 writes its KV for every row and layers 20-39 run on kept rows only: W >= 2414 keeps each prompt's last W rows (exact), 128 keeps each chunk's last 128 rows (the upstream/DeepSeek approximation), 0 is off; SWA blocks of skipped rows stay out of the prefix cache, so a later prompt reuses a trimmed prompt's KV only if it diverges no earlier than 64 tokens before the prompt's last 128-token boundary (with the prefix-end fallback), or at a shared-prefix junction: the second request sharing a system prompt keeps up to 2542 more decoder rows ending there and the third hits it, as with stock e15 |
| Prefix-end fallback | `DSV41_PREFIX_END_FALLBACK=1`: SWA groups also keep the prefix-cache tail one 128-token hit unit below each prompt end (and shared-prefix junction), so every resend or follow-up that diverges at the prompt end hits within 192 tokens; e15 alone misses for about half of all prompt lengths (0 = stock) |
| Prefix reply retention | `DSV41_PREFIX_REPLY_RETAIN=1`: SWA blocks filled during decode enter the prefix cache as they fill, so a follow-up that repeats the assistant reply verbatim hits within 192 tokens of the shared end instead of prefilling the reply again (0 = stock) |
| Prefill sharing | `DSV41_SCHED_PREFILL_CAP=2048` `DSV41_SCHED_DECODE_STEPS=1`: while the scheduler holds more than one request, each prefilling request takes at most CAP tokens per step and STEPS decode-only steps follow each step that carried prefill, so the other sessions keep decoding through a long prefill; a request alone in the scheduler is scheduled as stock (0 = stock) |
| NCCL AR-tail set | `HCA=rocep1s0f1,roceP2p1s0f1` `NCCL_CROSS_NIC=0` `NCCL_BUFFSIZE=1048576` `NCCL_LL128_BUFFSIZE=262144` `NCCL_PROTO=^LL128` `NCCL_MAX_NCHANNELS=8` |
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

## Measured on 2× DGX Spark

Qualified `e19-perf4` defaults (2026-12-01, both nodes, `DROP_HOST_CACHES=1 SKIP_DOWNLOAD=1 AUDIT=strict WARMUP=1 ./run.sh`, 2,200 MHz clock lock; evidence in `results/2026-12-01-1017-perf4/`). Previous `e18-perf3` (2026-11-30), `perf2` boot FINAL (2026-10-20, `results/2026-10-19-1017-perf2/FINAL/`), and release boot D1 (2026-10-18, `results/2026-10-18-1017/boot-d1/`) are shown alongside for history.

| Cell | `e19-perf4` defaults (current) | `e18-perf3` (history) | `perf2` FINAL (history) | Release boot D1 (history) |
|---|---|---|---|---|
| L.A.I.L prose c=1 (512 tokens, t=0.2) | **39.5-41.0 tok/s** (acc 2.00-2.05) | 40.0 tok/s | 40.5 tok/s, 50.4 ms/step | 39.6 tok/s, 52.5 ms/step |
| `bench_decode.py` prose c=1 (200 tokens, greedy) | **50.1 tok/s**, 53.1 ms/step (acc 2.65) | 51.7 tok/s | 51.3 tok/s, 52.2 ms/step | 49.6 tok/s, 52.2 ms/step |
| `bench_decode.py` structured c=1 | **103.1 tok/s**, 57.1 ms/step (acc 5.88) | 104.3 tok/s | 103.6 tok/s, 56.8 ms/step | 77.0 tok/s, 51.4 ms/step |
| Four distinct prompts at once, aggregate (prose / structured, 5 runs) | **101.1-105.1 / 204.9-207.1 tok/s** (**88.1 / 77.1 ms/step**) | 100.9 / 200.5 tok/s (91.1 / 76.8 ms/step) | 96.4 / 201.1 tok/s (90.8 / 78.6 ms/step) | - |
| Prefill, novel text (`pp_novel`), 4k / 16k / 64k | **2,291 / 3,133 / 3,290-3,337 tok/s** | 2,101 / 2,882 / 3,144-3,168 tok/s | 1,830 / 2,236 / 2,932 tok/s | 795 / 755 / 733 tok/s |
| Prefill, warm (`pp_warm`), 4k / 16k / 64k | **2,049 / 2,885 / 3,072-3,251 tok/s** | 1,920 / 2,580 / 2,825 tok/s | 1,595 / 2,037 / 2,773 tok/s | 707 / 689 / 688 tok/s |
| Decode after 64k context | 40.6-51.9 tok/s (acc 2.43-3.03) | - | 45.1 tok/s | 48.1 tok/s |
| TTFT, short prompt (25 unique tokens, direct `:8001` / gateway `:8000`) | **180.9 / 184.8 ms** (`+3.9 ms` gateway) | 159.9 / 164.7 ms (`~13-20` tok) | 0.20 s | ~0.24 s |
| KV cache capacity (500K window, `MAX_NUM_BATCHED_TOKENS=8192`) | **1,899,132 tokens** (`5.0 GiB`, `3.80×`) | 1,471,832 tokens (`3.875 GiB`, `2.94×`) | 1,471,832 tokens (`3.875 GiB`, `2.94×`) | 964,308 tokens (`3.875 GiB`, 18 groups) |
| Cold startup (`DROP_HOST_CACHES=1`, `WARMUP=1`) | **113.0 s** (`101 s` ready, **9.5 s** warmup, `0` TileLang JIT, `0` `safe_open` fallbacks) | 119.3 s (`92.9 s` ready, 25.1 s warmup) | ~659 s (`e16-rows`) | ~11 min |
| Full quality & resident soak | **PASS** (NLL `0.143957`, GSM8K `98/100`, think `39/40`, MMLU `211/228`, tools `100%`, needle `9/9`, 4x256K `1.02M`-tok soak PASS) | PASS (NLL `0.143918`, GSM8K `98/100`, MMLU `212/228`, needle `9/9`) | PASS (4x447K soak) | PASS (60-min c=2 soak) |

`tools/measure_lail_prose.py` matches L.A.I.L's streamed prose (512 tokens, temperature 0.2): it is the real-use cell. `bench_decode.py` is streamed greedy with thinking off. Its prose prompt stops naturally at 83 tokens, so the 200-token cell forces `ignore_eos` and runs on past EOS; the structured prompt runs to 200 tokens. Reproduce with `python3 bench_decode.py --runs 9 --concurrency 1`, `python3 bench_decode.py --runs 5 --concurrency 2`, `benches/micro.sh --contexts 512 4096 16384 65536 --runs 2` and `benches/e2e.sh`. The quality gate is `tests/quality_eval.py --full --baseline results/2026-10-18-1017/quality-baseline/full.json` (`tests/correctness.sh --full` is a separate fixed correctness check).

<!-- BEGIN generated measured from recipe.yaml — edit recipe.yaml and run kit/render.py -->
| Phase | Concurrency | Decode tok/s (median per stream) | Aggregate tok/s | TTFT p50 |
|---|---|---:|---:|---:|
| prose | 1 | 50.1 | 50.1 | 0.19 s |
| prose | 2 | 38.5 | 74.6 | 0.21 s |
| structured | 1 | 103.1 | 103.0 | 0.18 s |
| structured | 2 | 91.7 | 183.4 | 0.20 s |
| prose_distinct | 4 | 26.6 | 101.1 | 0.27 s |
| structured_distinct | 4 | 51.7 | 204.9 | 0.36 s |
| lail_prose | 1 | 39.5 | 39.5 | 0.23 s |
<!-- END generated measured -->

## How the pack was made

**Allocation.** A native (unquantized) layer-streaming harness of the official 1017 model (`tools/calib/`) runs in lockstep with the official `model.py` (NLL 0.64707 vs 0.64705). In smooth mode (fp32 activations, frozen routing) it injects noise into one projection group at a time and measures the KL against the native output on a held-out panel of 8 domains (including images, tools, code, math and multilingual). The noise level per K is calibrated to the real per-K output error of real-Hessian encodes (r_eff). An exact dynamic program then picks K per (layer, group) under the 2.70 bpw budget. The choice is an ensemble of 6 sensitivity estimators (regret ≤ 2.6% against each estimator's own optimum; ≤ 4.6% under ±14% r_eff jitter), and two panels agree (Spearman 0.94).

The allocation is `tools/calib/alloc/expert_bits_2.70.json` (K_gu/K_d; layer bpw = (2·K_gu + K_d)/3):

| Layers | K_gu/K_d |
|---|---|
| 0-6 | 2/2 |
| 7-9, 11, 13, 16, 34, 36 | 2/3 |
| 10, 12, 14-15, 17-18, 20-33, 35, 37-39 | 3/3 |
| 19 | 3/4 |

That is 7 layers at 2/2, 8 at 2/3, 24 at 3/3 and 1 at 3/4. The pack's `config.json` carries it as `quantization_config.expert_bits` = `{"<layer>": [K_gu, K_d]}`.

**Joint validation.** With every group perturbed at once (smooth mode, 2 seeds), KL_eq was:

| Allocation | Routed bpw | KL_eq (seed 3 / seed 4: `joint_s3.json` / `joint_s4.json`) |
|---|---|---|
| Chosen | 2.70 | 0.050 / 0.049 |
| Code-optimised | | 0.066 / 0.061 |
| Uniform 3/2 | 2.67 | 0.088 / 0.087 |
| Uniform 2/2 | 2.0 | 0.137 / 0.135 |

The ranking matched the prediction in every domain except tools on one seed. Evidence: `results/2026-10-18-1017/allocation/`.

**Encode.** ExLlamaV3 1.5.1 tail-biting Viterbi plus scale refit, with real activation Hessians in the `dsv41-hessian-v1` format: per expert, the routed-weight-weighted H over that expert's tokens, mixed with an all-token prior for cold experts (the w2 prior comes from 512 random tokens). The Hessians were captured from the native 1017 stream on 410,542 calibration tokens (218 sequences of chat, code, math, tools, multilingual and images, disjoint from the panel). Wall time was 13.9 h and 14.3 h on the two Sparks in parallel.

**Gates.** All 41 per-unit gates passed (40 expert shards plus the lm_head), with no fallback. Mean relative weight error:

| K | GU | D |
|---|---|---|
| 2 | 0.32-0.33 | 0.33-0.34 |
| 3 | 0.160-0.166 | 0.167-0.172 |
| 4 | | 0.087 |

The lm_head MXFP8 relative error is 0.027. Evidence: `results/2026-10-18-1017/encode/`.

**Non-routed tensors.** Dense, attention, shared-expert and indexer weights are the source MXFP8. The lm_head is MXFP8 (source shard 43 converted). Embeddings and vision are the source BF16. The DSpark/MTP drafter experts stay at the source MXFP4 and are never quantized. The Engram tables are the source FP8 on NVMe (shards 47-48).

## Rebuild the pack

You do not need this to serve: the published revision is the serve path. Rebuilding needs the GPUs of both Sparks for about 14 hours and exclusive GPUs. Stop the serve (`./stop.sh`) and any quant container before you start, and before `./run.sh` again.

The capture and encode run inside the quant image `dsv41-quant151` (ExLlamaV3 1.5.1): `docker build -f docker/Dockerfile.quant151 -t dsv41-quant151 docker/`, on both nodes. Never serve from that image. It builds `FROM dsv41-flash-exl3-sm121:canonical-e12`, which this repo does not build: that is the September recipe's `docker/Dockerfile` output at commit `f67434b1fa816cc5bcca876eb51cbef1d89d5f48` (`docker build -f docker/Dockerfile -t dsv41-flash-exl3-sm121:canonical-e12 docker` in that checkout).

The tools default to the author's paths under `/home/sfxnz/projects/data/dsv41-1017`. Pass your own: `--out` (builder state and shards, same path on both nodes), `--work`, `--calib`, `--ssh-dir ~/.ssh`.

1. Download the official snapshot on both nodes.

```bash
python3 tools/download_official.py
```

The commit is `1bae0e1088993b9b82de08f59de5be5a34e42170` (`deepseek-ai/DeepSeek-V4.1-Flash-1017`). The two Engram shards are about 95 GiB each and need `hf_xet`. Do not set `HF_HUB_DISABLE_XET`.

2. Build the calibration set (required: the Hessian capture reads it). `python3 tools/calib/data/build.py --out <data dir>/calib` writes `calib.jsonl` (410,542 tokens) and the disjoint `panel.jsonl`, encoded exactly as the 1017 model sees them (record schema: the `tools/calib/data/load.py` docstring).

   Redoing the allocation is optional. The shipped `tools/calib/alloc/expert_bits_2.70.json` is the allocation above. To redo it: `tools/calib/cli.py` (run through `tools/calib/run_gpu.sh`) is the native harness (`nll`, `panel`, `sens`, `swap`), `tools/calib/sens_sweep.py` plans the sensitivity passes, `tools/calib/r_eff.py` measures r_eff on real-Hessian encodes, and `tools/calib/alloc/alloc.py` with `tools/calib/alloc/ensemble.py` solves the allocation.

3. Check the plan: sizes, per-node disk, per-rank GiB and ETA (host, no torch).

```bash
python3 tools/build_pack_1017.py plan --alloc tools/calib/alloc/expert_bits_2.70.json --hessian-mode real
```

4. Capture Hessians and encode, one driver per node. `tools/phase_c.py` holds the node's GPU lock and loops: it encodes every layer whose Hessians are complete (`build_pack_1017.py run --layers <ready> --hessian-mode real`), deletes those Hessians, then captures the next layers that fit on disk (`tools/calib/capture_h.py`, resuming the native stream from its checkpoint). Hessians are about 48.4 GB per layer, so they are streamed, not kept. The builder state lives on spark1; spark2 points at it with `--state-host spark1`. A crash or reboot resumes at unit granularity.

```bash
python3 tools/phase_c.py split --alloc tools/calib/alloc/expert_bits_2.70.json   # balanced layer sets

# spark1
python3 tools/phase_c.py run --node spark1 --layers <spark1 layers> --lmhead \
  --alloc tools/calib/alloc/expert_bits_2.70.json --gates results/2026-10-18-1017/encode/gates.json \
  --calib <data dir>/calib/calib.jsonl --out <out dir> --work <work dir> --ssh-dir ~/.ssh
# spark2
python3 tools/phase_c.py run --node spark2 --layers <spark2 layers> --state-host spark1 \
  --alloc tools/calib/alloc/expert_bits_2.70.json --gates results/2026-10-18-1017/encode/gates.json \
  --calib <data dir>/calib/calib.jsonl --out <out dir> --work <work dir> --ssh-dir ~/.ssh

python3 tools/phase_c.py status --node spark1 --layers <spark1 layers> \
  --alloc tools/calib/alloc/expert_bits_2.70.json --work <work dir>
python3 tools/build_pack_1017.py status
```

5. Assemble on spark1. `assemble` pulls spark2's shards and refuses any whose size or sha256 differs from its done record, hard-links the source shards that are not re-encoded (vision, embed, DSpark/MTP, Engram), and writes `config.json` with `expert_bits`, the index and the manifest to `snapshots/2.7bpw-mcg-hq` in the Hub cache.

```bash
python3 tools/build_pack_1017.py assemble --node spark1 --out <out dir> \
  --src ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170
```

spark2 needs the same snapshot: copy spark1's built shards to `<out dir>/shards/` on spark2 and run the same `assemble --node spark2 --state-host spark1` there (it hard-links spark2's own source copy), or copy the snapshot directory. Then `./run.sh`. `--hessian-mode identity` is the uncalibrated fallback (H = I, no Hessians needed). The release pack used `real`. Pick K from a measured allocation only (`--alloc`).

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
