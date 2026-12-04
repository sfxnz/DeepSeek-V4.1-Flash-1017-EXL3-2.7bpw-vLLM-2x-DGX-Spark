#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1017 EXL3 (2.70 bpw mixed K) on 2x DGX Spark (GB10) — vLLM TP=2
set -euo pipefail

# BEGIN generated from recipe.yaml — edit recipe.yaml and run kit/render.py
MODEL="${MODEL:-sfxnz/DeepSeek-V4.1-Flash-1017-EXL3}"
SERVED_NAME="${SERVED_NAME:-deepseek-ai/DeepSeek-V4.1-Flash-1017}"
IMAGE="${IMAGE:-dsv41-flash-exl3-sm121:e22-perf7}"
CONTAINER_NAME="${CONTAINER_NAME:-dsv41-flash-exl3}"
PORT="${PORT:-8000}"
API_GATEWAY="${API_GATEWAY:-1}"
VLLM_PORT="${VLLM_PORT:-8001}"
GATEWAY_CONTAINER_NAME="${GATEWAY_CONTAINER_NAME:-dsv41-api-gateway}"
GATEWAY_MEMORY="${GATEWAY_MEMORY:-3g}"
GATEWAY_WHEEL_URL="${GATEWAY_WHEEL_URL:-https://files.pythonhosted.org/packages/13/57/56cbc6d4084460ed5866804c775c9cff7919e2567c71a5e3e0bc8cc2fabd/deepseek_recipe-0.2.0-cp310-abi3-manylinux_2_28_aarch64.whl}"
GATEWAY_WHEEL_SHA256="${GATEWAY_WHEEL_SHA256:-7c31fa6ed6ff8319670fa6efdf682e724f4e78f76218f6d08dfc4c0d6f47a071}"
DSV41_GATEWAY_STRICT="${DSV41_GATEWAY_STRICT:-0}"
DSV41_GATEWAY_BLOCK_PRIVATE_URLS="${DSV41_GATEWAY_BLOCK_PRIVATE_URLS:-0}"
MASTER_PORT="${MASTER_PORT:-29524}"
HEAD_IP="${HEAD_IP:-10.100.8.1}"
WORKER_HOST="${WORKER_HOST:-spark2}"
IFACE="${IFACE:-enp1s0f1np1}"
HCA="${HCA:-rocep1s0f1,roceP2p1s0f1}"
TP="${TP:-2}"
NNODES="${NNODES:-2}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-500000}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
UTIL="${UTIL:-0.75}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
KV_CACHE_MEMORY="${KV_CACHE_MEMORY:-8589934592}"
DSV41_KV_PACKED_GROUPS="${DSV41_KV_PACKED_GROUPS:-1}"
BLOCK_SIZE="${BLOCK_SIZE:-64}"
PREFIX_CACHE_RETENTION_INTERVAL="${PREFIX_CACHE_RETENTION_INTERVAL:-4096}"
NUM_SPECULATIVE_TOKENS="${NUM_SPECULATIVE_TOKENS:-5}"
NUM_SPECULATIVE_TOKENS_PER_BATCH="${NUM_SPECULATIVE_TOKENS_PER_BATCH:-0}"
SPEC="${SPEC:-dspark}"
LOAD_FORMAT="${LOAD_FORMAT:-auto}"
QUANTIZATION="${QUANTIZATION:-exl3}"
DSV41_ENGRAM_DISK="${DSV41_ENGRAM_DISK:-1}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"
MM_ENCODER_TP_MODE="${MM_ENCODER_TP_MODE:-data}"
MM_PROCESSOR_CACHE_GB="${MM_PROCESSOR_CACHE_GB:-0.25}"
DSV41_IMAGE_16BIT_GRAY="${DSV41_IMAGE_16BIT_GRAY:-1}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
FORCE_UNSAFE_CTX="${FORCE_UNSAFE_CTX:-0}"
FORCE_UNSAFE_ENGRAM="${FORCE_UNSAFE_ENGRAM:-0}"
FORCE_UNSAFE_QUANT="${FORCE_UNSAFE_QUANT:-0}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
DSV41_ALLOW_CUDA_GRAPHS="${DSV41_ALLOW_CUDA_GRAPHS:-1}"
VLLM_USE_BREAKABLE_CUDAGRAPH="${VLLM_USE_BREAKABLE_CUDAGRAPH:-1}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
SNAPSHOT_SHA="${SNAPSHOT_SHA:-2.7bpw-mcg-hq}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"
ORCHESTRATE="${ORCHESTRATE:-auto}"
AUDIT="${AUDIT:-warn}"
WARMUP="${WARMUP:-1}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
DSV41_ENGRAM_PREFETCH="${DSV41_ENGRAM_PREFETCH:-1}"
DSV41_ENGRAM_CENSUS="${DSV41_ENGRAM_CENSUS:-1}"
DSV41_ENGRAM_GATHER_V2="${DSV41_ENGRAM_GATHER_V2:-1}"
DSV41_ENGRAM_WILLNEED="${DSV41_ENGRAM_WILLNEED:-1}"
DSV41_ENGRAM_PREFILL_AHEAD="${DSV41_ENGRAM_PREFILL_AHEAD:-1}"
DSV41_ENGRAM_PREFILL_DIRECT="${DSV41_ENGRAM_PREFILL_DIRECT:-1}"
DSV41_LMHEAD_MXFP8="${DSV41_LMHEAD_MXFP8:-1}"
DSV41_STREAM_FEED="${DSV41_STREAM_FEED:-1}"
DSV41_ODIRECT_LOAD="${DSV41_ODIRECT_LOAD:-1}"
DSV41_ODIRECT_COLOAD="${DSV41_ODIRECT_COLOAD:-1}"
DSV41_WOA_PREPACK="${DSV41_WOA_PREPACK:-1}"
DSV41_DSPARK_SPARSE_MARKOV="${DSV41_DSPARK_SPARSE_MARKOV:-1}"
DSV41_DSPARK_SPARSE_MARKOV_TOPK="${DSV41_DSPARK_SPARSE_MARKOV_TOPK:-1024}"
DSV41_DSPARK_ADAPTIVE="${DSV41_DSPARK_ADAPTIVE:-1}"
DSV41_DSPARK_MXFP4_GEMV="${DSV41_DSPARK_MXFP4_GEMV:-1}"
DSV41_DSPARK_PER_BATCH_DRAFT="${DSV41_DSPARK_PER_BATCH_DRAFT:-0}"
DSV41_P2B_COOP="${DSV41_P2B_COOP:-2}"
DSV41_DENSE_GEMV="${DSV41_DENSE_GEMV:-1}"
DSV41_MHC_DET_SPLITS="${DSV41_MHC_DET_SPLITS:-16}"
DSV41_MHC_DET_OVERLAP="${DSV41_MHC_DET_OVERLAP:-1}"
DSV41_ENGRAM_NATIVE_STAGE="${DSV41_ENGRAM_NATIVE_STAGE:-1}"
DSV41_ENGRAM_NATIVE_MAX_TOKENS="${DSV41_ENGRAM_NATIVE_MAX_TOKENS:-32}"
DSV41_ENGRAM_EARLY_HASH="${DSV41_ENGRAM_EARLY_HASH:-1}"
DSV41_ENGRAM_WKV_TP="${DSV41_ENGRAM_WKV_TP:-1}"
DSV41_ATTN_T2R_DEDUP="${DSV41_ATTN_T2R_DEDUP:-1}"
DSV41_SWA_META_FUSED="${DSV41_SWA_META_FUSED:-1}"
DSV41_SWA_META_BATCHED="${DSV41_SWA_META_BATCHED:-1}"
DSV41_MOE_PREP_FUSED="${DSV41_MOE_PREP_FUSED:-1}"
DSV41_CANDIDATE_MASK_BOUNDED="${DSV41_CANDIDATE_MASK_BOUNDED:-1}"
DSV41_INDEXER_WP_GEMV="${DSV41_INDEXER_WP_GEMV:-1}"
DSV41_MOE_PREFILL_TC="${DSV41_MOE_PREFILL_TC:-1}"
DSV41_MOE_PREFILL_BF16_OUT="${DSV41_MOE_PREFILL_BF16_OUT:-1}"
DSV41_MOE_PREFILL_FP8="${DSV41_MOE_PREFILL_FP8:-1}"
DSV41_MHC_PREFILL_FUSED="${DSV41_MHC_PREFILL_FUSED:-1}"
DSV41_SHORT_PROMPT_GRAPH_SIZE="${DSV41_SHORT_PROMPT_GRAPH_SIZE:-0}"
DSV41_DECODER_REPLAY_ROWS="${DSV41_DECODER_REPLAY_ROWS:-2670}"
DSV41_PREFIX_END_FALLBACK="${DSV41_PREFIX_END_FALLBACK:-1}"
DSV41_PREFIX_REPLY_RETAIN="${DSV41_PREFIX_REPLY_RETAIN:-1}"
DSV41_SCHED_PREFILL_CAP="${DSV41_SCHED_PREFILL_CAP:-2048}"
DSV41_SCHED_DECODE_STEPS="${DSV41_SCHED_DECODE_STEPS:-1}"
DSV41_NCCL_EAGER_TWIN="${DSV41_NCCL_EAGER_TWIN:-1}"
DSV41_NCCL_GRAPH_MAX_CTAS="${DSV41_NCCL_GRAPH_MAX_CTAS:-4}"
NCCL_BUFFSIZE="${NCCL_BUFFSIZE:-1048576}"
NCCL_LL128_BUFFSIZE="${NCCL_LL128_BUFFSIZE:-262144}"
NCCL_PROTO="${NCCL_PROTO:-^LL128}"
NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-8}"
DSV41_PM_QOS_US="${DSV41_PM_QOS_US:-20}"
DSV41_DROP_PAGE_CACHE="${DSV41_DROP_PAGE_CACHE:-1}"
DSV41_INDEXER_PREFILL_FACTOR="${DSV41_INDEXER_PREFILL_FACTOR:-1}"
DSV41_INDEXER_EXPANDED_TABLE_LAZY="${DSV41_INDEXER_EXPANDED_TABLE_LAZY:-1}"
DSV41_PREFILL_EMPTY_CACHE_TOKENS="${DSV41_PREFILL_EMPTY_CACHE_TOKENS:-8192}"
DSV41_PREFILL_EMPTY_CACHE_MEMAVAIL_GIB="${DSV41_PREFILL_EMPTY_CACHE_MEMAVAIL_GIB:-4}"
DSV41_PREFILL_EMPTY_CACHE_HOLD="${DSV41_PREFILL_EMPTY_CACHE_HOLD:-1}"
DSV41_PREFILL_EMPTY_CACHE_FLOOR_GIB="${DSV41_PREFILL_EMPTY_CACHE_FLOOR_GIB:-3}"
DSV41_PREFILL_EMPTY_CACHE_GROWTH_MIB="${DSV41_PREFILL_EMPTY_CACHE_GROWTH_MIB:-150}"
DSV41_PREFILL_EMPTY_CACHE_COUNT_PCP="${DSV41_PREFILL_EMPTY_CACHE_COUNT_PCP:-1}"
DSV41_FAT_SCRATCH_SHARED="${DSV41_FAT_SCRATCH_SHARED:-1}"
DSV41_MODEL_LOOP_RELEASE="${DSV41_MODEL_LOOP_RELEASE:-1}"
DSV41_ATTN_OUT_DEFER="${DSV41_ATTN_OUT_DEFER:-1}"
DSV41_ENGRAM_POST_INPLACE="${DSV41_ENGRAM_POST_INPLACE:-1}"
DSV41_ENGRAM_TOKMAP_CACHE="${DSV41_ENGRAM_TOKMAP_CACHE:-1}"
DSV41_APISERVER_PREWARM="${DSV41_APISERVER_PREWARM:-1}"
DSV41_POST_LOAD_TRIM="${DSV41_POST_LOAD_TRIM:-1}"
VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB:-256}"
VLLM_MAX_STOP_STRINGS="${VLLM_MAX_STOP_STRINGS:-16}"
# END generated
SKIP_MM_PROFILING="${SKIP_MM_PROFILING:-1}"
DSV41_FAST_LOAD="${DSV41_FAST_LOAD:-1}"
DSV41_FAST_KV_PLANNER="${DSV41_FAST_KV_PLANNER:-1}"
DSV41_BOOT_SELFTEST_CACHE="${DSV41_BOOT_SELFTEST_CACHE:-1}"
DSV41_HEADLESS_INPROC="${DSV41_HEADLESS_INPROC:-1}"
DSV41_POST_CAPTURE_TRIM="${DSV41_POST_CAPTURE_TRIM:-1}"
DSV41_VISION_RANK0_ONLY="${DSV41_VISION_RANK0_ONLY:-1}"
DSV41_VISION_LAZY_LOAD="${DSV41_VISION_LAZY_LOAD:-1}"
DSV41_STARTUP_ZYGOTE="${DSV41_STARTUP_ZYGOTE:-1}"
DSV41_DIRECT_LOADER="${DSV41_DIRECT_LOADER:-1}"
DSV41_NVME_KV_OFFLOAD="${DSV41_NVME_KV_OFFLOAD:-0}"
DSV41_NVME_KV_DIR="${DSV41_NVME_KV_DIR:-/cache/jit/dsv41-kv-slabs}"
DSV41_NVME_KV_MAX_GB="${DSV41_NVME_KV_MAX_GB:-64}"
DSV41_PREFILL_MXFP8_CUDNN="${DSV41_PREFILL_MXFP8_CUDNN:-1}"
DSV41_PREFILL_WOA_CUDNN="${DSV41_PREFILL_WOA_CUDNN:-1}"
DSV41_PREFILL_MXFP8_CUDNN_MIN_M="${DSV41_PREFILL_MXFP8_CUDNN_MIN_M:-512}"
DSV41_PREFILL_MXFP8_PREWARM="${DSV41_PREFILL_MXFP8_PREWARM:-1}"
DSV41_MLA_PREFILL_FUSED_F8="${DSV41_MLA_PREFILL_FUSED_F8:-1}"
DSV41_MLA_PREFILL_FUSED_F8_MIN_M="${DSV41_MLA_PREFILL_FUSED_F8_MIN_M:-}"
DSV41_ENGRAM_WKV_COLLAPSE="${DSV41_ENGRAM_WKV_COLLAPSE:-1}"
DSV41_PREFILL_DSPARK_SLICE="${DSV41_PREFILL_DSPARK_SLICE:-1}"
DSV41_PREFILL_DSPARK_SLICE_MIN_TOKENS="${DSV41_PREFILL_DSPARK_SLICE_MIN_TOKENS:-256}"
DSV41_MOE_PREFILL_FUSE_SHARED="${DSV41_MOE_PREFILL_FUSE_SHARED:-1}"
DSV41_ENGRAM_NATIVE_SHORT_DIRECT="${DSV41_ENGRAM_NATIVE_SHORT_DIRECT:-1}"
DSV41_TTFT_EARLY_TOKEN0="${DSV41_TTFT_EARLY_TOKEN0:-1}"
DSV41_DSPARK_LOCAL_TOPK="${DSV41_DSPARK_LOCAL_TOPK:-512}"
DSV41_DSPARK_WKV_SLICE="${DSV41_DSPARK_WKV_SLICE:-1}"
DSV41_DSPARK_FUSED_MARKOV="${DSV41_DSPARK_FUSED_MARKOV:-1}"
DSV41_DSPARK_MARKOV_PARTS="${DSV41_DSPARK_MARKOV_PARTS:-16}"
DSV41_DSPARK_BLOCK2="${DSV41_DSPARK_BLOCK2:-1}"
DSV41_DSPARK_BLOCK2_TAU_B1="${DSV41_DSPARK_BLOCK2_TAU_B1:-0.80}"
DSV41_DSPARK_BLOCK2_TAU_B2_TOK="${DSV41_DSPARK_BLOCK2_TAU_B2_TOK:-0.0}"
DSV41_DSPARK_BLOCK2_ENTER_STREAK="${DSV41_DSPARK_BLOCK2_ENTER_STREAK:-2}"
DSV41_DSPARK_BLOCK2_EXIT_MISSES="${DSV41_DSPARK_BLOCK2_EXIT_MISSES:-1}"
DSV41_DSPARK_BLOCK2_ZERO_BACKOFF="${DSV41_DSPARK_BLOCK2_ZERO_BACKOFF:-2}"
DSV41_DSPARK_BLOCK2_COOLDOWN="${DSV41_DSPARK_BLOCK2_COOLDOWN:-4}"
DSV41_DSPARK_BLOCK2_DEPTH_BY_BATCH="${DSV41_DSPARK_BLOCK2_DEPTH_BY_BATCH:-1-2:4}"
DSV41_MOE_PREP_FUSE_REMAP="${DSV41_MOE_PREP_FUSE_REMAP:-1}"
DSV41_MHC_DET_FUSE_POST_LI="${DSV41_MHC_DET_FUSE_POST_LI:-1}"
DSV41_SAM_DRAFT_EXT="${DSV41_SAM_DRAFT_EXT:-0}"
DSV41_SAM_MAX_EXTRA="${DSV41_SAM_MAX_EXTRA:-10}"
DSV41_SAM_MIN_MATCH="${DSV41_SAM_MIN_MATCH:-4}"
DSV41_SAM_SPEC_FACTOR="${DSV41_SAM_SPEC_FACTOR:-1.0}"
DSV41_SAM_PATTERN_WIN="${DSV41_SAM_PATTERN_WIN:-32}"
DSV41_SAM_HYSTERESIS_MISS="${DSV41_SAM_HYSTERESIS_MISS:-3}"
DSV41_SAM_COOLDOWN_STEPS="${DSV41_SAM_COOLDOWN_STEPS:-2}"
WORKER_CPUSET="${WORKER_CPUSET:-}"
HF_HOME_IN_CONTAINER="/cache/huggingface"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PATCH_DIR="${DSV41_PATCH_DIR:-$SCRIPT_DIR/docker/patch}"
RUN_STATE="$SCRIPT_DIR/.run-state"
# Worker copy of PATCH_DIR, relative to the worker's $HOME: per-user, not a shared /tmp name.
WORKER_PATCH_DIR=".cache/dsv41-patch"
# API gateway (API_GATEWAY=1, head only): its source, and where the deepseek-recipe wheel is unpacked.
GATEWAY_DIR="$SCRIPT_DIR/gateway"
GATEWAY_CACHE="$HOME/.cache/dsv41-gateway"
# Persistent per-image JIT cache (both ranks) and pre-boot host page-cache drop toggle (1 = honest cold start).
JIT_CACHE_DIR="${JIT_CACHE_DIR:-$HOME/.cache/dsv41-jit}"
DROP_HOST_CACHES="${DROP_HOST_CACHES:-1}"

# Container env for BOTH ranks: `docker run -e` below and the worker ssh line.
# NAME=default; an empty value is not passed (unset in the container). Names
# with an empty default here take their default from the generated block.
# Every env a docker/patch/*.py file reads must be listed (tests check it).
FORWARD_ENVS=(
  VLLM_EXL3_MOE_KERNEL=native
  DSV41_PATCH_STRICT=1
  DSV41_ENGRAM_DISK=
  LANGUAGE_MODEL_ONLY=
  MM_ENCODER_TP_MODE=
  DSV41_IMAGE_16BIT_GRAY=
  DSV41_DSPARK_MARKOV_SCALE=1
  DSV41_STEP_CENSUS=0
  DSV41_INDEX_TOPK=0
  DSV41_MHC_DECODE_SPLITS=0
  DSV41_MHC_DET_SPLITS=
  DSV41_MHC_DET_OVERLAP=
  DSV41_ENGRAM_CACHE=0
  DSV41_ENGRAM_CACHE_ROWS=
  DSV41_ENGRAM_CENSUS=
  DSV41_ENGRAM_CENSUS_EVERY=
  DSV41_ENGRAM_DISK_CHUNK=
  DSV41_ENGRAM_DISK_THREADS=
  DSV41_ENGRAM_FAST_STAGE=1
  DSV41_ENGRAM_STAGE_THREADS=16
  DSV41_ENGRAM_PREFETCH=
  DSV41_ENGRAM_PF_DUMP=0
  DSV41_ENGRAM_PREFETCH_DEBUG=0
  DSV41_ENGRAM_CPU_HASH=0
  DSV41_ENGRAM_GATHER_V2=
  DSV41_ENGRAM_GATHER_V2_MAX_ROWS=
  DSV41_ENGRAM_WILLNEED=
  DSV41_ENGRAM_WILLNEED_MIN_ROWS=512
  DSV41_ENGRAM_DEFER=0
  DSV41_ENGRAM_NATIVE_STAGE=
  DSV41_ENGRAM_NATIVE_MAX_TOKENS=
  DSV41_ENGRAM_NATIVE_VERIFY=
  DSV41_ENGRAM_NATIVE_POLL=0
  DSV41_ENGRAM_NATIVE_POLL_US=
  DSV41_ENGRAM_EARLY_HASH=
  DSV41_ENGRAM_EARLY_VERIFY=
  DSV41_ENGRAM_PREFILL_AHEAD=
  DSV41_ENGRAM_PREFILL_AHEAD_TOKENS=
  DSV41_ENGRAM_PREFILL_AHEAD_THREADS=
  DSV41_ENGRAM_PREFILL_AHEAD_VERIFY=
  DSV41_ENGRAM_PREFILL_AHEAD_DONTNEED=
  DSV41_ENGRAM_PREFILL_AHEAD_CPUS=
  DSV41_ENGRAM_PREFILL_DIRECT=
  DSV41_ENGRAM_ASYNC_CHUNK0=1
  DSV41_ATTN_T2R_DEDUP=
  DSV41_ATTN_T2R_VERIFY=
  DSV41_MOE_PREP_FUSED=
  DSV41_MOE_PREP_VERIFY=
  DSV41_MOE_PREFILL_TC=
  DSV41_MOE_PREFILL_TC_MIN_ROWS=
  DSV41_MOE_PREFILL_TC_VERIFY=
  DSV41_MOE_PREFILL_BF16_OUT=
  DSV41_MOE_PREFILL_FP8=
  DSV41_MHC_PREFILL_FUSED=
  DSV41_CANDIDATE_MASK_BOUNDED=
  DSV41_CANDIDATE_MASK_VERIFY=
  DSV41_INDEXER_WP_GEMV=
  DSV41_INDEXER_WP_VERIFY=
  DSV41_SWA_META_FUSED=
  DSV41_SWA_META_VERIFY=
  DSV41_SWA_META_BATCHED=
  DSV41_SWA_META_BATCHED_VERIFY=
  DSV41_KV_PACKED_GROUPS=
  DSV41_DECODER_REPLAY_ROWS=
  DSV41_PREFIX_END_FALLBACK=
  DSV41_PREFIX_REPLY_RETAIN=
  DSV41_SCHED_PREFILL_CAP=
  DSV41_SCHED_DECODE_STEPS=
  DSV41_ENGRAM_WKV_TP=
  DSV41_ROUTER_GEMV=0
  DSV41_ROUTER_GEMV_VERIFY=
  DSV41_ROUTER_GEMV_N=
  DSV41_MAIN_PROJ_OVERLAP=0
  DSV41_MAIN_PROJ_OVERLAP_VERIFY=
  DSV41_LOAD_PF_G8=0
  DSV41_STREAM_FEED=
  DSV41_MHC_NO_DEEPGEMM=0
  DSV41_DSPARK_DRAFT_TOPK=0
  DSV41_DSPARK_SPARSE_MARKOV=
  DSV41_DSPARK_SPARSE_MARKOV_TOPK=
  DSV41_WOA_PREPACK=
  DSV41_DSPARK_TAIL_NGRAM=0
  DSV41_DSPARK_TAIL_NGRAM_POS=3
  DSV41_DSPARK_SOFTMAX_VERIFY=0
  DSV41_DSPARK_REFINE_PASS=0
  DSV41_DSPARK_CONF_GATE=0
  DSV41_DSPARK_ADAPTIVE=
  DSV41_DSPARK_TAU=
  DSV41_DSPARK_TAU_MATRIX=
  DSV41_DSPARK_VERIFY_MAX=
  DSV41_DSPARK_MXFP4_GEMV=
  DSV41_DSPARK_MXFP4_GEMV_VERIFY=1
  DSV41_DSPARK_PER_BATCH_DRAFT=
  DSV41_MLA_IO_WARPS=0
  DSV41_MLA_CHUNKS_PER_BLOCK=0
  DSV41_DENSE_DG_SMALLM=0
  DSV41_DENSE_DG_SHAPES=
  DSV41_DENSE_GEMV=
  DSV41_DENSE_GEMV_SHAPES=
  DSV41_PROBE_WO_A_EVERY=
  DSV41_LMHEAD_MXFP8=
  DSV41_DROP_PAGE_CACHE=
  DSV41_INDEXER_PREFILL_FACTOR=
  DSV41_INDEXER_EXPANDED_TABLE_LAZY=
  DSV41_PREFILL_EMPTY_CACHE_TOKENS=
  DSV41_PREFILL_EMPTY_CACHE_MEMAVAIL_GIB=
  DSV41_PREFILL_EMPTY_CACHE_HOLD=
  DSV41_PREFILL_EMPTY_CACHE_FLOOR_GIB=
  DSV41_PREFILL_EMPTY_CACHE_GROWTH_MIB=
  DSV41_PREFILL_EMPTY_CACHE_COUNT_PCP=
  DSV41_PREFILL_MEM_LOG=0
  DSV41_PREFILL_MEM_PROBE=0
  DSV41_FAT_SCRATCH_SHARED=
  DSV41_MODEL_LOOP_RELEASE=
  DSV41_ATTN_OUT_DEFER=
  DSV41_ENGRAM_POST_INPLACE=
  DSV41_ENGRAM_WKV_ROWS=0
  VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=
  VLLM_MAX_STOP_STRINGS=
  VLLM_EXL3_FAT_THRESHOLD=
  DSV41_P2B_SRC_SORT=
  DSV41_P2B_COOP=
  DSV41_P2B_WIDE=
  DSV41_ALLOW_CUDA_GRAPHS=
  VLLM_USE_BREAKABLE_CUDAGRAPH=
  VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN=256
  DSV41_NCCL_EAGER_TWIN=
  DSV41_NCCL_GRAPH_MAX_CTAS=
  DSV41_PM_QOS_US=
  DSV41_AR_L2_PREFETCH=0
  DSV41_AR_L2_PREFETCH_MIB=
  NCCL_MIN_NCHANNELS=
  NCCL_MAX_NCHANNELS=
  NCCL_NTHREADS=
  NCCL_BUFFSIZE=
  NCCL_LL128_BUFFSIZE=
  NCCL_PROTO=
  NCCL_LAUNCH_CACHE=
  NCCL_CROSS_NIC=0
  NCCL_IB_MERGE_NICS=
  DSV41_JIT_CACHE_DIR=/cache/jit/dsv41
  DSV41_ODIRECT_LOAD=1
  DSV41_ODIRECT_COLOAD=
  DSV41_ENGRAM_TOKMAP_CACHE=
  DSV41_APISERVER_PREWARM=
  DSV41_POST_LOAD_TRIM=
  DSV41_FAST_LOAD=
  DSV41_FAST_KV_PLANNER=
  DSV41_BOOT_SELFTEST_CACHE=
  DSV41_IMAGE_ID=
  DSV41_SERVE_MODEL=
  DSV41_HEADLESS_INPROC=
  DSV41_POST_CAPTURE_TRIM=
  DSV41_VISION_RANK0_ONLY=
  DSV41_VISION_LAZY_LOAD=
  DSV41_STARTUP_ZYGOTE=
  DSV41_DIRECT_LOADER=
  DSV41_NVME_KV_OFFLOAD=
  DSV41_NVME_KV_DIR=
  DSV41_NVME_KV_MAX_GB=
  DSV41_PREFILL_MXFP8_CUDNN=
  DSV41_PREFILL_WOA_CUDNN=
  DSV41_PREFILL_MXFP8_CUDNN_MIN_M=
  DSV41_PREFILL_MXFP8_PREWARM=
  DSV41_MLA_PREFILL_FUSED_F8=
  DSV41_MLA_PREFILL_FUSED_F8_MIN_M=
  DSV41_ENGRAM_WKV_COLLAPSE=
  DSV41_PREFILL_DSPARK_SLICE=
  DSV41_PREFILL_DSPARK_SLICE_MIN_TOKENS=
  DSV41_MOE_PREFILL_FUSE_SHARED=
  DSV41_ENGRAM_NATIVE_SHORT_DIRECT=
  DSV41_TTFT_EARLY_TOKEN0=
  DSV41_DSPARK_LOCAL_TOPK=
  DSV41_DSPARK_WKV_SLICE=
  DSV41_DSPARK_FUSED_MARKOV=
  DSV41_DSPARK_MARKOV_PARTS=
  DSV41_DSPARK_BLOCK2=
  DSV41_DSPARK_BLOCK2_TAU_B1=
  DSV41_DSPARK_BLOCK2_TAU_B2_TOK=
  DSV41_DSPARK_BLOCK2_ENTER_STREAK=
  DSV41_DSPARK_BLOCK2_EXIT_MISSES=
  DSV41_DSPARK_BLOCK2_ZERO_BACKOFF=
  DSV41_DSPARK_BLOCK2_COOLDOWN=
  DSV41_DSPARK_BLOCK2_DEPTH_BY_BATCH=
  DSV41_MOE_PREP_FUSE_REMAP=
  DSV41_MHC_DET_FUSE_POST_LI=
  DSV41_SAM_DRAFT_EXT=
  DSV41_SAM_MAX_EXTRA=
  DSV41_SAM_MIN_MATCH=
  DSV41_SAM_SPEC_FACTOR=
  DSV41_SAM_PATTERN_WIN=
  DSV41_SAM_HYSTERESIS_MISS=
  DSV41_SAM_COOLDOWN_STEPS=
)
for fwd in "${FORWARD_ENVS[@]}"; do
  fwd_name="${fwd%%=*}"
  if [[ -z "${!fwd_name:-}" ]]; then
    printf -v "$fwd_name" '%s' "${fwd#*=}"
  fi
done

# Gateway container env (API_GATEWAY=1, head only), never the vLLM ranks'. Every env a gateway/*.py file
# reads must be listed (tests check it). The upstream and the window follow VLLM_PORT and MAX_MODEL_LEN;
# the other two take their defaults from the generated block.
GATEWAY_ENVS=(
  DSV41_GATEWAY_UPSTREAM
  DSV41_GATEWAY_MAX_MODEL_LEN
  DSV41_GATEWAY_STRICT
  DSV41_GATEWAY_BLOCK_PRIVATE_URLS
)
DSV41_GATEWAY_UPSTREAM="http://127.0.0.1:$VLLM_PORT"
DSV41_GATEWAY_MAX_MODEL_LEN="$MAX_MODEL_LEN"

# Hub download writes a commit hash in refs/<rev>. Files live in snapshots/<commit>/.
# Assembled packs live at snapshots/<rev>/ with no refs file. Prefer refs when both exist.
resolve_snapshot() {
  local hub refs commit named
  hub="${HF_CACHE}/hub/models--${MODEL//\//--}"
  refs="${hub}/refs/${SNAPSHOT_SHA}"
  named="${hub}/snapshots/${SNAPSHOT_SHA}"
  if [[ -f "$refs" ]]; then
    commit="$(tr -d '[:space:]' <"$refs")"
    if [[ -n "$commit" && -d "${hub}/snapshots/${commit}" ]]; then
      printf '%s\n' "${hub}/snapshots/${commit}"
      return 0
    fi
  fi
  if [[ -d "$named" ]]; then
    printf '%s\n' "$named"
    return 0
  fi
  return 1
}

snapshot_in_container() {
  local host="$1"
  if [[ "$host" != "$HF_CACHE"/* ]]; then
    echo "snapshot $host is not under HF_CACHE=$HF_CACHE" >&2
    return 1
  fi
  printf '%s%s\n' "$HF_HOME_IN_CONTAINER" "${host#"$HF_CACHE"}"
}

if [[ "${RESOLVE_SNAPSHOT_ONLY:-0}" == "1" ]]; then
  if host="$(resolve_snapshot)"; then
    printf '%s\n' "$host"
    exit 0
  fi
  echo "snapshot missing for $MODEL revision $SNAPSHOT_SHA under $HF_CACHE" >&2
  exit 1
fi

# DSpark depth per batch size: "lo-hi:k" (or "n:k") tiers joined by commas, e.g. 1-2:5,3-4:3,
# from batch size 1 to MAX_NUM_SEQS. vLLM's num_speculative_tokens_per_batch_size picks the verify
# width from the running batch size; DSpark still drafts its full block, so NUM_SPECULATIVE_TOKENS
# becomes the largest k. The head turns this into SPEC_CONFIG and COMPILATION_CONFIG for both ranks.
# 0 = one k (NUM_SPECULATIVE_TOKENS): for SPEC=none, a SPEC_CONFIG of your own, or a MAX_NUM_SEQS the tiers do not end at.
if [[ "$NUM_SPECULATIVE_TOKENS_PER_BATCH" == 0 ]]; then NUM_SPECULATIVE_TOKENS_PER_BATCH=""; fi
spec_tier_k=()
if [[ -n "$NUM_SPECULATIVE_TOKENS_PER_BATCH" ]]; then
  tiers_refuse() {
    echo "NUM_SPECULATIVE_TOKENS_PER_BATCH=$NUM_SPECULATIVE_TOKENS_PER_BATCH: $1. Want lo-hi:k (or n:k) tiers joined by commas, from batch size 1 to MAX_NUM_SEQS=$MAX_NUM_SEQS with no gap or overlap, each k a positive integer, e.g. 1-2:5,3-4:3; 0 = one k (NUM_SPECULATIVE_TOKENS)." >&2
    exit 1
  }
  [[ "$SPEC" == dspark ]] || tiers_refuse "needs SPEC=dspark"
  [[ -z "${SPEC_CONFIG:-}" ]] || tiers_refuse "SPEC_CONFIG is set as well; set only one of them"
  spec_tiers_json=""
  spec_next=1
  spec_kmax=0
  IFS=',' read -r -a spec_tiers <<<"${NUM_SPECULATIVE_TOKENS_PER_BATCH// /}"
  for tier in "${spec_tiers[@]}"; do
    [[ "$tier" =~ ^([1-9][0-9]*)(-([1-9][0-9]*))?:([1-9][0-9]*)$ ]] || tiers_refuse "malformed tier '$tier'"
    lo="${BASH_REMATCH[1]}" hi="${BASH_REMATCH[3]:-${BASH_REMATCH[1]}}" k="${BASH_REMATCH[4]}"
    ((lo == spec_next && hi >= lo)) || tiers_refuse "tier '$tier' should start at batch size $spec_next"
    ((hi <= MAX_NUM_SEQS)) || tiers_refuse "tier '$tier' runs past MAX_NUM_SEQS=$MAX_NUM_SEQS"
    for ((s = lo; s <= hi; s++)); do spec_tier_k[s]="$k"; done
    if ((k > spec_kmax)); then spec_kmax="$k"; fi
    spec_tiers_json+="${spec_tiers_json:+,}[$lo,$hi,$k]"
    spec_next=$((hi + 1))
  done
  ((spec_next == MAX_NUM_SEQS + 1)) || tiers_refuse "the tiers stop at batch size $((spec_next - 1))"
  NUM_SPECULATIVE_TOKENS="$spec_kmax"
  SPEC_CONFIG='{"method":"dspark","num_speculative_tokens":'"$spec_kmax"',"draft_sample_method":"greedy","num_speculative_tokens_per_batch_size":['"$spec_tiers_json"']}'
fi

if [[ -z "${SPEC_CONFIG:-}" ]]; then
  case "$SPEC" in
    dspark)
      SPEC_CONFIG='{"method":"dspark","num_speculative_tokens":'"$NUM_SPECULATIVE_TOKENS"',"draft_sample_method":"greedy"}'
      ;;
    none)
      SPEC_CONFIG=""
      ;;
    *)
      echo "Unknown SPEC=$SPEC (want dspark or none)" >&2
      exit 1
      ;;
  esac
fi

if [[ "$QUANTIZATION" != exl3 && "$FORCE_UNSAFE_QUANT" != 1 ]]; then
  echo "QUANTIZATION=$QUANTIZATION. Native MXFP4 experts plus Engram do not fit 2x Spark UMA. This recipe serves an EXL3 pack. FORCE_UNSAFE_QUANT=1 overrides." >&2
  exit 1
fi
if [[ "$DSV41_ENGRAM_DISK" != 1 && "$FORCE_UNSAFE_ENGRAM" != 1 ]]; then
  echo "DSV41_ENGRAM_DISK=$DSV41_ENGRAM_DISK. Pinning Engram (~189 GiB) in UMA OOMs a Spark. FORCE_UNSAFE_ENGRAM=1 overrides." >&2
  exit 1
fi
if [[ "$MAX_MODEL_LEN" -gt 1048576 && "$FORCE_UNSAFE_CTX" != 1 ]]; then
  echo "fp8 KV pin cannot hold --max-model-len $MAX_MODEL_LEN. Native window is 1048576. FORCE_UNSAFE_CTX=1 overrides." >&2
  exit 1
fi
if [[ ! "$MAX_NUM_SEQS" =~ ^[1-9][0-9]*$ ]]; then
  echo "MAX_NUM_SEQS=$MAX_NUM_SEQS must be a positive integer." >&2
  exit 1
fi
# Physical UMA KV guard: total usable RAM minus ~100 GiB (97.7 GiB weights + OS/runtime floor).
# Avoids arbitrary low caps while rejecting configurations that physically cannot fit in UMA.
mem_total_kb="$(awk '/^MemTotal:/ {print $2; exit}' /proc/meminfo 2>/dev/null || echo 134217728)"
max_phys_kv_bytes=$(( mem_total_kb * 1024 - 107374182400 ))
if (( max_phys_kv_bytes < 8589934592 )); then max_phys_kv_bytes=8589934592; fi
if [[ "$KV_CACHE_MEMORY" -gt "$max_phys_kv_bytes" && "$FORCE_UNSAFE_CTX" != 1 ]]; then
  echo "KV_CACHE_MEMORY=$KV_CACHE_MEMORY exceeds physical UMA headroom (${max_phys_kv_bytes} B after ~100 GiB weights and OS floor). FORCE_UNSAFE_CTX=1 overrides." >&2
  exit 1
fi
if [[ "$SPEC" == dspark && ! "$NUM_SPECULATIVE_TOKENS" =~ ^[1-9][0-9]*$ && "$FORCE_UNSAFE_CTX" != 1 ]]; then
  echo "NUM_SPECULATIVE_TOKENS=$NUM_SPECULATIVE_TOKENS must be a positive integer. FORCE_UNSAFE_CTX=1 overrides." >&2
  exit 1
fi
case "$AUDIT" in
  warn | strict | off) ;;
  *)
    echo "AUDIT=$AUDIT (want warn, strict or off)" >&2
    exit 1
    ;;
esac
case "$API_GATEWAY" in
  0 | 1) ;;
  *)
    echo "API_GATEWAY=$API_GATEWAY (want 1, the DeepSeek API gateway on PORT in front of vLLM on 127.0.0.1:VLLM_PORT, or 0, vLLM on PORT)" >&2
    exit 1
    ;;
esac
# vLLM's API server: 0.0.0.0:PORT, or 127.0.0.1:VLLM_PORT behind the gateway.
VLLM_API_HOST=0.0.0.0
VLLM_API_PORT="$PORT"
if [[ "$API_GATEWAY" == 1 ]]; then
  if [[ "$VLLM_PORT" == "$PORT" ]]; then
    echo "VLLM_PORT=$VLLM_PORT is PORT. With API_GATEWAY=1 the gateway listens on PORT and vLLM on 127.0.0.1:VLLM_PORT." >&2
    exit 1
  fi
  VLLM_API_HOST=127.0.0.1
  VLLM_API_PORT="$VLLM_PORT"
fi

# Cudagraph capture sizes match the verify batch: {1} + {s*k, s*(k+1)} for s in 1..MAX_NUM_SEQS.
# k=3, 4 seqs gives [1,3,4,6,8,9,12,16]; 2 seqs gave [1,3,4,6,8] (R16: +5.5% vs padded k5-era sizes).
# Per-batch k: s*k for the drafter's full block, and s*(k_c+1) for every c >= s, because the
# scheduler picks the next step's width from this step's batch size c and the decode batch can
# only shrink in between (1-2:5,3-4:3 at 4 seqs gives [1,4,5,6,8,10,12,15,16,20]).
if [[ -z "${COMPILATION_CONFIG:-}" ]]; then
  spec_k=0
  if [[ "$SPEC" == dspark ]]; then
    spec_k="$NUM_SPECULATIVE_TOKENS"
  fi
  capture_sizes=(1)
  for ((s = 1; s <= MAX_NUM_SEQS; s++)); do
    if [[ -n "$NUM_SPECULATIVE_TOKENS_PER_BATCH" ]]; then
      if [[ "${DSV41_DSPARK_PER_BATCH_DRAFT:-0}" == "1" ]]; then
        capture_sizes+=($((s * spec_tier_k[s])))
      else
        capture_sizes+=($((s * spec_k)))
      fi
      for ((c = s; c <= MAX_NUM_SEQS; c++)); do
        capture_sizes+=($((s * (spec_tier_k[c] + 1))))
      done
    else
      capture_sizes+=($((s * spec_k)) $((s * (spec_k + 1))))
    fi
  done
  if [[ "${DSV41_SHORT_PROMPT_GRAPH_SIZE:-0}" -gt 0 ]]; then
    capture_sizes+=("$DSV41_SHORT_PROMPT_GRAPH_SIZE")
  fi
  capture_list="$(printf '%s\n' "${capture_sizes[@]}" | awk '$1 > 0' | sort -nu | paste -sd, -)"
  COMPILATION_CONFIG='{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":['"$capture_list"'],"custom_ops":["all"]}'
fi

if [[ "${VALIDATE_ONLY:-0}" == "1" ]]; then
  printf '==> validate-only spec=%s seqs=%s spec_tokens=%s quant=%s engram_disk=%s eager=%s lm_only=%s image=%s compilation_config=%s spec_config=%s\n' \
    "$SPEC" "$MAX_NUM_SEQS" "$NUM_SPECULATIVE_TOKENS" "$QUANTIZATION" "$DSV41_ENGRAM_DISK" "$ENFORCE_EAGER" "$LANGUAGE_MODEL_ONLY" "$IMAGE" "$COMPILATION_CONFIG" "$SPEC_CONFIG"
  exit 0
fi

log() { printf '==> %s\n' "$*"; }

host_short() { hostname -s | tr '[:upper:]' '[:lower:]'; }

detect_role() {
  if [[ -n "${ROLE:-}" ]]; then
    printf '%s\n' "$ROLE"
    return
  fi
  case "$(host_short)" in
    spark2*) printf 'worker\n' ;;
    *) printf 'head\n' ;;
  esac
}

hf_bin() {
  if command -v hf >/dev/null 2>&1; then
    echo hf
  elif command -v huggingface-cli >/dev/null 2>&1; then
    echo huggingface-cli
  else
    return 1
  fi
}

resolve_model() {
  printf '%s\n' "$SNAPSHOT_IN_CONTAINER"
}

maybe_drop_caches() {
  [[ "${DROP_HOST_CACHES:-1}" == "1" ]] || return 0
  if sudo -n true >/dev/null 2>&1; then
    sync
    echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null
  fi
}

ensure_image() {
  log "Ensuring image $IMAGE"
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    if [[ "${AUTO_BUILD_IMAGE:-1}" == "1" && "${ROLE:-}" != "worker" && -f "$SCRIPT_DIR/docker/Dockerfile" ]]; then
      if [[ "$IMAGE" == "dsv41-flash-exl3-sm121:e22-perf7" && -f "$SCRIPT_DIR/docker/Dockerfile.e22" ]] \
        && docker image inspect "dsv41-flash-exl3-sm121:e21-perf6" >/dev/null 2>&1; then
        log "Building $IMAGE (layered on e21-perf6 via docker/Dockerfile.e22)"
        docker build --memory 24g --memory-swap 24g -f "$SCRIPT_DIR/docker/Dockerfile.e22" -t "$IMAGE" "$SCRIPT_DIR/docker"
      elif [[ "$IMAGE" == "dsv41-flash-exl3-sm121:e21-perf6" && -f "$SCRIPT_DIR/docker/Dockerfile.e21" ]] \
        && docker image inspect "dsv41-flash-exl3-sm121:e20-perf5" >/dev/null 2>&1; then
        log "Building $IMAGE (layered on e20-perf5 via docker/Dockerfile.e21)"
        docker build --memory 24g --memory-swap 24g -f "$SCRIPT_DIR/docker/Dockerfile.e21" -t "$IMAGE" "$SCRIPT_DIR/docker"
      elif [[ "$IMAGE" == "dsv41-flash-exl3-sm121:e20-perf5" && -f "$SCRIPT_DIR/docker/Dockerfile.e20" ]] \
        && docker image inspect "dsv41-flash-exl3-sm121:e19-perf4" >/dev/null 2>&1; then
        log "Building $IMAGE (layered on e19-perf4 via docker/Dockerfile.e20)"
        docker build --memory 24g --memory-swap 24g -f "$SCRIPT_DIR/docker/Dockerfile.e20" -t "$IMAGE" "$SCRIPT_DIR/docker"
      elif [[ "$IMAGE" == "dsv41-flash-exl3-sm121:e19-perf4" && -f "$SCRIPT_DIR/docker/Dockerfile.e19" ]] \
        && docker image inspect "dsv41-flash-exl3-sm121:e18-perf3" >/dev/null 2>&1; then
        log "Building $IMAGE (layered on e18-perf3 via docker/Dockerfile.e19)"
        docker build --memory 24g --memory-swap 24g -f "$SCRIPT_DIR/docker/Dockerfile.e19" -t "$IMAGE" "$SCRIPT_DIR/docker"
      else
        log "Building $IMAGE from docker/Dockerfile (first run only)"
        docker build --memory 24g --memory-swap 24g -f "$SCRIPT_DIR/docker/Dockerfile" -t "$IMAGE" "$SCRIPT_DIR/docker"
      fi
    else
      echo "Image $IMAGE not found. Build docker/Dockerfile from this repo first:" >&2
      echo "  docker build -f docker/Dockerfile -t $IMAGE docker" >&2
      exit 1
    fi
  fi
  if ! docker image inspect -f '{{json .Config.Labels}}' "$IMAGE" 2>/dev/null | grep -q '"dsv41.recipe.patches"'; then
    echo "WARNING: $IMAGE has no dsv41.recipe.patches label: not built from this repo's docker/Dockerfile, or built before the label existed. Rebuild: docker build -f docker/Dockerfile -t $IMAGE docker" >&2
  fi
}

ensure_weights() {
  local snap HF=""
  snap="$(resolve_snapshot || true)"
  if [[ -z "$snap" && "$SKIP_DOWNLOAD" != "1" ]]; then
    HF="$(hf_bin || true)"
    if [[ -n "$HF" ]]; then
      # Engram shards are ~95 GiB. xet must stay on.
      unset HF_HUB_DISABLE_XET
      export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
      export HF_HOME="$HF_CACHE"
      export HF_HUB_CACHE="${HF_CACHE}/hub"
      log "Downloading $MODEL revision $SNAPSHOT_SHA (resumes under $HF_CACHE)"
      "$HF" download "$MODEL" --revision "$SNAPSHOT_SHA"
      snap="$(resolve_snapshot || true)"
    else
      echo "No hf CLI on PATH and snapshot missing for $MODEL revision $SNAPSHOT_SHA under $HF_CACHE" >&2
      exit 1
    fi
  fi
  if [[ -z "$snap" ]]; then
    echo "Pinned snapshot missing for $MODEL revision $SNAPSHOT_SHA under $HF_CACHE" >&2
    exit 1
  fi
  SNAPSHOT="$snap"
  SNAPSHOT_IN_CONTAINER="$(snapshot_in_container "$snap")"
  log "Using pinned snapshot $SNAPSHOT"
  if [[ "$QUANTIZATION" == exl3 && "$FORCE_UNSAFE_QUANT" != 1 ]]; then
    if ! python3 -c 'import json,sys; p=sys.argv[1]; c=json.load(open(p)); q=c.get("quantization_config") or {}; sys.exit(0 if q.get("quant_method")=="exl3" else 1)' \
      "$SNAPSHOT/config.json"; then
      echo "Snapshot $SNAPSHOT is not an EXL3 pack (quant_method!=exl3)." >&2
      exit 1
    fi
  fi
}

# deepseek-recipe for the gateway (API_GATEWAY=1, head only): the pinned wheel, sha256-checked before it is
# unpacked into a versioned dir that the gateway mounts read-only. A wheel already in GATEWAY_CACHE is
# checked, not fetched; SKIP_DOWNLOAD=1 never fetches. .sha256 in the dir records the wheel it came from.
ensure_gateway() {
  [[ "$API_GATEWAY" == 1 ]] || return 0
  local whl="${GATEWAY_WHEEL_URL##*/}" got
  GATEWAY_SITE="$GATEWAY_CACHE/$(cut -d- -f1-2 <<<"$whl")"
  if [[ ! -f "$GATEWAY_DIR/dsv41_gateway.py" ]]; then
    echo "API_GATEWAY=1 needs $GATEWAY_DIR/dsv41_gateway.py. API_GATEWAY=0 serves vLLM on port $PORT without it." >&2
    exit 1
  fi
  if [[ -d "$GATEWAY_SITE" ]]; then
    got="$(cat "$GATEWAY_SITE/.sha256" 2>/dev/null || true)"
    [[ "$got" == "$GATEWAY_WHEEL_SHA256" ]] && return 0
    echo "$GATEWAY_SITE was unpacked from a wheel with sha256 ${got:-unknown}, not the pinned $GATEWAY_WHEEL_SHA256. Remove it and run again." >&2
    exit 1
  fi
  mkdir -p "$GATEWAY_CACHE"
  if [[ ! -f "$GATEWAY_CACHE/$whl" ]]; then
    if [[ "$SKIP_DOWNLOAD" == 1 ]]; then
      echo "SKIP_DOWNLOAD=1 and the gateway wheel $GATEWAY_CACHE/$whl is missing. Put it there ($GATEWAY_WHEEL_URL, sha256 $GATEWAY_WHEEL_SHA256), run once without SKIP_DOWNLOAD, or set API_GATEWAY=0." >&2
      exit 1
    fi
    log "Downloading $GATEWAY_WHEEL_URL"
    curl -fsSL --retry 3 -o "$GATEWAY_CACHE/$whl.part" "$GATEWAY_WHEEL_URL"
    mv "$GATEWAY_CACHE/$whl.part" "$GATEWAY_CACHE/$whl"
  fi
  got="$(sha256sum "$GATEWAY_CACHE/$whl" | cut -d' ' -f1)"
  if [[ "$got" != "$GATEWAY_WHEEL_SHA256" ]]; then
    echo "$GATEWAY_CACHE/$whl has sha256 $got, not the pinned $GATEWAY_WHEEL_SHA256. Not unpacking it; delete it to download again." >&2
    exit 1
  fi
  rm -rf "$GATEWAY_SITE.tmp"
  python3 -m zipfile -e "$GATEWAY_CACHE/$whl" "$GATEWAY_SITE.tmp"
  printf '%s\n' "$got" >"$GATEWAY_SITE.tmp/.sha256"
  mv -T "$GATEWAY_SITE.tmp" "$GATEWAY_SITE"
  log "Unpacked $whl into $GATEWAY_SITE"
}

refuse_foreign_serve() {
  local name devices
  while IFS= read -r name; do
    # The gateway runs from the serve image, whose env names NVIDIA: skip it like the head container.
    [[ -z "$name" || "$name" == "$CONTAINER_NAME" || "$name" == "$GATEWAY_CONTAINER_NAME" ]] && continue
    devices="$(docker inspect -f '{{json .HostConfig.DeviceRequests}} {{json .HostConfig.Devices}} {{json .Config.Env}}' "$name" 2>/dev/null || true)"
    if printf '%s' "$devices" | grep -Eqi 'gpu|nvidia|infiniband'; then
      echo "$name is using GPUs or InfiniBand. This recipe needs exclusive GPUs on both Sparks. Do not start. Do not docker rm that container from this script." >&2
      exit 1
    fi
  done < <(docker ps --format '{{.Names}}')
}

refuse_busy_port() {
  local port
  for port in "$PORT" "$VLLM_API_PORT"; do
    if (echo >/dev/tcp/127.0.0.1/"$port") >/dev/null 2>&1; then
      echo "Port $port is already in use. If it is this recipe's serve, stop it first: ./stop.sh" >&2
      exit 1
    fi
  done
}

# A gateway left from an earlier boot serves nothing once that boot's head container is gone, yet it
# holds PORT (Docker restarts it after a crash or an OOM kill): remove it before the port check. With the
# head running the serve is up, and refuse_busy_port refuses as before.
remove_orphan_gateway() {
  docker ps -a --format '{{.Names}}' | grep -qx -- "$GATEWAY_CONTAINER_NAME" || return 0
  if docker ps --format '{{.Names}}' | grep -qx -- "$CONTAINER_NAME"; then
    return 0
  fi
  log "Removing $GATEWAY_CONTAINER_NAME left from an earlier boot ($CONTAINER_NAME is not running)"
  docker rm -f "$GATEWAY_CONTAINER_NAME" >/dev/null
}

stop_local() {
  if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    log "Removing existing container $CONTAINER_NAME"
    docker rm -f "$CONTAINER_NAME" >/dev/null
  fi
}

start_local() {
  local rank="$1"
  mkdir -p "$HF_CACHE"
  if ! command -v docker >/dev/null 2>&1; then
    echo "docker not found" >&2
    exit 1
  fi
  refuse_foreign_serve
  maybe_drop_caches
  stop_local
  if [[ "${SKIP_LOCAL_PREFLIGHT:-0}" != "1" ]]; then
    ensure_image
    ensure_weights
  elif [[ -z "${SNAPSHOT_IN_CONTAINER:-}" ]]; then
    SNAPSHOT="$(resolve_snapshot)"
    SNAPSHOT_IN_CONTAINER="$(snapshot_in_container "$SNAPSHOT")"
  fi

  local serve_model
  serve_model="$(resolve_model)"

  local img_id jit_host
  img_id="$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null | sed 's/^sha256://' | cut -c1-12 || true)"
  img_id="${img_id:-default}"
  jit_host="${JIT_CACHE_DIR}/${img_id}"
  mkdir -p "$jit_host"/{triton,vllm,flashinfer,inductor,nv,tilelang,deepgemm,cutedsl,dsv41}

  # The model is always a local snapshot path (resolve_model), so the
  # container gets no Hub token and no Hub access.
  local env_args=(
    -e "HF_HOME=$HF_HOME_IN_CONTAINER"
    -e "HF_HUB_OFFLINE=1"
    -e "DSV41_IMAGE_ID=$img_id"
    -e "DSV41_SERVE_MODEL=$serve_model"
    -e "TRITON_CACHE_DIR=/cache/jit/triton"
    -e "VLLM_CACHE_ROOT=/cache/jit/vllm"
    -e "FLASHINFER_WORKSPACE_BASE=/cache/jit/flashinfer"
    -e "TORCHINDUCTOR_CACHE_DIR=/cache/jit/inductor"
    -e "CUDA_CACHE_PATH=/cache/jit/nv"
    -e "TILELANG_CACHE_DIR=/cache/jit/tilelang"
    -e "DG_JIT_CACHE_DIR=/cache/jit/deepgemm"
    -e "CUTE_DSL_CACHE_DIR=/cache/jit/cutedsl"
    -e "MALLOC_MMAP_THRESHOLD_=131072"
    -e "TORCH_CUDA_ARCH_LIST=12.1a"
    -e "FLASHINFER_CUDA_ARCH_LIST=12.1a"
    -e "FLASHINFER_DISABLE_VERSION_CHECK=1"
    -e "VLLM_ENGINE_READY_TIMEOUT_S=3600"
    -e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
    -e "VLLM_PLUGINS=vllm_exl3"
    -e "NCCL_SOCKET_IFNAME=$IFACE"
    -e "GLOO_SOCKET_IFNAME=$IFACE"
    -e "TP_SOCKET_IFNAME=$IFACE"
    -e "NCCL_IB_HCA=$HCA"
    -e "NCCL_NET=IB"
    -e "NCCL_IB_DISABLE=0"
    -e "NCCL_NVLS_ENABLE=0"
    -e "NCCL_CUMEM_ENABLE=0"
    -e "NCCL_DEBUG=WARN"
  )
  local fwd_name
  for fwd_name in "${FORWARD_ENVS[@]%%=*}"; do
    if [[ -n "${!fwd_name:-}" ]]; then
      env_args+=(-e "$fwd_name=${!fwd_name}")
    fi
  done
  # API gateway: vLLM's token-in/token-out route (/inference/v1/generate). Both ranks, so their env stays
  # identical: the headless worker builds no API server, and vLLM leaves this env out of its compile hash.
  local gateway_args=()
  if [[ "$API_GATEWAY" == 1 ]]; then
    env_args+=(-e "VLLM_ENABLE_SCALE_OUT_ENDPOINTS=1")
    # The gateway asks for N+1 logprobs, so the API's top_logprobs 20 stays exact (vLLM's default cap: 20).
    gateway_args+=(--max-logprobs 21)
  fi
  local host_ip="$HEAD_IP"
  if [[ "$rank" != "0" ]]; then
    host_ip="$(ip -4 -o addr show "$IFACE" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1)"
    host_ip="${host_ip:-10.100.8.2}"
  fi
  env_args+=(-e "VLLM_HOST_IP=$host_ip")

  local rank_args=()
  if [[ "$rank" == "0" ]]; then
    rank_args+=(--host "$VLLM_API_HOST" --port "$VLLM_API_PORT")
  else
    rank_args+=(--headless)
  fi

  local eager_args=()
  if [[ "$ENFORCE_EAGER" == "1" ]]; then
    eager_args+=(--enforce-eager)
  else
    eager_args+=(--compilation-config "$COMPILATION_CONFIG")
  fi
  # FlashInfer SM120 sparse-MLA autotune feeds DeepGEMM paged-MQA which
  # asserts block_kv in {32, 64}; skip that warmup on this pack.
  local kernel_args=(
    --kernel-config '{"enable_flashinfer_autotune":false,"enable_jit_warmup":false}'
  )

  # docker/patch/pm_qos.py holds a PM QoS request through this device (root in the container).
  local qos_args=()
  if [[ -n "${DSV41_PM_QOS_US:-}" && "$DSV41_PM_QOS_US" != 0 ]]; then
    qos_args+=(--device /dev/cpu_dma_latency)
  fi
  local cpuset_args=()
  if [[ "$rank" != "0" && -n "${WORKER_CPUSET:-}" ]]; then
    cpuset_args+=(--cpuset-cpus "$WORKER_CPUSET")
  fi

  local vol_args=(
    -v "${HF_CACHE}:${HF_HOME_IN_CONTAINER}"
    -v "${jit_host}:/cache/jit"
  )
  if [[ -d "$PATCH_DIR" ]]; then
    vol_args+=(
      -v "${PATCH_DIR}:/opt/dsv41-patch:ro"
      -v "${PATCH_DIR}/sitecustomize.py:/usr/lib/python3.12/sitecustomize.py:ro"
    )
  fi
  local batched_args=()
  if [[ -n "$MAX_NUM_BATCHED_TOKENS" ]]; then
    batched_args+=(--max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS")
  fi
  local load_args=()
  if [[ "$LOAD_FORMAT" != "auto" ]]; then
    load_args+=(--load-format "$LOAD_FORMAT")
  fi
  local spec_args=()
  if [[ -n "$SPEC_CONFIG" ]]; then
    spec_args+=(--speculative-config "$SPEC_CONFIG")
  fi
  local lm_args=()
  if [[ "$LANGUAGE_MODEL_ONLY" == "1" ]]; then
    lm_args+=(--language-model-only)
  else
    if [[ -n "${MM_ENCODER_TP_MODE:-}" ]]; then
      lm_args+=(--mm-encoder-tp-mode "$MM_ENCODER_TP_MODE")
    fi
    if [[ "${SKIP_MM_PROFILING:-1}" == "1" ]]; then
      lm_args+=(--skip-mm-profiling)
    fi
  fi
  # vLLM mirrors the MM processor cache in the API server and EngineCore (default 4 GiB each).
  # Headless worker (rank != 0) runs no API/MM processor, so pin its MM processor cache to 0.
  if [[ "$LANGUAGE_MODEL_ONLY" != "1" ]]; then
    if [[ "$rank" != "0" ]]; then
      lm_args+=(--mm-processor-cache-gb 0)
    elif [[ -n "${MM_PROCESSOR_CACHE_GB:-}" ]]; then
      lm_args+=(--mm-processor-cache-gb "$MM_PROCESSOR_CACHE_GB")
    fi
  fi
  # Sliding-window prefix-cache checkpoints every N tokens (vLLM default 0: replay boundary only).
  local cache_args=()
  if [[ -n "${PREFIX_CACHE_RETENTION_INTERVAL:-}" ]]; then
    cache_args+=(--prefix-cache-retention-interval "$PREFIX_CACHE_RETENTION_INTERVAL")
  fi
  local extra_args=()
  read -ra extra_args <<<"$EXTRA_ARGS"
  local kv_dtype_arg="$KV_CACHE_DTYPE"
  if [[ "$kv_dtype_arg" == fp8_e4m3 ]]; then
    kv_dtype_arg=fp8
  fi

  log "Starting $CONTAINER_NAME rank=$rank model=$serve_model ctx=$MAX_MODEL_LEN quant=$QUANTIZATION engram_disk=$DSV41_ENGRAM_DISK"
  docker run -d \
    --name "$CONTAINER_NAME" \
    --restart no \
    --gpus all \
    --network host \
    --ipc host \
    --shm-size 32g \
    --device /dev/infiniband \
    "${qos_args[@]}" \
    "${cpuset_args[@]}" \
    --cap-add IPC_LOCK \
    --ulimit memlock=-1:-1 \
    "${vol_args[@]}" \
    "${env_args[@]}" \
    --entrypoint vllm \
    "$IMAGE" \
    serve \
    "$serve_model" \
    --tensor-parallel-size "$TP" \
    --nnodes "$NNODES" \
    --node-rank "$rank" \
    --distributed-executor-backend mp \
    --master-addr "$HEAD_IP" \
    --master-port "$MASTER_PORT" \
    "${rank_args[@]}" \
    --max-model-len "$MAX_MODEL_LEN" \
    --kv-cache-dtype "$kv_dtype_arg" \
    --kv-cache-memory "$KV_CACHE_MEMORY" \
    --gpu-memory-utilization "$UTIL" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    "${batched_args[@]}" \
    "${eager_args[@]}" \
    "${kernel_args[@]}" \
    --block-size "$BLOCK_SIZE" \
    "${cache_args[@]}" \
    --quantization "$QUANTIZATION" \
    "${spec_args[@]}" \
    "${lm_args[@]}" \
    --tokenizer-mode deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --reasoning-parser deepseek_v41 \
    --default-chat-template-kwargs '{"thinking":false}' \
    --exclude-tools-when-tool-choice-none \
    --structured-outputs-config '{"backend":"xgrammar"}' \
    --enable-prompt-tokens-details \
    "${gateway_args[@]}" \
    "${load_args[@]}" \
    --served-model-name "$SERVED_NAME" \
    --trust-remote-code \
    "${extra_args[@]}"
}

# Worker helpers (head side). An ssh failure is "unknown", never "exited".
WORKER_STARTED=0
WORKER_LOG=""
# vLLM serve.py logs this when the headless rank starts connecting to HEAD_IP:MASTER_PORT.
WORKER_LAUNCH_MARK="headless multiproc executor"

SSH_MUX_SOCK=""
SSH_MUX_OPTS=(-o BatchMode=yes -o ConnectTimeout=5)

init_ssh_mux() {
  local safe_host="${WORKER_HOST//[^a-zA-Z0-9._-]/_}"
  safe_host="${safe_host:0:32}"
  # Keep ControlPath well under Linux UNIX_PATH_MAX (108 bytes).
  SSH_MUX_SOCK="/tmp/dsv41-ssh-${USER:-u}-${safe_host}-$$.sock"
  SSH_MUX_OPTS=(
    -o BatchMode=yes
    -o ConnectTimeout=5
    -o ControlMaster=auto
    -o "ControlPath=$SSH_MUX_SOCK"
    -o ControlPersist=120
  )
}

close_ssh_mux() {
  if [[ -n "${SSH_MUX_SOCK:-}" && -S "$SSH_MUX_SOCK" ]]; then
    ssh -o "ControlPath=$SSH_MUX_SOCK" -O exit "$WORKER_HOST" >/dev/null 2>&1 || true
    rm -f "$SSH_MUX_SOCK" 2>/dev/null || true
  fi
}

worker_ssh() { ssh "${SSH_MUX_OPTS[@]}" "$WORKER_HOST" "$@"; }

local_patch_sha() {
  if [[ ! -d "$PATCH_DIR" ]]; then
    echo "none"
    return 0
  fi
  (cd "$PATCH_DIR" && find . -type f ! -path '*/__pycache__/*' ! -name '*.pyc' ! -name '.*' | LC_ALL=C sort | xargs -r sha256sum | sha256sum | awk '{print $1}')
}

# 0 = running, 1 = not running, 2 = unknown (ssh or docker failed).
worker_state() {
  local names
  names="$(worker_ssh "docker ps --format '{{.Names}}'" 2>/dev/null)" || return 2
  grep -qx -- "$CONTAINER_NAME" <<<"$names"
}

save_worker_logs() {
  [[ -n "$WORKER_LOG" ]] && return 0
  mkdir -p "$RUN_STATE"
  WORKER_LOG="$RUN_STATE/worker-$(date +%Y%m%d-%H%M%S).log"
  if worker_ssh "docker logs $(printf '%q' "$CONTAINER_NAME")" >"$WORKER_LOG" 2>&1; then
    echo "Worker logs saved to $WORKER_LOG" >&2
  else
    echo "Could not read worker logs from $WORKER_HOST (partial output in $WORKER_LOG)" >&2
  fi
}

fail_worker_exited() {
  echo "Worker $CONTAINER_NAME on $WORKER_HOST is not running. Last worker logs:" >&2
  save_worker_logs
  tail -n 120 "$WORKER_LOG" >&2
  exit 1
}

# Save a local container's logs to .run-state/<label>-<ts>.log, then remove it.
remove_local_with_logs() {
  local name="$1" label="$2" saved
  docker ps -a --format '{{.Names}}' | grep -qx -- "$name" || return 0
  saved="$RUN_STATE/$label-$(date +%Y%m%d-%H%M%S).log"
  mkdir -p "$RUN_STATE"
  docker logs "$name" >"$saved" 2>&1 || true
  echo "${label^} logs saved to $saved. Removing $name here." >&2
  docker rm -f "$name" >/dev/null 2>&1 \
    || echo "Could not remove $name here. Run ./stop.sh." >&2
}

# EXIT trap while the head is starting: keep both ranks' logs, then remove
# both containers so a failed boot does not leave a 97.73 GiB rank loaded on
# either node (a started head keeps waiting on the rendezvous otherwise).
# The gateway, if it started, goes the same way.
HEAD_STARTED=0
GATEWAY_STARTED=0
cleanup_worker_on_failure() {
  local rc=$?
  trap - EXIT
  if [[ "$rc" != 0 && "$WORKER_STARTED" == 1 ]]; then
    echo "Head start failed (exit $rc). Removing $CONTAINER_NAME on $WORKER_HOST." >&2
    save_worker_logs
    worker_ssh "docker rm -f $(printf '%q' "$CONTAINER_NAME")" >/dev/null 2>&1 \
      || echo "Could not remove $CONTAINER_NAME on $WORKER_HOST. Run ./stop.sh." >&2
    if [[ "$HEAD_STARTED" == 1 ]]; then
      remove_local_with_logs "$CONTAINER_NAME" head
    fi
    if [[ "$GATEWAY_STARTED" == 1 ]]; then
      remove_local_with_logs "$GATEWAY_CONTAINER_NAME" gateway
    fi
  fi
  close_ssh_mux
  exit "$rc"
}

# Start the head in parallel once the worker container is confirmed running (overlapping both ranks'
# ~17 s Python/vLLM imports before TCP rendezvous). Set WAIT_WORKER_MARK=1 to restore serial wait.
wait_worker_launch() {
  local i st logs
  st=0
  worker_state || st=$?
  if [[ "$st" == 1 ]]; then
    fail_worker_exited
  fi
  if [[ "${WAIT_WORKER_MARK:-0}" != "1" ]]; then
    log "Worker container running on $WORKER_HOST (connecting to $HEAD_IP:$MASTER_PORT in parallel). Starting head."
    return 0
  fi
  for i in $(seq 1 60); do
    st=0
    worker_state || st=$?
    if [[ "$st" == 1 ]]; then
      fail_worker_exited
    fi
    logs="$(worker_ssh "docker logs $(printf '%q' "$CONTAINER_NAME") 2>&1" 2>/dev/null || true)"
    if grep -qF -- "$WORKER_LAUNCH_MARK" <<<"$logs"; then
      log "Worker is connecting to $HEAD_IP:$MASTER_PORT. Starting head."
      return 0
    fi
    sleep 2
  done
  log "No '$WORKER_LAUNCH_MARK' in the worker log after 120s. Starting head anyway."
}

# Wait for 127.0.0.1:$1/health and /v1/models (listing SERVED_NAME) while container $2 runs: $3 s timeout (0.25 s polls).
wait_ready() {
  local port="$1" name="$2" polls="$3" i body st max_ticks
  max_ticks=$((polls * 4))
  log "Waiting for http://127.0.0.1:${port}/health and /v1/models"
  for i in $(seq 1 "$max_ticks"); do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      body="$(curl -sf "http://127.0.0.1:${port}/v1/models" || true)"
      if [[ -n "$body" && "$body" == *"$SERVED_NAME"* ]]; then
        log "Ready -> http://127.0.0.1:${port}/v1  (context=$MAX_MODEL_LEN)"
        printf '%s\n' "$body"
        echo
        return 0
      fi
    fi
    if (( i % 4 == 0 )) && ! docker ps --format '{{.Names}}' | grep -qx "$name"; then
      echo "Container exited early: $name. Logs:" >&2
      docker logs "$name" 2>&1 | tail -120 >&2
      exit 1
    fi
    if [[ "$WORKER_STARTED" == 1 ]] && (( i % 48 == 0 )); then
      st=0
      worker_state || st=$?
      if [[ "$st" == 1 ]]; then
        fail_worker_exited
      fi
    fi
    sleep 0.25
    if (( i % 240 == 0 )); then
      log "still loading... ($((i / 4))s) - docker logs -f $name"
    fi
  done
  echo "Timed out waiting for API. Recent logs:" >&2
  docker logs "$name" 2>&1 | tail -120 >&2
  exit 1
}

# API_GATEWAY=1: start the DeepSeek API gateway on PORT in parallel with vLLM boot (its /health proxies
# upstream and returns 502 until vLLM is ready), then wait_gateway_ready confirms /health + /v1/models.
start_gateway_bg() {
  [[ "$API_GATEWAY" == 1 ]] || return 0
  ensure_gateway
  # A fixed mmap threshold returns large freed buffers (decoded images) to the OS: with glibc's dynamic threshold
  # the gateway kept ~680 MiB after three 6-image requests, with this ~100 MiB.
  local env_args=(-e PYTHONPATH=/opt/dsr -e PYTHONDONTWRITEBYTECODE=1 -e MALLOC_MMAP_THRESHOLD_=131072) name
  for name in "${GATEWAY_ENVS[@]}"; do
    env_args+=(-e "$name=${!name}")
  done
  if docker ps -a --format '{{.Names}}' | grep -qx "$GATEWAY_CONTAINER_NAME"; then
    log "Removing existing container $GATEWAY_CONTAINER_NAME"
    docker rm -f "$GATEWAY_CONTAINER_NAME" >/dev/null
  fi
  GATEWAY_STARTED=1
  log "Starting $GATEWAY_CONTAINER_NAME in parallel: the DeepSeek API on port $PORT in front of $DSV41_GATEWAY_UPSTREAM"
  docker run -d \
    --name "$GATEWAY_CONTAINER_NAME" \
    --restart on-failure:3 \
    --network host \
    --memory "$GATEWAY_MEMORY" \
    --cpus 4 \
    -v /dev/null:/usr/lib/python3.12/sitecustomize.py:ro \
    -v "$GATEWAY_SITE:/opt/dsr:ro" \
    -v "$GATEWAY_DIR:/opt/dsv41-gateway:ro" \
    -v "$HF_CACHE/hub:$HF_HOME_IN_CONTAINER/hub:ro" \
    "${env_args[@]}" \
    --entrypoint python3 \
    "$IMAGE" \
    /opt/dsv41-gateway/dsv41_gateway.py \
    --host 0.0.0.0 \
    --port "$PORT" \
    --tokenizer "$SNAPSHOT_IN_CONTAINER/tokenizer.json" \
    --served-model-name "$SERVED_NAME"
}

start_gateway() {
  [[ "$API_GATEWAY" == 1 ]] || return 0
  if [[ "$GATEWAY_STARTED" != 1 ]]; then
    start_gateway_bg
  fi
  wait_ready "$PORT" "$GATEWAY_CONTAINER_NAME" 60
}

# Grep both ranks' logs (and the gateway's) for the engagement markers kept next to each patch.
audit_engagement() {
  [[ "$AUDIT" == off ]] && return 0
  local ts name logs=() envs=(ENFORCE_EAGER="$ENFORCE_EAGER" API_GATEWAY="$API_GATEWAY")
  ts="$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$RUN_STATE"
  docker logs "$CONTAINER_NAME" >"$RUN_STATE/audit-head-$ts.log" 2>&1 || true
  logs+=("head=$RUN_STATE/audit-head-$ts.log")
  if [[ "$WORKER_STARTED" == 1 ]]; then
    worker_ssh "docker logs $(printf '%q' "$CONTAINER_NAME")" >"$RUN_STATE/audit-worker-$ts.log" 2>&1 || true
    logs+=("worker=$RUN_STATE/audit-worker-$ts.log")
  fi
  if [[ "$API_GATEWAY" == 1 ]]; then
    docker logs "$GATEWAY_CONTAINER_NAME" >"$RUN_STATE/audit-gateway-$ts.log" 2>&1 || true
    logs+=("gateway=$RUN_STATE/audit-gateway-$ts.log")
  fi
  for name in "${FORWARD_ENVS[@]%%=*}"; do
    envs+=("$name=${!name:-}")
  done
  # K-aware: the served pack's routed-expert K must be covered by the p2b dataflow kernel.
  local pack_args=()
  [[ -n "${SNAPSHOT:-}" ]] && pack_args=(--pack-config "$SNAPSHOT/config.json")
  if ! env "${envs[@]}" python3 "$SCRIPT_DIR/tools/engagement_audit.py" --mode "$AUDIT" "${pack_args[@]}" "${logs[@]}"; then
    echo "AUDIT=strict: a patch did not engage (see above). The serve is up; ./stop.sh tears it down." >&2
    exit 1
  fi
}

# First-request JIT (Triton, CuTeDSL, TileLang mHC split buckets) off the user's TTFT. Nonce prompts stay out of the prefix cache.
warmup() {
  [[ "$WARMUP" == 1 ]] || return 0
  local vision_args=() warmup_args=()
  [[ "$LANGUAGE_MODEL_ONLY" == 1 ]] && vision_args=(--no-vision)
  [[ "${DSV41_MHC_PREFILL_FUSED:-0}" == 1 ]] && warmup_args+=(--skip-mhc-buckets)
  log "Warmup: greedy, t=0.7, nonce prefill and a small image (${vision_args[*]} ${warmup_args[*]:-full})"
  python3 "$SCRIPT_DIR/tools/warmup.py" --url "http://127.0.0.1:${PORT}/v1/chat/completions" --model "$SERVED_NAME" "${vision_args[@]}" "${warmup_args[@]}" \
    || echo "WARNING: warmup failed. The serve is up; the first requests pay the JIT." >&2
}

if [[ "${PREFLIGHT_ONLY:-0}" == "1" ]]; then
  ensure_image
  ensure_weights
  exit 0
fi

ROLE="$(detect_role)"
log "role=$ROLE host=$(host_short)"

if [[ "$ORCHESTRATE" == "auto" && "$ROLE" == "head" ]]; then
  refuse_foreign_serve
  remove_orphan_gateway
  refuse_busy_port
  HEAD_PREFLIGHT_DONE=0
  if [[ "$NNODES" -gt 1 ]]; then
    init_ssh_mux
    if ! command -v ssh >/dev/null 2>&1 || ! worker_ssh true >/dev/null 2>&1; then
      close_ssh_mux
      echo "Cannot SSH to $WORKER_HOST. Refusing to start a TP=$TP head rank alone (NNODES=$NNODES)." >&2
      exit 1
    fi
    # run.sh knobs the worker needs, plus FORWARD_ENVS. %q keeps quotes and JSON intact.
    worker_config=(
      IMAGE CONTAINER_NAME PORT MASTER_PORT HEAD_IP IFACE HCA
      MAX_MODEL_LEN MAX_NUM_SEQS UTIL KV_CACHE_MEMORY KV_CACHE_DTYPE BLOCK_SIZE TP NNODES
      SERVED_NAME SKIP_DOWNLOAD SPEC SPEC_CONFIG NUM_SPECULATIVE_TOKENS ENFORCE_EAGER
      COMPILATION_CONFIG MAX_NUM_BATCHED_TOKENS FORCE_UNSAFE_CTX FORCE_UNSAFE_ENGRAM
      FORCE_UNSAFE_QUANT LOAD_FORMAT QUANTIZATION SNAPSHOT_SHA HF_CACHE MODEL EXTRA_ARGS
      MM_PROCESSOR_CACHE_GB PREFIX_CACHE_RETENTION_INTERVAL API_GATEWAY VLLM_PORT DROP_HOST_CACHES
      DSV41_SHORT_PROMPT_GRAPH_SIZE SKIP_MM_PROFILING WORKER_CPUSET
    )
    worker_env="ROLE=worker ORCHESTRATE=0 DSV41_PATCH_DIR=\$HOME/$WORKER_PATCH_DIR"
    for name in "${worker_config[@]}" "${FORWARD_ENVS[@]%%=*}"; do
      worker_env+=" $name=$(printf '%q' "${!name:-}")"
    done
    # The head turned the tiers into SPEC_CONFIG and COMPILATION_CONFIG above; the worker takes those as they are.
    worker_env+=" NUM_SPECULATIVE_TOKENS_PER_BATCH=0"
    # Preflight both nodes (image, weights, EXL3 config; the gateway's wheel on the head) before any container starts.
    log "Preflight $(host_short)"
    ensure_image
    ensure_weights
    ensure_gateway
    HEAD_PREFLIGHT_DONE=1
    local_run_sha="$(sha256sum "$0" | awk '{print $1}')"
    patch_sha="$(local_patch_sha)"
    remote_probe="$(worker_ssh "img=0; docker image inspect $(printf '%q' "$IMAGE") >/dev/null 2>&1 && img=1; r=\$(sha256sum /tmp/dsv41-exl3-run.sh 2>/dev/null | awk '{print \$1}'); p=\$(cat ~/$WORKER_PATCH_DIR/.patch_sha 2>/dev/null || true); printf '%s %s %s\n' \"\$img\" \"\${r:-none}\" \"\${p:-none}\"" 2>/dev/null || echo "0 none none")"
    read -r remote_has_img remote_run_sha remote_patch_sha <<<"$remote_probe"
    if [[ "${AUTO_BUILD_IMAGE:-1}" == "1" && "$remote_has_img" != "1" ]]; then
      log "Syncing $IMAGE to $WORKER_HOST (first run only)"
      docker save "$IMAGE" | worker_ssh docker load
    fi
    if [[ "$remote_run_sha" != "$local_run_sha" ]]; then
      scp "${SSH_MUX_OPTS[@]}" -q "$0" "${WORKER_HOST}:/tmp/dsv41-exl3-run.sh"
    fi
    log "Preflight $WORKER_HOST"
    if ! worker_ssh "$worker_env PREFLIGHT_ONLY=1 bash /tmp/dsv41-exl3-run.sh"; then
      close_ssh_mux
      echo "Preflight failed on $WORKER_HOST. No container was started." >&2
      exit 1
    fi
    mkdir -p "$RUN_STATE"
    printf '%s\n' "$WORKER_HOST" >"$RUN_STATE/worker_host"
    if [[ "$remote_patch_sha" != "$patch_sha" || "$patch_sha" == "none" ]]; then
      worker_ssh "rm -rf ~/$WORKER_PATCH_DIR && mkdir -p ~/.cache"
      scp "${SSH_MUX_OPTS[@]}" -q -r "$PATCH_DIR" "${WORKER_HOST}:$WORKER_PATCH_DIR"
      worker_ssh "printf '%s\n' $(printf '%q' "$patch_sha") > ~/$WORKER_PATCH_DIR/.patch_sha"
    else
      log "Worker patches unchanged (sha=${patch_sha:0:12}); skipping scp"
    fi
    trap cleanup_worker_on_failure EXIT
    trap 'trap - EXIT; close_ssh_mux; echo "Interrupted. Containers keep loading; ./stop.sh stops both ranks." >&2; exit 130' INT
    WORKER_STARTED=1
    log "Starting worker on $WORKER_HOST first"
    worker_ssh "$worker_env SKIP_LOCAL_PREFLIGHT=1 bash /tmp/dsv41-exl3-run.sh"
    wait_worker_launch
  fi
  HEAD_STARTED=1
  SKIP_LOCAL_PREFLIGHT="$HEAD_PREFLIGHT_DONE" start_local 0
  start_gateway_bg
  wait_ready "$VLLM_API_PORT" "$CONTAINER_NAME" 3600
  start_gateway
  trap - EXIT INT
  audit_engagement
  close_ssh_mux
  warmup
  log "Stop with: ./stop.sh"
elif [[ "$ROLE" == "worker" ]]; then
  start_local 1
  log "Worker rank 1 is up. Head should start next."
else
  start_local 0
  start_gateway_bg
  wait_ready "$VLLM_API_PORT" "$CONTAINER_NAME" 3600
  start_gateway
  audit_engagement
  warmup
  log "Stop with: ./stop.sh"
fi
