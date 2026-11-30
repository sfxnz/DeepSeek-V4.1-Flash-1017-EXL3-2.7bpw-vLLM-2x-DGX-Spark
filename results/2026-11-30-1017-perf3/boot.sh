#!/usr/bin/env bash
# 1017 promoted boot of the perf3 stack: the serve env written out, then ./run.sh.
# Every value equals the recipe.yaml serve.env default, so a plain ./run.sh boots the same serve, and every
# DSV41_* lever default is exported here (tests/test_recipe_ops.py test_defaults_match_promoted_boot).
# Against the perf2 promoted boot (results/2026-10-19-1017-c4/boot.sh):
#   - perf3 startup: IMAGE e16-rows -> e18-perf3 (prebuilt dense_gemv, engram_native, mhc_det, mhc_prefill,
#     moe_prefill_tc; image-ID-keyed persistent host JIT caches; parallel worker/head launch + 1s wait_ready),
#     DSV41_ODIRECT_LOAD=1 (double-buffered 128 MiB O_DIRECT safetensors loader with Engram-skip and DSpark/VL
#     shard filter). Cold startup: 628.3 s -> 92.9 s vLLM ready (6.76x faster).
#   - perf3 prefill-kernels: T2-2 gu_kernel 2 CTAs/SM + L2-slab pre-rotation (in e18-perf3),
#     DSV41_MHC_PREFILL_FUSED=1 (T2-3 bit-exact fused prefill mHC), DSV41_ENGRAM_PREFILL_DIRECT=1
#     (T2-4 512B O_DIRECT + Linux AIO QD=64 + in-block dedup Engram gather). Cold prefill:
#     4K +10.8% (2,100.9 tok/s), 16K +14.4% (2,882.2 tok/s), 64K +14.6% (3,144-3,168 tok/s).
# Run with: SKIP_DOWNLOAD=1 AUDIT=strict results/2026-11-30-1017-perf3/boot.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

export IMAGE=dsv41-flash-exl3-sm121:e18-perf3
export SNAPSHOT_SHA=2.7bpw-mcg-hq
export KV_CACHE_MEMORY=4160749568
export DSV41_KV_PACKED_GROUPS=1
export MAX_MODEL_LEN=500000
export MAX_NUM_SEQS=4
export UTIL=0.75
export MAX_NUM_BATCHED_TOKENS=8192
export NUM_SPECULATIVE_TOKENS_PER_BATCH=1-2:5,3-4:3
export MM_PROCESSOR_CACHE_GB=1
export PREFIX_CACHE_RETENTION_INTERVAL=4096

export NCCL_BUFFSIZE=1048576
export NCCL_LL128_BUFFSIZE=262144
export NCCL_PROTO='^LL128'
export NCCL_MAX_NCHANNELS=8

export DSV41_DROP_PAGE_CACHE=1
export DSV41_INDEXER_PREFILL_FACTOR=1
export DSV41_INDEXER_EXPANDED_TABLE_LAZY=1
export DSV41_PREFILL_EMPTY_CACHE_TOKENS=8192
export DSV41_PREFILL_EMPTY_CACHE_MEMAVAIL_GIB=4
export DSV41_PREFILL_EMPTY_CACHE_HOLD=1
export DSV41_PREFILL_EMPTY_CACHE_FLOOR_GIB=3
export DSV41_PREFILL_EMPTY_CACHE_GROWTH_MIB=150
export DSV41_PREFILL_EMPTY_CACHE_COUNT_PCP=1
export DSV41_FAT_SCRATCH_SHARED=1
export DSV41_MODEL_LOOP_RELEASE=1
export DSV41_ATTN_OUT_DEFER=1
export DSV41_ENGRAM_POST_INPLACE=1
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256

export DSV41_ENGRAM_DISK=1
export DSV41_ENGRAM_PREFETCH=1
export DSV41_ENGRAM_CENSUS=1
export DSV41_ENGRAM_GATHER_V2=1
export DSV41_ENGRAM_WILLNEED=1
export DSV41_ENGRAM_PREFILL_AHEAD=1
export DSV41_ENGRAM_PREFILL_DIRECT=1
export DSV41_LMHEAD_MXFP8=1

# Round-34 levers.
export DSV41_STREAM_FEED=1
export DSV41_ODIRECT_LOAD=1
export DSV41_WOA_PREPACK=1
export DSV41_DSPARK_SPARSE_MARKOV=1
# Round-35 levers.
export DSV41_DSPARK_SPARSE_MARKOV_TOPK=1024
export DSV41_P2B_COOP=2
export DSV41_DENSE_GEMV=1
export DSV41_MHC_DET_SPLITS=16
export DSV41_ENGRAM_NATIVE_STAGE=1
export DSV41_ENGRAM_EARLY_HASH=1
export DSV41_ATTN_T2R_DEDUP=1
export DSV41_SWA_META_FUSED=1
export DSV41_MOE_PREP_FUSED=1
export DSV41_CANDIDATE_MASK_BOUNDED=1
export DSV41_INDEXER_WP_GEMV=1
# perf2 kv-pack.
export DSV41_SWA_META_BATCHED=1
# perf2 prefill-moe + perf3 prefill-mhc.
export DSV41_MOE_PREFILL_TC=1
export DSV41_MHC_PREFILL_FUSED=1
# perf2 decoder-skip.
export DSV41_DECODER_REPLAY_ROWS=2670
export DSV41_PREFIX_END_FALLBACK=1
export DSV41_PREFIX_REPLY_RETAIN=1
# perf2 dspark-adaptive.
export DSV41_DSPARK_ADAPTIVE=1
# perf2 decode levers (round-35 KP add-ons).
export DSV41_PM_QOS_US=20
export DSV41_ENGRAM_WKV_TP=1
export DSV41_MHC_DET_OVERLAP=1
# perf2 c4-sched.
export DSV41_SCHED_PREFILL_CAP=2048
export DSV41_SCHED_DECODE_STEPS=1
# api-parity vision-16bit.
export DSV41_IMAGE_16BIT_GRAY=1
# api-parity gateway.
export API_GATEWAY=1
export DSV41_GATEWAY_STRICT=0
export DSV41_GATEWAY_BLOCK_PRIVATE_URLS=0

exec ./run.sh
