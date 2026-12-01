#!/usr/bin/env bash
# 1017 promoted boot of the perf4 stack: the serve env written out, then ./run.sh.
# Every value equals the recipe.yaml serve.env default, so a plain ./run.sh boots the same serve, and every
# DSV41_* lever default is exported here (tests/test_recipe_ops.py test_defaults_match_promoted_boot).
# Against the perf3 promoted boot (results/2026-11-30-1017-perf3/boot.sh):
#   - perf4 startup & UMA: IMAGE e18-perf3 -> e19-perf4 (mp-helper sitecustomize guard reclaiming ~0.8-1.1 GiB
#     UMA/node; standalone mhc_prefill_post_only/li_only with 0 TileLang JIT; full O_DIRECT with 0 safe_open
#     fallbacks; boundary-only dense_gemv boot selftest). Warmup 25.1 s -> 7.4-9.5 s; cold boot 119.3 s -> 112.95 s.
#   - perf4 KV capacity: KV_CACHE_MEMORY 3.875 GiB -> 5.0 GiB (5368709120 bytes, 1,899,132 KV tokens, +29.0%,
#     3.80x @ 500K; verified with 4x256K 1.02M-token resident soak, min MemAvailable 5.16/5.01 GiB).
#   - perf4 prefill & C4 decode: dual-rail RoCE (HCA=rocep1s0f1,roceP2p1s0f1, NCCL_CROSS_NIC=0), async per-table
#     chunk-0 Engram overlap (DSV41_ENGRAM_ASYNC_CHUNK0=1), and dense_gemv M<=16/20. Cold prefill: 4K 2,291.4 tok/s
#     (+9.1%), 16K 3,132.9 tok/s (+8.7%), 64K 3,290.3 tok/s (peak 3,336.7 tok/s); C4 distinct prose 88.11 ms/step.
# Run with: SKIP_DOWNLOAD=1 AUDIT=strict results/2026-12-01-1017-perf4/boot.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

export IMAGE=dsv41-flash-exl3-sm121:e19-perf4
export SNAPSHOT_SHA=2.7bpw-mcg-hq
export KV_CACHE_MEMORY=5368709120
export DSV41_KV_PACKED_GROUPS=1
export MAX_MODEL_LEN=500000
export MAX_NUM_SEQS=4
export UTIL=0.75
export MAX_NUM_BATCHED_TOKENS=8192
export NUM_SPECULATIVE_TOKENS_PER_BATCH=1-2:5,3-4:3
export MM_PROCESSOR_CACHE_GB=1
export PREFIX_CACHE_RETENTION_INTERVAL=4096

export NCCL_CROSS_NIC=0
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
export DSV41_ENGRAM_ASYNC_CHUNK0=1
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
# perf2 prefill-moe + perf3/perf4 prefill-mhc.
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
