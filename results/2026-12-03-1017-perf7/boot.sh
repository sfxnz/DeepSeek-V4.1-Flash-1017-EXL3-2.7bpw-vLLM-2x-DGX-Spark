#!/usr/bin/env bash
# 1017 promoted boot of the perf7 frontier stack (Wave 2.1 polish): the serve env written out, then ./run.sh.
# Every value equals the recipe.yaml serve.env default, so a plain ./run.sh boots the same serve, and every
# DSV41_* lever default is exported here (tests/test_recipe_ops.py test_defaults_match_promoted_boot).
# Against the perf6 promoted boot (results/2026-12-02-1017-perf6/boot.sh):
#   - perf7 KV capacity: KV_CACHE_MEMORY raised 6.0 GiB -> 8.0 GiB (8589934592 B = 3,038,615 lossless FP8
#     tokens, 6.08x @ 500K; 4x256K resident soak PASS 4/4, 0 preemptions, 0 B spark2 swap-out) unlocked by
#     in-process headless worker, rank-0 lazy Vision, collapsed Engram W_kv, and CUDA-clean Zygote CoW fork.
#   - perf7 CUDA graphs: DSV41_SHORT_PROMPT_GRAPH_SIZE=0 drops the M=32 graph ([1,5,6,10,12,15,18,20,24]) so
#     T>=25 routes to eager moe_prefill_tc_fp8 without the M=32 p2b_coop_dfw padding cliff.
#   - perf7 Wave 2 defaults: O(1)+C++17 direct-slot EXL3 scatter (18.87 GB/s co-load = 99.3% SOL), memoized
#     KV planner, boot self-test cache, cuDNN MXFP8 prewarm + SM120 fused MLA->FP8/UE8M0, split-K Markov,
#     DSpark Block-2 (1-2:4), and early Token-0 flush.
# Run with: SKIP_DOWNLOAD=1 AUDIT=strict results/2026-12-03-1017-perf7/boot.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

export IMAGE=dsv41-flash-exl3-sm121:e22-perf7
export SNAPSHOT_SHA=2.7bpw-mcg-hq
export KV_CACHE_MEMORY=8589934592
export DSV41_KV_PACKED_GROUPS=1
export MAX_MODEL_LEN=500000
export MAX_NUM_SEQS=4
export UTIL=0.75
export MAX_NUM_BATCHED_TOKENS=8192
export NUM_SPECULATIVE_TOKENS=5
export NUM_SPECULATIVE_TOKENS_PER_BATCH=0
export MM_PROCESSOR_CACHE_GB=0.25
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
export DSV41_ENGRAM_TOKMAP_CACHE=1
export DSV41_APISERVER_PREWARM=1
export DSV41_POST_LOAD_TRIM=1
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
export DSV41_ODIRECT_COLOAD=1
export DSV41_WOA_PREPACK=1
export DSV41_DSPARK_SPARSE_MARKOV=1
# Round-35 levers.
export DSV41_DSPARK_SPARSE_MARKOV_TOPK=1024
export DSV41_P2B_COOP=2
export DSV41_DENSE_GEMV=1
export DSV41_MHC_DET_SPLITS=16
export DSV41_ENGRAM_NATIVE_STAGE=1
export DSV41_ENGRAM_NATIVE_MAX_TOKENS=32
export DSV41_ENGRAM_EARLY_HASH=1
export DSV41_ATTN_T2R_DEDUP=1
export DSV41_SWA_META_FUSED=1
export DSV41_MOE_PREP_FUSED=1
export DSV41_CANDIDATE_MASK_BOUNDED=1
export DSV41_INDEXER_WP_GEMV=1
# perf2 kv-pack.
export DSV41_SWA_META_BATCHED=1
# perf2/perf5/perf6 prefill-moe + perf3/perf4/perf5 prefill-mhc.
export DSV41_MOE_PREFILL_TC=1
export DSV41_MOE_PREFILL_BF16_OUT=1
export DSV41_MOE_PREFILL_FP8=1
export DSV41_MHC_PREFILL_FUSED=1
# perf2 decoder-skip.
export DSV41_DECODER_REPLAY_ROWS=2670
export DSV41_PREFIX_END_FALLBACK=1
export DSV41_PREFIX_REPLY_RETAIN=1
# perf2/perf5 dspark.
export DSV41_DSPARK_ADAPTIVE=1
export DSV41_DSPARK_MXFP4_GEMV=1
export DSV41_DSPARK_PER_BATCH_DRAFT=0
# perf2/perf5 decode & NCCL levers.
export DSV41_PM_QOS_US=20
export DSV41_ENGRAM_WKV_TP=1
export DSV41_MHC_DET_OVERLAP=1
export DSV41_NCCL_EAGER_TWIN=1
export DSV41_NCCL_GRAPH_MAX_CTAS=4
# perf2 c4-sched.
export DSV41_SCHED_PREFILL_CAP=2048
export DSV41_SCHED_DECODE_STEPS=1
# api-parity vision-16bit.
export DSV41_IMAGE_16BIT_GRAY=1
# api-parity gateway.
export API_GATEWAY=1
export DSV41_GATEWAY_STRICT=0
export DSV41_GATEWAY_BLOCK_PRIVATE_URLS=0

exec ./run.sh "$@"
