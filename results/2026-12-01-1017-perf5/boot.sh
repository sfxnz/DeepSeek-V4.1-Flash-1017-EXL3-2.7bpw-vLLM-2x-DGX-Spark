#!/usr/bin/env bash
# 1017 promoted boot of the perf5 frontier stack: the serve env written out, then ./run.sh.
# Every value equals the recipe.yaml serve.env default, so a plain ./run.sh boots the same serve, and every
# DSV41_* lever default is exported here (tests/test_recipe_ops.py test_defaults_match_promoted_boot).
# Against the perf4 promoted boot (results/2026-12-01-1017-perf4/boot.sh):
#   - perf5 C1 & C4 decode: uniform k=5 (NUM_SPECULATIVE_TOKENS=5, NUM_SPECULATIVE_TOKENS_PER_BATCH=0) backed by
#     P2B_WIDE_ROWS=32, mhc_det T<=32, engram_native T<=32, Blackwell zero-padding dspark_mxfp4_moe GEMV
#     (DSV41_DSPARK_MXFP4_GEMV=1), dense_gemv engram_wkv_tp/wo_b/wo_a M<=20/shared_down M<=24, and split NCCL
#     graph maxCTAs=4 (DSV41_NCCL_EAGER_TWIN=1, DSV41_NCCL_GRAPH_MAX_CTAS=4). C4 structured 204.9 -> 275.3-276.2
#     tok/s (+34.4-34.8%), C4 structured TTFT 362.9 -> 226.4 ms (-37.6%), C1 greedy prose 50.1 -> 51.7 tok/s,
#     C1 structured 103.1 -> 105.5 tok/s. Pareto low-ITL prose toggle:
#     NUM_SPECULATIVE_TOKENS_PER_BATCH=1-2:5,3-4:3 DSV41_DSPARK_PER_BATCH_DRAFT=1 (105.1 tok/s C4 prose, 84.7 ms).
#   - perf5 prefill & TTFT: moe_prefill_tc Blackwell bf16x2 REDG (DSV41_MOE_PREFILL_BF16_OUT=1), fused
#     mhc_prefill_mega + li_mega cubin, T=32 short-prompt CUDA graph (DSV41_SHORT_PROMPT_GRAPH_SIZE=32), and
#     threaded native Engram gather. 64K cold prefill 3,290.3 -> 3,568.1 tok/s (peak 3,660.8, +8.4%); 16K
#     3,132.9 -> 3,325.8 (+6.2%); 4K 2,291.4 -> 2,404.5 (+4.9%). Short TTFT 27-117 tok: -17.0% to -26.8%.
#   - perf5 KV capacity: KV_CACHE_MEMORY 5.0 GiB -> 6.0 GiB (6442450944 bytes, 2,278,965 KV tokens, +20.0%,
#     4.56x @ 500K; 4x256K 1.02M-token resident soak PASS with min MemAvailable 5.49/4.12 GiB, 0 B swap-out on
#     spark2, 81 MiB on spark1).
#   - perf5 cold startup: IMAGE e19-perf4 -> e20-perf5 (striped 2-node pinned O_DIRECT + direct-CUDA RoCE
#     co-load DSV41_ODIRECT_COLOAD=1 at 13.07 GB/s target / 19.56 GB/s DSpark, lazy _PostImportHook + EngineCore
#     background pre-warm, parallel gateway startup, 4-size FULL graph capture). Cold boot (idle host):
#     91.26 s vLLM (:8001) / 91.32 s gateway (:8000) / 96.65 s total post-warmup (-14.4% vs 112.95 s).
# Run with: SKIP_DOWNLOAD=1 AUDIT=strict results/2026-12-01-1017-perf5/boot.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

export IMAGE=dsv41-flash-exl3-sm121:e20-perf5
export SNAPSHOT_SHA=2.7bpw-mcg-hq
export KV_CACHE_MEMORY=6442450944
export DSV41_KV_PACKED_GROUPS=1
export MAX_MODEL_LEN=500000
export MAX_NUM_SEQS=4
export UTIL=0.75
export MAX_NUM_BATCHED_TOKENS=8192
export NUM_SPECULATIVE_TOKENS=5
export NUM_SPECULATIVE_TOKENS_PER_BATCH=0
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
# perf2/perf5 prefill-moe + perf3/perf4/perf5 prefill-mhc.
export DSV41_MOE_PREFILL_TC=1
export DSV41_MOE_PREFILL_BF16_OUT=1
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

exec ./run.sh
