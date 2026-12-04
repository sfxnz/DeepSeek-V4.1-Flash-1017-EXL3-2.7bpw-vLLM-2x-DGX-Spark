# DeepSeek-V4.1-Flash EXL3 runtime for GB10 (sm_121).
# Official day-0 image plus Engram-on-disk, vllm-exl3, and ExLlamaV3 kernels.
FROM vllm/vllm-openai:deepseekv41-flash-0909@sha256:d84a123255b822fc22508635218000187221794f59c0694c33b0650d1e377d58

COPY patch /opt/dsv41-patch
RUN python3 /opt/dsv41-patch/apply_engram_disk.py \
      --engram /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/common/engram.py \
      --weights /usr/local/lib/python3.12/dist-packages/vllm/model_executor/model_loader/weight_utils.py \
 && python3 /opt/dsv41-patch/apply_engram_prestage.py \
      --engram /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/common/engram.py \
      --model-state /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/nvidia/model_state.py

# Plugin source is cloned at build so the pin is in the RUN line, not a floating latest.
# Native p2b CUDA is parameterized by hidden/inter in 128-wide tiles. The
# host gate used to allow only 4096 x {1024,2048}; widen_p2b_shapes.py also
# allows V4.1 TP=2 5120x1152. coop + dataflow (DSV41_P2B_COOP=1|2; run.sh defaults to 2
# since round 35; unset or 0 runs the SORT=0/1 kernels, byte-identical to canonical-e13's)
# are the k3 round-3 stages that docker/Dockerfile.e14 layers on canonical-e13 as
# canonical-e14 (the round-3 serve arms' review-e14, same image ID). kbits (1017 pack:
# coop/dataflow at K 2/3/4 and K_gu != K_d, expert_bits in the plugin, exl3_moe_kmix) is the
# stage docker/Dockerfile.e15 layers on canonical-e14 as e15-kbits; rows (perf2: the native
# decode MoE for 9..24 rows, p2b_coop_dfw_kernel) is the stage docker/Dockerfile.e16 layers on
# e15-kbits as e16-rows. This file applies the same chain from scratch and builds e16-rows
# (tests/test_widen_p2b_dataflow.py and tests/test_widen_p2b_rows.py keep them in sync).
ARG VLLM_EXL3_REF=d3cfd394920360d69f820d2dc96f8292a9e10283
ARG EXLLAMAV3_REF=5be886578ec80324c2c715269387be2058724b6e
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      git libcusparse-dev-13-0 libcusolver-dev-13-0 \
 && git clone https://github.com/turboderp-org/exllamav3.git /opt/exllamav3 \
 && git -C /opt/exllamav3 checkout "$EXLLAMAV3_REF" \
 && python3 /opt/dsv41-patch/patch_exllamav3_aarch64.py /opt/exllamav3/exllamav3/exllamav3_ext \
 && TORCH_CUDA_ARCH_LIST=12.1a python3 -m pip install --no-build-isolation --no-deps /opt/exllamav3 \
 && python3 -c "import torch, exllamav3, exllamav3_ext; assert hasattr(exllamav3_ext, 'exl3_moe'); print('exllamav3 ok')" \
 && git clone https://github.com/vcruz305/vllm-exl3.git /opt/vllm-exl3 \
 && git -C /opt/vllm-exl3 checkout "$VLLM_EXL3_REF" \
 && python3 /opt/dsv41-patch/fix_vllm_exl3_setup.py /opt/vllm-exl3/setup.py \
 && python3 /opt/dsv41-patch/widen_p2b_shapes.py /opt/vllm-exl3 \
 && python3 /opt/dsv41-patch/widen_p2b_mrow.py /opt/vllm-exl3 \
 && python3 /opt/dsv41-patch/widen_p2b_cfg1.py /opt/vllm-exl3 \
 && python3 /opt/dsv41-patch/widen_p2b_codebook.py /opt/vllm-exl3 \
 && python3 /opt/dsv41-patch/widen_p2b_fshift.py /opt/vllm-exl3 \
 && python3 /opt/dsv41-patch/widen_p2b_srcsort.py /opt/vllm-exl3 \
 && python3 /opt/dsv41-patch/widen_p2b_coop.py /opt/vllm-exl3 \
 && python3 /opt/dsv41-patch/widen_p2b_dataflow.py /opt/vllm-exl3 \
 && python3 /opt/dsv41-patch/widen_p2b_kbits.py /opt/vllm-exl3 \
 && python3 /opt/dsv41-patch/widen_p2b_rows.py /opt/vllm-exl3 \
 && TORCH_CUDA_ARCH_LIST=12.1a python3 -m pip install --no-build-isolation --no-deps /opt/vllm-exl3 \
 && python3 -c "import torch, vllm_exl3, vllm_exl3_c; so = open(vllm_exl3_c.__file__, 'rb').read(); assert hasattr(vllm_exl3_c, 'p2b_fused_moe'); assert b'DSV41_P2B_SRC_SORT' in so and b'DSV41_P2B_COOP' in so and b'p2b coop dataflow kernel engaged' in so; assert b'p2b_coop_df_kernelILi23ELi1E' in so and b'p2b_coop_df_kernelILi4ELi1E' in so; assert hasattr(vllm_exl3_c, 'exl3_moe_kmix'); import vllm_exl3.exl3 as e; assert hasattr(e.Exl3Config, 'expert_bits_for_prefix'); assert b'p2b_coop_dfw_kernelILi2ELi1E' in so and b'p2b_coop_dfw_kernelILi23ELi1E' in so and b'p2b coop dataflow wide kernel engaged' in so; assert vllm_exl3_c.P2B_WIDE_ROWS == 32; assert hasattr(e, '_native_moe_wide_rows'); print('vllm_exl3 rows32 cuda ok')" \
 && rm -rf /opt/exllamav3 /opt/vllm-exl3 /var/lib/apt/lists/*

# Tensor-core routed-MoE prefill kernel (perf2 prefill-moe, DSV41_MOE_PREFILL_TC=1): prebuilt into
# /opt/dsv41-moe-prefill-tc/<source hash>/ against the installed ExLlamaV3 headers. The serve mounts docker/patch
# over /opt/dsv41-patch: with the same kernel sources the prebuilt module loads; edited sources compile at first
# use (~1-2 min per rank).
RUN TORCH_CUDA_ARCH_LIST=12.1a MAX_JOBS=4 python3 /opt/dsv41-patch/moe_prefill_tc.py \
      --prebuild /opt/dsv41-moe-prefill-tc --arch 121a \
 && python3 -c "import sys, torch; sys.path.insert(0, '/opt/dsv41-patch'); import moe_prefill_tc as m; tag = m.source_tag(); mod = m._load_prebuilt(tag); assert mod is not None and int(mod.ABI) == 1 and hasattr(mod, 'moe_prefill_tc') and hasattr(mod, 'moe_prefill_tc_fp8'), tag; print('moe_prefill_tc prebuilt ok', tag)" \
 && find /opt/dsv41-moe-prefill-tc -name '*.o' -delete

# Prebuild dense_gemv, dspark_mxfp4_moe, engram_native (O_DIRECT + Linux AIO), direct_loader C++17,
# mla_prefill_fused_f8, mhc_det + dspark_fused_markov cubins, and mhc_prefill cubin.
RUN TORCH_CUDA_ARCH_LIST=12.1a MAX_JOBS=4 python3 /opt/dsv41-patch/dense_gemv.py \
      --prebuild /opt/dsv41-dense-gemv --arch 121a \
 && find /opt/dsv41-dense-gemv -name '*.o' -delete \
 && TORCH_CUDA_ARCH_LIST=12.1a MAX_JOBS=4 python3 /opt/dsv41-patch/dspark_mxfp4_moe.py \
      prebuild /opt/dsv41-dspark-mxfp4-moe \
 && find /opt/dsv41-dspark-mxfp4-moe -name '*.o' -delete \
 && python3 /opt/dsv41-patch/engram_native_stage.py --prebuild /opt/dsv41-engram-native \
 && python3 /opt/dsv41-patch/startup_fast_load.py --prebuild /opt/dsv41-direct-loader \
 && TORCH_CUDA_ARCH_LIST=12.1a MAX_JOBS=4 python3 /opt/dsv41-patch/mla_prefill_fused_f8.py \
      --prebuild /opt/dsv41-mla-fused-f8 --arch 121a \
 && find /opt/dsv41-mla-fused-f8 -name '*.o' -delete \
 && python3 /opt/dsv41-patch/mhc_det_rt.py --prebuild /opt/dsv41-mhc-det --arch sm_121a --src /opt/dsv41-patch/mhc_det.cu \
 && python3 /opt/dsv41-patch/mhc_det_rt.py --prebuild /opt/dsv41-mhc-det --arch sm_121a --src /opt/dsv41-patch/dspark_fused_markov.cu \
 && python3 -c "import sys; sys.path.insert(0, '/opt/dsv41-patch'); from pathlib import Path; import mhc_prefill as m; m.prebuild_cubin(Path('/opt/dsv41-mhc-prefill'), 'sm_121a')"

ENV VLLM_PLUGINS=vllm_exl3
ENV VLLM_EXL3_MOE_KERNEL=native
ENV DSV41_ENGRAM_DISK=1
COPY patch/sitecustomize.py /usr/lib/python3.12/sitecustomize.py
# E10: (16,64) tiles for decode-sized m in the flashinfer b12x dense GEMM
# (2x CTAs at n<=8192; no K-split exists in that kernel), and a boot log of
# the o_proj wo_a runtime dtype (pack stores F8; loader hands over bf16 ->
# torch.bmm -> sm_80 WMMA, the next decode target).
RUN python3 /opt/dsv41-patch/widen_b12x_smalls.py /usr/local/lib/python3.12/dist-packages/flashinfer/gemm/kernels/dense_blockscaled_gemm_sm120_b12x.py \
 && python3 /opt/dsv41-patch/probe_wo_a.py /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/nvidia/ops/o_proj.py \
 && python3 /opt/dsv41-patch/fix_o_proj_woa_fp8.py /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/nvidia/ops/o_proj.py
# NOTE: the optional `pip install b12x` extra is deliberately NOT installed:
# with the package present, vLLM routes dense MXFP8 projections through the
# b12x package kernels and prose decode measured 5-9% slower than the
# flashinfer cute-dsl path at equal acceptance (2026-09-19 A/B, two 5-run
# batches per image). Revisit only with a proper kernel-level A/B.
# run.sh warns when IMAGE lacks this label (e.g. a stale local :latest).
LABEL dsv41.recipe.patches="shapes,mrow,cfg1,codebook,fshift,srcsort,coop,dataflow,kbits,rows32,b12x_smalls,fix_o_proj_woa_fp8,woa_prepack,moe_prefill_tc_fp8,dense_gemv_prebuilt,engram_native_aio_t24,mhc_det_t32,mhc_prefill_mega,engram_eager_safe,odirect_coload,lazy_sitecustomize,dualrail_nccl_split,dspark_mxfp4_moe,dspark_per_batch_draft,dspark_tau_matrix,engram_async_c0,engram_tokmap_cache,apiserver_prewarm,post_load_trim,perf7_w1,perf7_w2,startup_fast_load,startup_kv_planner_fast,startup_boot_cache,startup_zygote,direct_loader_cpp,uma_headless_exec,vision_rank0_only,vision_lazy_load,nvme_kv_odirect,dense_gemv_m32,dspark_fast_draft,dspark_markov_splitk,dspark_block2,mhc_det_post_li,sam_draft_ext,prefill_mxfp8_cudnn,prefill_mxfp8_prewarm,mla_prefill_fused_f8,engram_wkv_collapse,prefill_dspark_slice,moe_prefill_fuse_shared,ttft_early_token0"
# Build provenance (docker build --build-arg DSV41_GIT_REV=$(git rev-parse HEAD)
#   --build-arg DSV41_TREE_DIFF=$(git diff HEAD --binary -- docker | sha256sum | cut -c1-64)).
ARG DSV41_GIT_REV=unknown
ARG DSV41_TREE_DIFF=unknown
LABEL dsv41.recipe.git_rev="$DSV41_GIT_REV" dsv41.recipe.tree_diff_sha256="$DSV41_TREE_DIFF"
ENTRYPOINT ["vllm", "serve"]
