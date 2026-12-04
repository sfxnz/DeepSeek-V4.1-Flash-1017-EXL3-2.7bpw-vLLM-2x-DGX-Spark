// Wave 2 Startup Track B1: C++17 Direct-Slot Binary Weight Loader & CUDA Chunk Scatter.
//
// Compiled into /opt/dsv41-direct-loader/dsv41_direct_loader.so during Docker build:
//   g++ -O3 -std=c++17 -shared -fPIC dsv41_direct_loader.cpp -o dsv41_direct_loader.so -ldl
//
// Eliminates per-tensor Python dispatch across 188,690 EXL3/dense checkpoint tensors by
// executing packed 48-byte DirectSlotOp batches in C++:
//   - CPU mode (`dsv41_execute_manifest_cpu`): O_DIRECT/pread + FULL/COL_TP/ROW_TP/SCALAR_I32
//     scatter into host buffers (used for unit verification and CPU buffers).
//   - CUDA mode (`dsv41_scatter_chunk_cuda`): resolves libcuda.so.1 driver symbols once via
//     dlsym (`cuMemcpyHtoDAsync_v2`, `cuMemcpyDtoDAsync_v2`, `cuMemcpy2DAsync_v2`) and
//     scatters an entire 128 MiB co-load or local O_DIRECT chunk (pinned host OR RoCE gpu_rx)
//     directly into target GPU parameters with 1 driver call per tensor and 0 Python loops.

#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#pragma pack(push, 1)
struct ManifestHeader {
    char magic[8];
    uint32_t version;
    uint32_t tp_rank;
    uint32_t tp_size;
    uint32_t num_params;
    uint64_t num_ops;
};

struct DirectSlotOp {
    uint32_t shard_id;
    uint32_t dst_param_id;
    uint64_t file_off;      // byte offset within shard (manifest) or within chunk (chunk scatter)
    uint64_t nbytes;        // total source tensor bytes
    uint64_t dst_byte_off;  // destination byte offset from dst_param_ptrs[dst_param_id]
    uint16_t shard_op;      // 0=FULL, 1=COL_TP, 2=ROW_TP, 3=SCALAR_I32
    uint16_t tp_rank;
    uint16_t tp_size;
    uint16_t elem_bytes;
    uint32_t dim0;
    uint32_t dim1;
};
#pragma pack(pop)

static_assert(sizeof(DirectSlotOp) == 48, "DirectSlotOp must be exactly 48 bytes");

enum ShardOpKind : uint16_t {
    SHARD_OP_FULL = 0,
    SHARD_OP_COL_TP = 1,
    SHARD_OP_ROW_TP = 2,
    SHARD_OP_SCALAR_I32 = 3,
};

// Minimal CUDA Driver API ABI definitions (zero compile-time CUDA SDK header dependency).
using CUresult = int;
using CUdeviceptr = uint64_t;
using CUstream = void*;
constexpr CUresult CUDA_SUCCESS_VAL = 0;

enum CUmemorytype_enum : int {
    CU_MEMORYTYPE_HOST_VAL = 1,
    CU_MEMORYTYPE_DEVICE_VAL = 2,
};

struct CUDA_MEMCPY2D_ABI {
    size_t srcXInBytes;
    size_t srcY;
    CUmemorytype_enum srcMemoryType;
    const void* srcHost;
    CUdeviceptr srcDevice;
    void* srcArray;
    size_t srcPitch;

    size_t dstXInBytes;
    size_t dstY;
    CUmemorytype_enum dstMemoryType;
    void* dstHost;
    CUdeviceptr dstDevice;
    void* dstArray;
    size_t dstPitch;

    size_t WidthInBytes;
    size_t Height;
};

using cuMemcpyHtoDAsync_fn = CUresult (*)(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount, CUstream hStream);
using cuMemcpyDtoDAsync_fn = CUresult (*)(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream);
using cuMemcpy2DAsync_fn = CUresult (*)(const CUDA_MEMCPY2D_ABI* pCopy, CUstream hStream);

struct CudaDriverApi {
    bool initialized = false;
    bool available = false;
    cuMemcpyHtoDAsync_fn htod = nullptr;
    cuMemcpyDtoDAsync_fn dtod = nullptr;
    cuMemcpy2DAsync_fn copy2d = nullptr;
};

static CudaDriverApi g_cuda_api;

static bool ensure_cuda_driver_api() {
    if (g_cuda_api.initialized) {
        return g_cuda_api.available;
    }
    g_cuda_api.initialized = true;
    void* handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!handle) {
        handle = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (!handle) {
        g_cuda_api.available = false;
        return false;
    }
    g_cuda_api.htod = reinterpret_cast<cuMemcpyHtoDAsync_fn>(dlsym(handle, "cuMemcpyHtoDAsync_v2"));
    g_cuda_api.dtod = reinterpret_cast<cuMemcpyDtoDAsync_fn>(dlsym(handle, "cuMemcpyDtoDAsync_v2"));
    g_cuda_api.copy2d = reinterpret_cast<cuMemcpy2DAsync_fn>(dlsym(handle, "cuMemcpy2DAsync_v2"));
    g_cuda_api.available = (g_cuda_api.htod != nullptr && g_cuda_api.dtod != nullptr && g_cuda_api.copy2d != nullptr);
    return g_cuda_api.available;
}

static int pread_all(int fd, uint8_t* dst, size_t nbytes, off_t off) {
    size_t got = 0;
    while (got < nbytes) {
        ssize_t r = pread(fd, dst + got, nbytes - got, off + static_cast<off_t>(got));
        if (r <= 0) return -1;
        got += static_cast<size_t>(r);
    }
    return 0;
}

extern "C" int dsv41_direct_loader_abi_version() {
    return 1;
}

extern "C" int dsv41_cuda_driver_ready() {
    return ensure_cuda_driver_api() ? 1 : 0;
}

extern "C" int dsv41_execute_manifest_cpu(
    const uint8_t* manifest_buf,
    size_t manifest_len,
    const char* const* shard_paths,
    uint32_t num_shards,
    uint64_t* dst_param_ptrs,
    uint32_t num_params,
    uint8_t* scratch_buf,
    size_t scratch_cap,
    uint64_t* out_ops_done,
    uint64_t* out_bytes_copied
) {
    if (manifest_len < sizeof(ManifestHeader)) return -1;
    const auto* hdr = reinterpret_cast<const ManifestHeader*>(manifest_buf);
    if (std::memcmp(hdr->magic, "DSV41LM1", 8) != 0 || hdr->version != 1) return -2;
    if (hdr->num_params > num_params) return -3;
    size_t need = sizeof(ManifestHeader) + static_cast<size_t>(hdr->num_ops) * sizeof(DirectSlotOp);
    if (manifest_len < need) return -4;

    const auto* ops = reinterpret_cast<const DirectSlotOp*>(manifest_buf + sizeof(ManifestHeader));
    uint64_t ops_done = 0;
    uint64_t bytes_copied = 0;

    int cur_shard = -1;
    int cur_fd = -1;
    for (uint64_t i = 0; i < hdr->num_ops; ++i) {
        const DirectSlotOp& op = ops[i];
        if (op.shard_id >= num_shards || op.dst_param_id >= num_params) {
            if (cur_fd >= 0) close(cur_fd);
            return -5;
        }
        if (static_cast<int>(op.shard_id) != cur_shard) {
            if (cur_fd >= 0) close(cur_fd);
            cur_fd = open(shard_paths[op.shard_id], O_RDONLY);
            if (cur_fd < 0) return -6;
            cur_shard = static_cast<int>(op.shard_id);
        }
        if (op.nbytes > scratch_cap) {
            close(cur_fd);
            return -7;
        }
        if (pread_all(cur_fd, scratch_buf, static_cast<size_t>(op.nbytes), static_cast<off_t>(op.file_off)) != 0) {
            close(cur_fd);
            return -8;
        }
        uint8_t* dst = reinterpret_cast<uint8_t*>(dst_param_ptrs[op.dst_param_id]) + op.dst_byte_off;
        if (op.shard_op == SHARD_OP_FULL) {
            std::memcpy(dst, scratch_buf, static_cast<size_t>(op.nbytes));
            bytes_copied += op.nbytes;
        } else if (op.shard_op == SHARD_OP_COL_TP) {
            if (op.tp_size == 0 || (op.dim1 % op.tp_size) != 0) {
                close(cur_fd);
                return -9;
            }
            size_t row_bytes = static_cast<size_t>(op.dim1) * op.elem_bytes;
            size_t local_cols = op.dim1 / op.tp_size;
            size_t local_bytes = local_cols * op.elem_bytes;
            size_t col_off = static_cast<size_t>(op.tp_rank) * local_bytes;
            for (uint32_t r = 0; r < op.dim0; ++r) {
                std::memcpy(dst + r * local_bytes, scratch_buf + r * row_bytes + col_off, local_bytes);
            }
            bytes_copied += static_cast<uint64_t>(op.dim0) * local_bytes;
        } else if (op.shard_op == SHARD_OP_ROW_TP) {
            if (op.tp_size == 0 || (op.dim0 % op.tp_size) != 0) {
                close(cur_fd);
                return -10;
            }
            size_t local_rows = op.dim0 / op.tp_size;
            size_t slice_bytes = local_rows * static_cast<size_t>(op.dim1) * op.elem_bytes;
            size_t row_off = static_cast<size_t>(op.tp_rank) * slice_bytes;
            std::memcpy(dst, scratch_buf + row_off, slice_bytes);
            bytes_copied += slice_bytes;
        } else if (op.shard_op == SHARD_OP_SCALAR_I32) {
            std::memcpy(dst, scratch_buf, 4);
            bytes_copied += 4;
        } else {
            close(cur_fd);
            return -11;
        }
        ++ops_done;
    }
    if (cur_fd >= 0) close(cur_fd);
    if (out_ops_done) *out_ops_done = ops_done;
    if (out_bytes_copied) *out_bytes_copied = bytes_copied;
    return 0;
}

// Scatter an in-memory chunk (pinned host buffer if src_is_device==0, or CUDA device buffer
// such as RoCE gpu_rx if src_is_device==1) directly into target CUDA parameter pointers.
extern "C" int dsv41_scatter_chunk_cuda(
    uint64_t src_buf_addr,
    size_t src_buf_bytes,
    int src_is_device,
    const uint8_t* ops_buf,
    uint64_t num_ops,
    const uint64_t* dst_param_ptrs,
    uint32_t num_params,
    void* cuda_stream,
    uint64_t* out_bytes_copied
) {
    if (!ensure_cuda_driver_api()) return -100;
    const auto* ops = reinterpret_cast<const DirectSlotOp*>(ops_buf);
    uint64_t bytes_copied = 0;

    for (uint64_t i = 0; i < num_ops; ++i) {
        const DirectSlotOp& op = ops[i];
        if (op.dst_param_id >= num_params) return -5;
        if (op.file_off + op.nbytes > src_buf_bytes) return -6;

        CUdeviceptr dst_dev = static_cast<CUdeviceptr>(dst_param_ptrs[op.dst_param_id] + op.dst_byte_off);
        CUresult cres = CUDA_SUCCESS_VAL;

        if (op.shard_op == SHARD_OP_FULL) {
            if (src_is_device) {
                cres = g_cuda_api.dtod(dst_dev, static_cast<CUdeviceptr>(src_buf_addr + op.file_off), static_cast<size_t>(op.nbytes), cuda_stream);
            } else {
                cres = g_cuda_api.htod(dst_dev, reinterpret_cast<const void*>(src_buf_addr + op.file_off), static_cast<size_t>(op.nbytes), cuda_stream);
            }
            bytes_copied += op.nbytes;
        } else if (op.shard_op == SHARD_OP_ROW_TP) {
            if (op.tp_size == 0 || (op.dim0 % op.tp_size) != 0) return -10;
            size_t local_rows = op.dim0 / op.tp_size;
            size_t slice_bytes = local_rows * static_cast<size_t>(op.dim1) * op.elem_bytes;
            size_t row_off = static_cast<size_t>(op.tp_rank) * slice_bytes;
            if (row_off + slice_bytes > op.nbytes) return -12;
            uint64_t src_addr = src_buf_addr + op.file_off + row_off;
            if (src_is_device) {
                cres = g_cuda_api.dtod(dst_dev, static_cast<CUdeviceptr>(src_addr), slice_bytes, cuda_stream);
            } else {
                cres = g_cuda_api.htod(dst_dev, reinterpret_cast<const void*>(src_addr), slice_bytes, cuda_stream);
            }
            bytes_copied += slice_bytes;
        } else if (op.shard_op == SHARD_OP_COL_TP) {
            if (op.tp_size == 0 || (op.dim1 % op.tp_size) != 0) return -9;
            size_t row_bytes = static_cast<size_t>(op.dim1) * op.elem_bytes;
            size_t local_cols = op.dim1 / op.tp_size;
            size_t local_bytes = local_cols * op.elem_bytes;
            size_t col_off = static_cast<size_t>(op.tp_rank) * local_bytes;
            if (op.dim0 == 1) {
                uint64_t src_addr = src_buf_addr + op.file_off + col_off;
                if (src_is_device) {
                    cres = g_cuda_api.dtod(dst_dev, static_cast<CUdeviceptr>(src_addr), local_bytes, cuda_stream);
                } else {
                    cres = g_cuda_api.htod(dst_dev, reinterpret_cast<const void*>(src_addr), local_bytes, cuda_stream);
                }
            } else {
                CUDA_MEMCPY2D_ABI desc{};
                desc.srcXInBytes = col_off;
                desc.srcY = 0;
                desc.srcMemoryType = src_is_device ? CU_MEMORYTYPE_DEVICE_VAL : CU_MEMORYTYPE_HOST_VAL;
                desc.srcHost = src_is_device ? nullptr : reinterpret_cast<const void*>(src_buf_addr + op.file_off);
                desc.srcDevice = src_is_device ? static_cast<CUdeviceptr>(src_buf_addr + op.file_off) : 0;
                desc.srcPitch = row_bytes;

                desc.dstXInBytes = 0;
                desc.dstY = 0;
                desc.dstMemoryType = CU_MEMORYTYPE_DEVICE_VAL;
                desc.dstDevice = dst_dev;
                desc.dstPitch = local_bytes;

                desc.WidthInBytes = local_bytes;
                desc.Height = op.dim0;
                cres = g_cuda_api.copy2d(&desc, cuda_stream);
            }
            bytes_copied += static_cast<uint64_t>(op.dim0) * local_bytes;
        } else if (op.shard_op == SHARD_OP_SCALAR_I32) {
            uint64_t src_addr = src_buf_addr + op.file_off;
            if (src_is_device) {
                cres = g_cuda_api.dtod(dst_dev, static_cast<CUdeviceptr>(src_addr), 4, cuda_stream);
            } else {
                cres = g_cuda_api.htod(dst_dev, reinterpret_cast<const void*>(src_addr), 4, cuda_stream);
            }
            bytes_copied += 4;
        } else {
            return -11;
        }
        if (cres != CUDA_SUCCESS_VAL) return -200 - cres;
    }
    if (out_bytes_copied) *out_bytes_copied = bytes_copied;
    return 0;
}
