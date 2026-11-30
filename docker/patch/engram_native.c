/* Engram disk-row gather + fp8 e4m3 x ue8m0 -> bf16 dequant (EngramDiskStager).
 *
 * One call replaces, for one table and one decode step, the per-table Python
 * work of the stock stage (engram_stage_fast._fast_stage_one + the gather v2
 * DiskEngramTable path): hash ids -> owned file rows -> pread the 256 B fp8
 * row and the 8 B ue8m0 scale row -> f32(fp8) * 2^(e - 127) -> bf16 into the
 * pinned [n, local_heads, dim] staging buffer; rows this rank does not own are
 * zero. It is called through ctypes, so the GIL is released for the whole call
 * (the stock path hands the GIL back and forth ~200 times per step).
 *
 * I/O: a first pass reads every owned row with preadv2(RWF_NOWAIT), which
 * only succeeds from the page cache. Rows that miss get one
 * posix_fadvise(WILLNEED) each (their reads are then in flight together) and
 * a blocking pread afterwards. Without RWF_NOWAIT support every row is a
 * plain blocking pread. The bytes read are the same either way. Flag bit 1
 * (the prefill read-ahead, engram_prefill_ahead.py) also drops, with
 * posix_fadvise(DONTNEED) after the dequant, the pages this call brought into
 * the page cache (rows whose RWF_NOWAIT read missed); pages that were cached
 * before the call stay cached, except a cached page next to a missed row that
 * straddles a page boundary (1 in 16 rows at the real 664-byte w offset).
 * Without RWF_NOWAIT nothing is dropped.
 *
 * Numerics: lut[256] is torch's float8_e4m3fn -> float32 table, built by the
 * caller in the serving process; the product is one IEEE f32 multiply; the
 * bf16 rounding matches torch's CPU float -> bfloat16 conversion (see
 * f32_to_bf16_rne). The caller verifies the output against the stock path
 * bit for bit before trusting it.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/aio_abi.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#define ENG_ABI_VERSION 1

enum {
    ENG_ST_ROWS = 0,     /* rows in the call: n * local_heads */
    ENG_ST_OWNED = 1,    /* rows read from the file */
    ENG_ST_MISS = 2,     /* owned rows not fully in the page cache */
    ENG_ST_SYSCALLS = 3, /* preadv2 + pread + fadvise calls */
    ENG_ST_NOWAIT = 4,   /* 1 when RWF_NOWAIT was used, 0 when it fell back */
    ENG_NSTATS = 5,
};

int eng_abi_version(void) { return ENG_ABI_VERSION; }

static inline uint32_t f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return u;
}

static inline float bits_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

/* Round to nearest even, as torch's CPU float -> bfloat16 conversion does on
 * this aarch64 build. NaN keeps its sign and top payload bits and is made
 * quiet (BFCVT semantics); torch turns fp8 0x7F/0xFF (f32 0x7FF00000 /
 * 0xFFF00000) into bf16 0x7FF0 / 0xFFF0, not c10's scalar 0x7FC0. */
static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = f32_bits(f);
    if (f != f) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

/* Exported for the exhaustive numerics check. */
uint16_t eng_dequant_one(const float *lut, uint8_t w, uint8_t s) {
    return f32_to_bf16_rne(lut[w] * bits_f32((uint32_t)s << 23));
}

static int read_full(int fd, uint8_t *buf, size_t len, int64_t off, int64_t *calls) {
    size_t got = 0;
    while (got < len) {
        ssize_t n = pread(fd, buf + got, len - got, (off_t)(off + (int64_t)got));
        *calls += 1;
        if (n < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (n == 0) return -EIO; /* past EOF: the table geometry is wrong */
        got += (size_t)n;
    }
    return 0;
}

/* 1: served whole from the page cache; 0: not (retry blocking); <0: -errno. */
static int read_nowait(int fd, uint8_t *buf, size_t len, int64_t off, int64_t *calls) {
    struct iovec iov = {buf, len};
    ssize_t n = preadv2(fd, &iov, 1, (off_t)off, RWF_NOWAIT);
    *calls += 1;
    if (n == (ssize_t)len) return 1;
    if (n >= 0) return 0;
    if (errno == EAGAIN || errno == EINTR) return 0;
    return -errno;
}

/* Whole 4 KiB pages: DONTNEED leaves partial pages cached, so the span is page aligned. */
static void advise(int fd, int64_t off, int64_t len, int advice, int64_t *calls) {
    int64_t a = off & ~(int64_t)4095;
    int64_t b = (off + len + 4095) & ~(int64_t)4095;
    posix_fadvise(fd, (off_t)a, (off_t)(b - a), advice);
    *calls += 1;
}

/*
 * hash:  this table's first id, [n_tok rows] x [heads_valid ids], row stride
 *        tok_stride int32 elements (the pinned hash_host view).
 * out:   [n_tok, local_heads, dim] bf16 bits. Heads >= heads_valid are
 *        padding (the stock path pads the ids with -1) and come out zero.
 * lut:   256 f32, torch float8_e4m3fn -> float32.
 * sw/ss: scratch, n_tok * local_heads * dim and * sb bytes.
 * flags: bit 0 = try RWF_NOWAIT first; bit 1 = DONTNEED the pages that missed.
 * stats: ENG_NSTATS int64 counters (overwritten).
 * Returns 0, or -errno (the caller then disarms and uses the stock path).
 */
int eng_gather_bf16(int w_fd, int64_t w_off, int s_fd, int64_t s_off, int dim, int sb,
                    int64_t vocab_start, int64_t vocab_end, const int32_t *hash,
                    int64_t tok_stride, int n_tok, int heads_valid, int local_heads,
                    const float *lut, uint16_t *out, uint8_t *sw, uint8_t *ss, int flags,
                    int64_t *stats) {
    int64_t st[ENG_NSTATS] = {0};
    if (dim <= 0 || sb <= 0 || dim % sb != 0 || n_tok < 0 || local_heads <= 0 ||
        heads_valid < 0 || heads_valid > local_heads)
        return -EINVAL;
    const int64_t rows = (int64_t)n_tok * local_heads;
    const int qb = dim / sb;
    int nowait = flags & 1;
    uint8_t *state = NULL; /* 0 unowned, 1 read done, 2 read pending */
    uint8_t *miss = NULL;  /* flag bit 1: bit 0 = the w page missed, bit 1 = the s page */
    int rc = 0;
    st[ENG_ST_ROWS] = rows;
    if (rows == 0) goto done;
    state = (uint8_t *)malloc((size_t)rows);
    if (!state) return -ENOMEM;
    if ((flags & 2) && !(miss = (uint8_t *)calloc((size_t)rows, 1))) {
        rc = -ENOMEM;
        goto done;
    }

    for (int64_t r = 0; r < rows; r++) {
        const int t = (int)(r / local_heads), h = (int)(r % local_heads);
        const int64_t id = h < heads_valid ? (int64_t)hash[(int64_t)t * tok_stride + h] : -1;
        if (id < vocab_start || id >= vocab_end) {
            state[r] = 0;
            continue;
        }
        st[ENG_ST_OWNED] += 1;
        state[r] = 2;
        if (!nowait) continue;
        int a = read_nowait(w_fd, sw + r * dim, (size_t)dim, w_off + id * dim, &st[ENG_ST_SYSCALLS]);
        int b = a < 0 ? a : read_nowait(s_fd, ss + r * sb, (size_t)sb, s_off + id * sb, &st[ENG_ST_SYSCALLS]);
        if (miss) miss[r] = (uint8_t)((a == 0) | ((b == 0) << 1));
        if (a == 1 && b == 1) {
            state[r] = 1;
        } else if (a < 0 || b < 0) {
            int e = a < 0 ? a : b;
            if (e == -EOPNOTSUPP || e == -ENOSYS || e == -EINVAL) {
                nowait = 0; /* no RWF_NOWAIT here: every remaining row blocks */
            } else {
                rc = e;
                goto done;
            }
        }
    }
    if (nowait) {
        for (int64_t r = 0; r < rows; r++) {
            if (state[r] != 2) continue;
            const int t = (int)(r / local_heads), h = (int)(r % local_heads);
            const int64_t id = (int64_t)hash[(int64_t)t * tok_stride + h];
            st[ENG_ST_MISS] += 1;
            advise(w_fd, w_off + id * dim, dim, POSIX_FADV_WILLNEED, &st[ENG_ST_SYSCALLS]);
            advise(s_fd, s_off + id * sb, sb, POSIX_FADV_WILLNEED, &st[ENG_ST_SYSCALLS]);
        }
    }
    for (int64_t r = 0; r < rows; r++) {
        if (state[r] != 2) continue;
        const int t = (int)(r / local_heads), h = (int)(r % local_heads);
        const int64_t id = (int64_t)hash[(int64_t)t * tok_stride + h];
        rc = read_full(w_fd, sw + r * dim, (size_t)dim, w_off + id * dim, &st[ENG_ST_SYSCALLS]);
        if (rc == 0)
            rc = read_full(s_fd, ss + r * sb, (size_t)sb, s_off + id * sb, &st[ENG_ST_SYSCALLS]);
        if (rc) goto done;
        state[r] = 1;
    }
    for (int64_t r = 0; r < rows; r++) {
        uint16_t *o = out + r * dim;
        if (!state[r]) {
            memset(o, 0, (size_t)dim * sizeof *o);
            continue;
        }
        const uint8_t *w = sw + r * dim, *s = ss + r * sb;
        for (int b = 0; b < sb; b++) {
            const float scale = bits_f32((uint32_t)s[b] << 23);
            for (int j = 0; j < qb; j++) o[b * qb + j] = f32_to_bf16_rne(lut[w[b * qb + j]] * scale);
        }
    }
    for (int64_t r = 0; miss && r < rows; r++) {
        if (!miss[r]) continue;
        const int t = (int)(r / local_heads), h = (int)(r % local_heads);
        const int64_t id = (int64_t)hash[(int64_t)t * tok_stride + h];
        if (miss[r] & 1) advise(w_fd, w_off + id * dim, dim, POSIX_FADV_DONTNEED, &st[ENG_ST_SYSCALLS]);
        if (miss[r] & 2) advise(s_fd, s_off + id * sb, sb, POSIX_FADV_DONTNEED, &st[ENG_ST_SYSCALLS]);
    }
done:
    st[ENG_ST_NOWAIT] = nowait;
    free(miss);
    free(state);
    if (stats) memcpy(stats, st, sizeof st);
    return rc;
}

/* ------------------------------------------------------------------ O_DIRECT + Linux AIO
 *
 * Prefill gather path (DSV41_ENGRAM_PREFILL_DIRECT=1): reads cold Engram rows directly
 * from NVMe via O_DIRECT + native Linux AIO (SYS_io_setup/io_submit/io_getevents),
 * bypassing the page cache completely. Eliminates RWF_NOWAIT misses, WILLNEED, and
 * DONTNEED XArray lock contention while leaving existing cached decode pages untouched
 * and adding zero bytes to the page cache.
 */

static inline int sys_io_setup(unsigned nr, aio_context_t *ctx) {
    long r = syscall(SYS_io_setup, nr, ctx);
    return r < 0 ? -errno : 0;
}

static inline int sys_io_destroy(aio_context_t ctx) {
    long r = syscall(SYS_io_destroy, ctx);
    return r < 0 ? -errno : 0;
}

static inline int sys_io_submit(aio_context_t ctx, long nr, struct iocb **iocbpp) {
    long r = syscall(SYS_io_submit, ctx, nr, iocbpp);
    return r < 0 ? -errno : (int)r;
}

static inline int sys_io_getevents(aio_context_t ctx, long min_nr, long nr,
                                   struct io_event *events, struct timespec *timeout) {
    long r = syscall(SYS_io_getevents, ctx, min_nr, nr, events, timeout);
    return r < 0 ? -errno : (int)r;
}

/* Probe the minimum valid O_DIRECT alignment (512 or 4096 B) for fd; 0 if unsupported. */
int eng_dio_align(int fd) {
    void *p = NULL;
    if (posix_memalign(&p, 4096, 4096) != 0) return 0;
    int align = 0;
    if (pread(fd, p, 512, 0) >= 0) {
        align = 512;
    } else if (pread(fd, p, 4096, 0) >= 0) {
        align = 4096;
    }
    free(p);
    return align;
}

typedef struct {
    aio_context_t ctx;
    uint8_t *buf;
    int qd;
    int slot_bytes;
} eng_aio_t;

void *eng_aio_create(int qd, int slot_bytes) {
    if (qd < 2) qd = 2;
    if (qd > 512) qd = 512;
    if (slot_bytes < 8192) slot_bytes = 8192;
    eng_aio_t *a = (eng_aio_t *)calloc(1, sizeof *a);
    if (!a) return NULL;
    if (sys_io_setup((unsigned)qd, &a->ctx) < 0) {
        free(a);
        return NULL;
    }
    if (posix_memalign((void **)&a->buf, 4096, (size_t)qd * (size_t)slot_bytes) != 0) {
        sys_io_destroy(a->ctx);
        free(a);
        return NULL;
    }
    a->qd = qd;
    a->slot_bytes = slot_bytes;
    return a;
}

void eng_aio_destroy(void *ptr) {
    eng_aio_t *a = (eng_aio_t *)ptr;
    if (!a) return;
    if (a->ctx) sys_io_destroy(a->ctx);
    free(a->buf);
    free(a);
}

typedef struct {
    int32_t row;
    uint16_t in_off;
    uint16_t len;
    uint8_t is_scale;
} eng_slot_meta_t;

int eng_gather_bf16_aio(void *aio_ptr, int align,
                        int w_fd, int64_t w_off, int s_fd, int64_t s_off, int dim, int sb,
                        int64_t vocab_start, int64_t vocab_end, const int32_t *hash,
                        int64_t tok_stride, int n_tok, int heads_valid, int local_heads,
                        const float *lut, uint16_t *out, uint8_t *sw, uint8_t *ss,
                        int64_t *stats) {
    eng_aio_t *aio = (eng_aio_t *)aio_ptr;
    int64_t st[ENG_NSTATS] = {0};
    if (!aio || align <= 0 || (align & (align - 1)) != 0 ||
        dim <= 0 || sb <= 0 || dim % sb != 0 || n_tok < 0 || local_heads <= 0 ||
        heads_valid < 0 || heads_valid > local_heads)
        return -EINVAL;
    const int64_t rows = (int64_t)n_tok * local_heads;
    const int qb = dim / sb;
    const int64_t amask = (int64_t)(align - 1);
    st[ENG_ST_ROWS] = rows;
    st[ENG_ST_NOWAIT] = 2; /* direct AIO marker */
    if (rows == 0) {
        if (stats) memcpy(stats, st, sizeof st);
        return 0;
    }

    size_t hcap = 16;
    while (hcap < (size_t)rows * 2) hcap <<= 1;
    const size_t hmask = hcap - 1;

    const int qd = aio->qd;
    const int slot_bytes = aio->slot_bytes;
    int32_t *dup_of = (int32_t *)malloc((size_t)rows * sizeof(int32_t));
    int32_t *uniq_rows = (int32_t *)malloc((size_t)rows * sizeof(int32_t));
    int64_t *row_ids = (int64_t *)malloc((size_t)rows * sizeof(int64_t));
    int64_t *ht_key = (int64_t *)malloc(hcap * sizeof(int64_t));
    int32_t *ht_val = (int32_t *)malloc(hcap * sizeof(int32_t));
    struct iocb *cbs = (struct iocb *)calloc((size_t)qd, sizeof(struct iocb));
    struct iocb **ptrs = (struct iocb **)malloc((size_t)qd * sizeof(struct iocb *));
    struct io_event *evs = (struct io_event *)malloc((size_t)qd * sizeof(struct io_event));
    eng_slot_meta_t *meta = (eng_slot_meta_t *)malloc((size_t)qd * sizeof(eng_slot_meta_t));
    int *free_slots = (int *)malloc((size_t)qd * sizeof(int));
    int rc = 0;

    if (!dup_of || !uniq_rows || !row_ids || !ht_key || !ht_val ||
        !cbs || !ptrs || !evs || !meta || !free_slots) {
        rc = -ENOMEM;
        goto done;
    }
    memset(ht_val, -1, hcap * sizeof(int32_t));

    int64_t n_owned = 0;
    int64_t n_uniq = 0;
    for (int64_t r = 0; r < rows; r++) {
        const int t = (int)(r / local_heads), h = (int)(r % local_heads);
        const int64_t id = h < heads_valid ? (int64_t)hash[(int64_t)t * tok_stride + h] : -1;
        if (id < vocab_start || id >= vocab_end) {
            dup_of[r] = -1;
            continue;
        }
        n_owned++;
        row_ids[r] = id;
        size_t slot = ((uint64_t)id * 11400714819323198485ULL) & hmask;
        int32_t found = -1;
        while (ht_val[slot] >= 0) {
            if (ht_key[slot] == id) {
                found = ht_val[slot];
                break;
            }
            slot = (slot + 1) & hmask;
        }
        if (found >= 0) {
            dup_of[r] = found;
        } else {
            ht_key[slot] = id;
            ht_val[slot] = (int32_t)r;
            dup_of[r] = (int32_t)r;
            uniq_rows[n_uniq++] = (int32_t)r;
        }
    }
    st[ENG_ST_OWNED] = n_owned;
    st[ENG_ST_MISS] = n_uniq;

    int free_top = qd;
    for (int i = 0; i < qd; i++) free_slots[i] = qd - 1 - i;

    int64_t cur_u = 0;
    int cur_part = 0; /* 0 = w, 1 = s */
    int inflight = 0;
    int pend_off = 0;
    int pend_len = 0;

    while (cur_u < n_uniq || pend_off < pend_len || inflight > 0) {
        if (pend_off == pend_len) {
            pend_off = 0;
            pend_len = 0;
            while (free_top > 0 && cur_u < n_uniq) {
                int sl = free_slots[--free_top];
                int32_t r = uniq_rows[cur_u];
                int64_t id = row_ids[r];
                int fd = cur_part == 0 ? w_fd : s_fd;
                int64_t off = cur_part == 0 ? (w_off + id * dim) : (s_off + id * sb);
                int len = cur_part == 0 ? dim : sb;
                int64_t a_off = off & ~amask;
                int64_t b_off = (off + len + amask) & ~amask;
                size_t a_len = (size_t)(b_off - a_off);
                if ((int)a_len > slot_bytes) {
                    rc = -EINVAL;
                    goto drain_err;
                }
                meta[sl].row = r;
                meta[sl].in_off = (uint16_t)(off - a_off);
                meta[sl].len = (uint16_t)len;
                meta[sl].is_scale = (uint8_t)cur_part;

                struct iocb *cb = &cbs[sl];
                memset(cb, 0, sizeof *cb);
                cb->aio_data = (uint64_t)sl;
                cb->aio_lio_opcode = IOCB_CMD_PREAD;
                cb->aio_fildes = (uint32_t)fd;
                cb->aio_buf = (uint64_t)(uintptr_t)(aio->buf + (size_t)sl * (size_t)slot_bytes);
                cb->aio_nbytes = (uint64_t)a_len;
                cb->aio_offset = a_off;
                ptrs[pend_len++] = cb;

                if (cur_part == 0) {
                    cur_part = 1;
                } else {
                    cur_part = 0;
                    cur_u++;
                }
            }
        }

        while (pend_off < pend_len) {
            int r = sys_io_submit(aio->ctx, pend_len - pend_off, ptrs + pend_off);
            st[ENG_ST_SYSCALLS] += 1;
            if (r < 0) {
                if (r == -EINTR) continue;
                if (r == -EAGAIN && inflight > 0) break;
                rc = r;
                goto drain_err;
            }
            pend_off += r;
            inflight += r;
        }

        if (inflight > 0) {
            long min_nr = (cur_u < n_uniq || pend_off < pend_len)
                              ? (inflight >= qd / 2 ? qd / 4 : 1)
                              : inflight;
            if (min_nr > inflight) min_nr = inflight;
            int got;
            do {
                got = sys_io_getevents(aio->ctx, min_nr, inflight, evs, NULL);
                st[ENG_ST_SYSCALLS] += 1;
            } while (got == -EINTR);
            if (got < 0) {
                rc = got;
                goto drain_err;
            }
            for (int i = 0; i < got; i++) {
                int sl = (int)evs[i].data;
                int64_t res = evs[i].res;
                eng_slot_meta_t m = meta[sl];
                if (res < (int64_t)(m.in_off + m.len)) {
                    rc = res < 0 ? (int)res : -EIO;
                } else {
                    const uint8_t *src = aio->buf + (size_t)sl * (size_t)slot_bytes + m.in_off;
                    if (m.is_scale) {
                        memcpy(ss + (int64_t)m.row * sb, src, (size_t)sb);
                    } else {
                        memcpy(sw + (int64_t)m.row * dim, src, (size_t)dim);
                    }
                }
                free_slots[free_top++] = sl;
                inflight--;
            }
            if (rc) goto drain_err;
        }
    }

    for (int64_t r = 0; r < rows; r++) {
        uint16_t *o = out + r * dim;
        int32_t d = dup_of[r];
        if (d < 0) {
            memset(o, 0, (size_t)dim * sizeof *o);
            continue;
        }
        if (d < r) {
            memcpy(o, out + (int64_t)d * dim, (size_t)dim * sizeof *o);
            continue;
        }
        const uint8_t *w = sw + r * dim, *s = ss + r * sb;
        for (int b = 0; b < sb; b++) {
            const float scale = bits_f32((uint32_t)s[b] << 23);
            for (int j = 0; j < qb; j++)
                o[b * qb + j] = f32_to_bf16_rne(lut[w[b * qb + j]] * scale);
        }
    }
    goto done;

drain_err:
    while (inflight > 0) {
        int got = sys_io_getevents(aio->ctx, 1, inflight, evs, NULL);
        if (got <= 0) break;
        inflight -= got;
    }
done:
    free(free_slots);
    free(meta);
    free(evs);
    free(ptrs);
    free(cbs);
    free(ht_val);
    free(ht_key);
    free(row_ids);
    free(uniq_rows);
    free(dup_of);
    if (stats) memcpy(stats, st, sizeof st);
    return rc;
}
