// lilbit.c: a small CPU runtime for sub-1-bit LittleBit language models (Qwen3 shape), in one C file.
//
// LittleBit (Lee, Kim, You, Kim; NeurIPS 2025) and LittleBit-2 (Lee, Kim; ICML 2026) store each weight matrix as
// two thin matrices of +1/-1 plus three small scale vectors, and a second "residual" pair that fixes the first
// pair's error:   W x  ~=  u1 * (U (s * (V (v2 * x))))   summed over the pairs,   s = v1 * u2.
// The official code runs this by unpacking the signs back into dense matrices. lilbit never does: it reads the
// packed bits as they are, and each bit flips the sign of its input with an xor before the inputs are summed
// (half precision by default on ARM, float32 with --exact).
//
//   make && ./lilbit model.lbit -p "The capital of France is" -n 64
//   ./lilbit model.lbit -i "tokens: 785 6722 315 9625 374" --dump-logits out.f32   (for checking against PyTorch)
//
// Exit 0 ok, 1 runtime failure, 2 bad input.
#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#include <pthread.h>
#include <stdatomic.h>
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define LB_NEON 1
#endif
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

#define ALIGN 64

// ---------------------------------------------------------------- parallel for
// A fixed pool of worker threads that spin between jobs, so starting a parallel section costs about a microsecond.
// A token runs about a thousand sections; waking threads through the OS for each one (dispatch_apply, or a new
// pthread per call) cost more than the work itself.
static int g_threads = 0;
typedef void (*range_fn)(void *ctx, int lo, int hi);
static struct {
    range_fn fn; void *ctx; int n, chunk, nchunks;
    _Atomic int next, done, gen, quit, active;
    pthread_t th[256]; int nth;
} P;

static inline void cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield");
#elif defined(__x86_64__)
    __asm__ __volatile__("pause");
#endif
}

static void run_chunks(void) {
    for (;;) {
        int i = atomic_fetch_add_explicit(&P.next, 1, memory_order_relaxed);
        if (i >= P.nchunks) break;
        int lo = i * P.chunk, hi = lo + P.chunk;
        if (hi > P.n) hi = P.n;
        P.fn(P.ctx, lo, hi);
        atomic_fetch_add_explicit(&P.done, 1, memory_order_release);
    }
}

static void *worker(void *arg) {
    (void)arg;
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    int seen = 0;
    for (;;) {
        long spins = 0;
        while (atomic_load_explicit(&P.gen, memory_order_relaxed) == seen) {
            if (atomic_load_explicit(&P.quit, memory_order_relaxed)) return NULL;
            if (++spins > 200000) usleep(50); else cpu_relax();
        }
        // announce first, then read the generation: the main thread only rewrites a job while nobody is active
        atomic_fetch_add_explicit(&P.active, 1, memory_order_seq_cst);
        int g = atomic_load_explicit(&P.gen, memory_order_seq_cst);
        if (g != seen) { seen = g; run_chunks(); }
        atomic_fetch_sub_explicit(&P.active, 1, memory_order_release);
    }
}

static void pool_start(void) {
    P.nth = g_threads - 1;
    if (P.nth > 255) P.nth = 255;
    for (int i = 0; i < P.nth; i++) pthread_create(&P.th[i], NULL, worker, NULL);
}

static void pool_stop(void) {
    atomic_store(&P.quit, 1);
    for (int i = 0; i < P.nth; i++) pthread_join(P.th[i], NULL);
}

static void parallel_for(int n, int min_chunk, range_fn fn, void *ctx) {
    int parts = g_threads * 3;
    int chunk = (n + parts - 1) / parts;
    if (chunk < min_chunk) chunk = min_chunk;
    int nchunks = (n + chunk - 1) / chunk;
    if (nchunks <= 1 || P.nth == 0) { fn(ctx, 0, n); return; }
    // every worker must have left the previous job before its fields change under it
    while (atomic_load_explicit(&P.active, memory_order_seq_cst) != 0) cpu_relax();
    P.fn = fn; P.ctx = ctx; P.n = n; P.chunk = chunk; P.nchunks = nchunks;
    atomic_store_explicit(&P.next, 0, memory_order_relaxed);
    atomic_store_explicit(&P.done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&P.gen, 1, memory_order_seq_cst);
    run_chunks();
    while (atomic_load_explicit(&P.done, memory_order_acquire) < nchunks) cpu_relax();
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void die(int code, const char *msg) { fprintf(stderr, "lilbit: %s\n", msg); exit(code); }
static void *xcalloc(size_t n, size_t sz);

static inline float bf16f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }

// ---------------------------------------------------------------- model file
typedef struct {
    const float *v2, *s, *u1;   // [in], [r], [out]
    const uint32_t *V, *U;      // [r][wi], [out][wr]   bit 1 = -1, lsb first
} lb_pair;
typedef struct { int in, out, r, npairs, wi, wr; lb_pair p[2]; } lb_linear;
typedef struct {
    const float *ln1, *ln2, *qn, *kn;
    lb_linear q, k, v, o, gate, up, down;
} layer_t;
typedef struct {
    int dim, hidden, nl, nh, nkv, hd, vocab, max_pos;
    float theta, eps;
    int lm_q8, emb_q8, qk_norm, bos, eos, tied;
    layer_t *L;
    const float *norm;
    const void *emb, *lm;            // bf16 [vocab][dim], or q8: float scale[vocab] then int8 [vocab][dim]
    const float *emb_scale, *lm_scale;
    size_t file_bytes;
} model_t;

typedef struct { const uint8_t *base; size_t pos, size; } cursor_t;
static const void *take(cursor_t *c, size_t bytes, int align) {
    if (align) c->pos = (c->pos + ALIGN - 1) / ALIGN * ALIGN;
    if (c->pos + bytes > c->size) die(2, "model file is truncated");
    const void *p = c->base + c->pos;
    c->pos += bytes;
    return p;
}

static void read_linear(cursor_t *c, lb_linear *l) {
    c->pos = (c->pos + ALIGN - 1) / ALIGN * ALIGN;
    const int32_t *h = take(c, 16, 0);
    l->in = h[0]; l->out = h[1]; l->r = h[2]; l->npairs = h[3];
    if (l->npairs < 1 || l->npairs > 2 || l->in <= 0 || l->out <= 0 || l->r <= 0) die(2, "bad LittleBit layer header");
    l->wi = (l->in + 31) / 32;
    l->wr = (l->r + 31) / 32;
    for (int k = 0; k < l->npairs; k++) {
        lb_pair *p = &l->p[k];
        p->v2 = take(c, 4 * (size_t)l->in, 1);
        p->s = take(c, 4 * (size_t)l->r, 1);
        p->u1 = take(c, 4 * (size_t)l->out, 1);
        p->V = take(c, 4 * (size_t)l->r * l->wi, 1);
        p->U = take(c, 4 * (size_t)l->out * l->wr, 1);
    }
}

static void load_model(const char *path, model_t *m) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) die(2, "cannot open model file");
    struct stat st;
    fstat(fd, &st);
    void *base = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) die(1, "mmap failed");
    close(fd);
    m->file_bytes = st.st_size;
    cursor_t c = {base, 0, st.st_size};
    const uint32_t *h = take(&c, 256, 0);
    if (h[0] != 0x5442494C || h[1] != 1) die(2, "not a lilbit v1 model file (run convert.py)");
    const int32_t *hi = (const int32_t *)h;
    m->dim = hi[2]; m->hidden = hi[3]; m->nl = hi[4]; m->nh = hi[5]; m->nkv = hi[6]; m->hd = hi[7];
    m->vocab = hi[8]; m->max_pos = hi[9];
    memcpy(&m->theta, &h[10], 4); memcpy(&m->eps, &h[11], 4);
    m->lm_q8 = hi[12]; m->emb_q8 = hi[13]; m->qk_norm = hi[14]; m->bos = hi[15]; m->eos = hi[16]; m->tied = hi[17];
    if (m->nl <= 0 || m->nl > 4096 || m->dim <= 0 || m->hd <= 0 || m->nh <= 0 || m->nkv <= 0 || m->vocab <= 0 ||
        m->nh % m->nkv || m->dim % 16 || m->hd % 2)
        die(2, "model header has impossible sizes");
    m->L = xcalloc(m->nl, sizeof(layer_t));
    for (int i = 0; i < m->nl; i++) {
        layer_t *L = &m->L[i];
        L->ln1 = take(&c, 4 * (size_t)m->dim, 1);
        L->ln2 = take(&c, 4 * (size_t)m->dim, 1);
        if (m->qk_norm) { L->qn = take(&c, 4 * (size_t)m->hd, 1); L->kn = take(&c, 4 * (size_t)m->hd, 1); }
        lb_linear *ls[7] = {&L->q, &L->k, &L->v, &L->o, &L->gate, &L->up, &L->down};
        for (int j = 0; j < 7; j++) read_linear(&c, ls[j]);
        if (L->q.in != m->dim || L->q.out != m->nh * m->hd || L->k.out != m->nkv * m->hd ||
            L->o.in != m->nh * m->hd || L->gate.out != m->hidden || L->down.in != m->hidden)
            die(2, "layer shapes do not match the header");
    }
    m->norm = take(&c, 4 * (size_t)m->dim, 1);
    size_t mat = (size_t)m->vocab * m->dim;
    if (m->emb_q8) { m->emb_scale = take(&c, 4 * (size_t)m->vocab, 1); m->emb = take(&c, mat, 1); }
    else m->emb = take(&c, 2 * mat, 1);
    if (m->tied) { m->lm = m->emb; m->lm_scale = m->emb_scale; m->lm_q8 = m->emb_q8; }
    else if (m->lm_q8) { m->lm_scale = take(&c, 4 * (size_t)m->vocab, 1); m->lm = take(&c, mat, 1); }
    else m->lm = take(&c, 2 * mat, 1);
}

// ---------------------------------------------------------------- the LittleBit matvec
// y[r] = scale[r] * sum_i sign(r, i) * x[i], where sign is -1 where the packed bit is 1. Each bit flips the sign bit
// of its input (an xor), so a row costs one load, one xor and one add per 4 inputs, all from L1. (A first version
// looked up 8-input partial sums in a 256-entry table per group; on the M5 Max it was capped by the shared L2 and
// did not get faster with more cores. bench/kernel_bench.c and bench/par_*.c measure both.)
// x must be zero-padded to words * 32 entries: padding bits are 0 (+1), so padded inputs must contribute nothing.
typedef struct {
    const uint32_t *bits; int words; const float *x; const void *xh; const float *scale; float post; float *y; int accumulate;
} mv_ctx;
static int g_exact = 0;   // --exact: float32 everywhere (the half-precision kernel is the default where the CPU has it)
#ifdef LB_NEON
static uint32x4_t SIGNMASK[16];
static void init_masks(void) {
    for (int b = 0; b < 16; b++) {
        uint32_t v[4];
        for (int j = 0; j < 4; j++) v[j] = (b >> j & 1) ? 0x80000000u : 0;
        SIGNMASK[b] = vld1q_u32(v);
    }
}
static inline float32x4_t flip(float32x4_t v, uint32x4_t m) {
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v), m));
}
static void sign_mv_range(void *vc, int lo, int hi) {
    mv_ctx *c = vc;
    const int nb = c->words * 4;
    for (int r = lo; r < hi; r++) {
        const uint8_t *row = (const uint8_t *)(c->bits + (size_t)r * c->words);
        const float *xp = c->x;
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
        for (int g = 0; g < nb; g += 2, xp += 16) {
            uint8_t b0 = row[g], b1 = row[g + 1];
            a0 = vaddq_f32(a0, flip(vld1q_f32(xp), SIGNMASK[b0 & 15]));
            a1 = vaddq_f32(a1, flip(vld1q_f32(xp + 4), SIGNMASK[b0 >> 4]));
            a2 = vaddq_f32(a2, flip(vld1q_f32(xp + 8), SIGNMASK[b1 & 15]));
            a3 = vaddq_f32(a3, flip(vld1q_f32(xp + 12), SIGNMASK[b1 >> 4]));
        }
        float v = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))) * c->scale[r];
        if (c->accumulate) c->y[r] += v; else c->y[r] = v;
    }
}
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define LB_F16 1
// Half precision: one byte of bits flips 8 inputs at once (8 lanes of 16 bits), twice the inputs per instruction of
// the float32 kernel. Each lane sums at most 16 inputs before the sum moves to float32, and lb_forward rescales the
// inputs by a power of two so the largest is near 1024: no lane can overflow, and the rescale is exact.
static uint16x8_t HMASK[256];
static void init_hmasks(void) {
    for (int b = 0; b < 256; b++) {
        uint16_t v[8];
        for (int j = 0; j < 8; j++) v[j] = (b >> j & 1) ? 0x8000 : 0;
        HMASK[b] = vld1q_u16(v);
    }
}
static inline float16x8_t hflip(const float16_t *x, uint8_t b) {
    return vreinterpretq_f16_u16(veorq_u16(vreinterpretq_u16_f16(vld1q_f16(x)), HMASK[b]));
}
static void sign_mv_range_f16(void *vc, int lo, int hi) {
    mv_ctx *c = vc;
    const int nb = c->words * 4;
    const float16_t *x0 = (const float16_t *)c->xh;
    for (int r = lo; r < hi; r++) {
        const uint8_t *row = (const uint8_t *)(c->bits + (size_t)r * c->words);
        const float16_t *xp = x0;
        float32x4_t acc = vdupq_n_f32(0);
        int g = 0;
        for (; g + 16 <= nb; g += 16) {
            float16x8_t h0 = vdupq_n_f16(0), h1 = h0, h2 = h0, h3 = h0;
            for (int k = 0; k < 16; k += 4, xp += 32) {
                h0 = vaddq_f16(h0, hflip(xp, row[g + k]));
                h1 = vaddq_f16(h1, hflip(xp + 8, row[g + k + 1]));
                h2 = vaddq_f16(h2, hflip(xp + 16, row[g + k + 2]));
                h3 = vaddq_f16(h3, hflip(xp + 24, row[g + k + 3]));
            }
            float16x8_t sm = vaddq_f16(vaddq_f16(h0, h1), vaddq_f16(h2, h3));
            acc = vaddq_f32(acc, vcvt_f32_f16(vget_low_f16(sm)));
            acc = vaddq_f32(acc, vcvt_high_f32_f16(sm));
        }
        if (g < nb) {
            float16x8_t h0 = vdupq_n_f16(0);
            for (; g < nb; g++, xp += 8) h0 = vaddq_f16(h0, hflip(xp, row[g]));
            acc = vaddq_f32(acc, vcvt_f32_f16(vget_low_f16(h0)));
            acc = vaddq_f32(acc, vcvt_high_f32_f16(h0));
        }
        float v = vaddvq_f32(acc) * c->scale[r] * c->post;
        if (c->accumulate) c->y[r] += v; else c->y[r] = v;
    }
}
#else
static void init_hmasks(void) {}
#endif
#else
static void init_masks(void) {}
static void init_hmasks(void) {}
static void sign_mv_range(void *vc, int lo, int hi) {
    mv_ctx *c = vc;
    for (int r = lo; r < hi; r++) {
        const uint32_t *row = c->bits + (size_t)r * c->words;
        float acc[4] = {0};
        for (int w = 0; w < c->words; w++) {
            uint32_t bits = row[w];
            const float *xp = c->x + 32 * w;
            for (int j = 0; j < 32; j++) {
                uint32_t u;
                memcpy(&u, &xp[j], 4);
                u ^= ((bits >> j) & 1u) << 31;
                float f;
                memcpy(&f, &u, 4);
                acc[j & 3] += f;
            }
        }
        float v = ((acc[0] + acc[1]) + (acc[2] + acc[3])) * c->scale[r];
        if (c->accumulate) c->y[r] += v; else c->y[r] = v;
    }
}
#endif

typedef struct {
    float *xs, *z;   // scratch, zero-padded: [max in], [max r]
    void *xh;        // the same in half precision
} lb_scratch;

// Writes x * 2^k as half precision into xh (zero-padded to n_pad), with k chosen so the largest |x| lands near 1024;
// returns 2^-k, the factor that undoes it.
static float to_half(const float *x, int n, int n_pad, void *xh) {
#ifdef LB_F16
    float amax = 0.f;
    for (int i = 0; i < n; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
    int e = 0;
    if (amax > 0.f) { frexpf(1024.f / amax, &e); e -= 1; }
    if (e > 60) e = 60;
    if (e < -60) e = -60;
    float f = ldexpf(1.f, e);
    float16_t *h = xh;
    for (int i = 0; i < n; i++) h[i] = (float16_t)(x[i] * f);
    for (int i = n; i < n_pad; i++) h[i] = 0;
    return ldexpf(1.f, -e);
#else
    (void)x; (void)n; (void)n_pad; (void)xh;
    return 1.f;
#endif
}

// y[out] = sum over pairs of u1 * (U (s * (V (v2 * x))))
static void lb_forward(const lb_linear *l, const float *x, float *y, lb_scratch *S) {
#ifdef LB_F16
    const int half = !g_exact;
#else
    const int half = 0;
#endif
    for (int k = 0; k < l->npairs; k++) {
        const lb_pair *p = &l->p[k];
        for (int i = 0; i < l->in; i++) S->xs[i] = x[i] * p->v2[i];
        for (int i = l->in; i < l->wi * 32; i++) S->xs[i] = 0.f;
        mv_ctx a = {p->V, l->wi, S->xs, S->xh, p->s, 1.f, S->z, 0};
#ifdef LB_F16
        if (half) { a.post = to_half(S->xs, l->in, l->wi * 32, S->xh); parallel_for(l->r, 8, sign_mv_range_f16, &a); }
        else
#endif
            parallel_for(l->r, 8, sign_mv_range, &a);
        for (int i = l->r; i < l->wr * 32; i++) S->z[i] = 0.f;
        mv_ctx b = {p->U, l->wr, S->z, S->xh, p->u1, 1.f, y, k > 0};
#ifdef LB_F16
        if (half) { b.post = to_half(S->z, l->r, l->wr * 32, S->xh); parallel_for(l->out, 32, sign_mv_range_f16, &b); }
        else
#endif
            parallel_for(l->out, 32, sign_mv_range, &b);
    }
}

// ---------------------------------------------------------------- the rest of Qwen3
static void rmsnorm(float *o, const float *x, const float *w, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)(ss / n) + eps);
    for (int i = 0; i < n; i++) o[i] = x[i] * inv * w[i];
}

typedef struct { const model_t *m; const float *x; float *out; } lm_ctx;
static void lm_range(void *vc, int lo, int hi) {
    lm_ctx *c = vc;
    const int d = c->m->dim;
    for (int r = lo; r < hi; r++) {
        float acc[8] = {0};
        if (c->m->lm_q8) {
            const int8_t *w = (const int8_t *)c->m->lm + (size_t)r * d;
#ifdef LB_NEON
            float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
            for (int i = 0; i < d; i += 16) {
                int8x16_t q = vld1q_s8(w + i);
                int16x8_t lo = vmovl_s8(vget_low_s8(q)), hi = vmovl_s8(vget_high_s8(q));
                s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vld1q_f32(c->x + i));
                s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vld1q_f32(c->x + i + 4));
                s2 = vfmaq_f32(s2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vld1q_f32(c->x + i + 8));
                s3 = vfmaq_f32(s3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vld1q_f32(c->x + i + 12));
            }
            c->out[r] = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))) * c->m->lm_scale[r];
            continue;
#else
            for (int i = 0; i < d; i += 8)
                for (int j = 0; j < 8; j++) acc[j] += (float)w[i + j] * c->x[i + j];
#endif
        } else {
            const uint16_t *w = (const uint16_t *)c->m->lm + (size_t)r * d;
#ifdef LB_NEON
            float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
            for (int i = 0; i < d; i += 16) {
                uint16x8_t h0 = vld1q_u16(w + i), h1 = vld1q_u16(w + i + 8);
                s0 = vfmaq_f32(s0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h0), 16)), vld1q_f32(c->x + i));
                s1 = vfmaq_f32(s1, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h0), 16)), vld1q_f32(c->x + i + 4));
                s2 = vfmaq_f32(s2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h1), 16)), vld1q_f32(c->x + i + 8));
                s3 = vfmaq_f32(s3, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h1), 16)), vld1q_f32(c->x + i + 12));
            }
            c->out[r] = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
            continue;
#else
            for (int i = 0; i < d; i += 8)
                for (int j = 0; j < 8; j++) acc[j] += bf16f(w[i + j]) * c->x[i + j];
#endif
        }
        float v = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        c->out[r] = c->m->lm_q8 ? v * c->m->lm_scale[r] : v;
    }
}

static void embed(const model_t *m, int tok, float *x) {
    if (m->emb_q8) {
        const int8_t *w = (const int8_t *)m->emb + (size_t)tok * m->dim;
        for (int i = 0; i < m->dim; i++) x[i] = w[i] * m->emb_scale[tok];
    } else {
        const uint16_t *w = (const uint16_t *)m->emb + (size_t)tok * m->dim;
        for (int i = 0; i < m->dim; i++) x[i] = bf16f(w[i]);
    }
}

typedef struct {
    float *x, *xb, *q, *k, *v, *att_out, *h1, *h2, *logits, *att;
    float *kc, *vc;   // [nl][max_seq][nkv*hd]
    float *cos_t, *sin_t;
    int max_seq;
    lb_scratch S;
} state_t;

static void rope(float *v, int nheads, int hd, const float *cs, const float *sn) {
    int half = hd / 2;
    for (int h = 0; h < nheads; h++) {
        float *x = v + h * hd;
        for (int i = 0; i < half; i++) {
            float a = x[i], b = x[i + half];
            x[i] = a * cs[i] - b * sn[i];
            x[i + half] = b * cs[i] + a * sn[i];
        }
    }
}

typedef struct { const model_t *m; state_t *s; int layer, pos; } att_ctx;
static void att_range(void *vc, int lo, int hi) {
    att_ctx *c = vc;
    const model_t *m = c->m;
    state_t *s = c->s;
    int hd = m->hd, kvd = m->nkv * hd, grp = m->nh / m->nkv;
    float scale = 1.0f / sqrtf((float)hd);
    const float *kc = s->kc + (size_t)c->layer * s->max_seq * kvd;
    const float *vcache = s->vc + (size_t)c->layer * s->max_seq * kvd;
    for (int h = lo; h < hi; h++) {
        const float *q = s->q + h * hd;
        float *att = s->att + (size_t)h * s->max_seq;
        int kvh = h / grp;
        float mx = -3.0e38f;
        for (int t = 0; t <= c->pos; t++) {
            const float *k = kc + (size_t)t * kvd + kvh * hd;
            float d = 0;
            for (int i = 0; i < hd; i++) d += q[i] * k[i];
            d *= scale;
            att[t] = d;
            if (d > mx) mx = d;
        }
        float sum = 0;
        for (int t = 0; t <= c->pos; t++) { att[t] = expf(att[t] - mx); sum += att[t]; }
        float *o = s->att_out + h * hd;
        memset(o, 0, hd * sizeof(float));
        for (int t = 0; t <= c->pos; t++) {
            const float *v = vcache + (size_t)t * kvd + kvh * hd;
            float a = att[t] / sum;
            for (int i = 0; i < hd; i++) o[i] += a * v[i];
        }
    }
}

static float *forward(const model_t *m, state_t *s, int tok, int pos, int want_logits) {
    int d = m->dim, hd = m->hd, kvd = m->nkv * hd;
    embed(m, tok, s->x);
    const float *cs = s->cos_t + (size_t)pos * (hd / 2), *sn = s->sin_t + (size_t)pos * (hd / 2);
    for (int l = 0; l < m->nl; l++) {
        const layer_t *L = &m->L[l];
        rmsnorm(s->xb, s->x, L->ln1, d, m->eps);
        lb_forward(&L->q, s->xb, s->q, &s->S);
        lb_forward(&L->k, s->xb, s->k, &s->S);
        lb_forward(&L->v, s->xb, s->v, &s->S);
        if (m->qk_norm) {
            for (int h = 0; h < m->nh; h++) rmsnorm(s->q + h * hd, s->q + h * hd, L->qn, hd, m->eps);
            for (int h = 0; h < m->nkv; h++) rmsnorm(s->k + h * hd, s->k + h * hd, L->kn, hd, m->eps);
        }
        rope(s->q, m->nh, hd, cs, sn);
        rope(s->k, m->nkv, hd, cs, sn);
        memcpy(s->kc + ((size_t)l * s->max_seq + pos) * kvd, s->k, kvd * sizeof(float));
        memcpy(s->vc + ((size_t)l * s->max_seq + pos) * kvd, s->v, kvd * sizeof(float));
        att_ctx ac = {m, s, l, pos};
        parallel_for(m->nh, 1, att_range, &ac);
        lb_forward(&L->o, s->att_out, s->xb, &s->S);
        for (int i = 0; i < d; i++) s->x[i] += s->xb[i];
        rmsnorm(s->xb, s->x, L->ln2, d, m->eps);
        lb_forward(&L->gate, s->xb, s->h1, &s->S);
        lb_forward(&L->up, s->xb, s->h2, &s->S);
        for (int i = 0; i < m->hidden; i++) {
            float g = s->h1[i];
            s->h1[i] = g / (1.0f + expf(-g)) * s->h2[i];
        }
        lb_forward(&L->down, s->h1, s->xb, &s->S);
        for (int i = 0; i < d; i++) s->x[i] += s->xb[i];
    }
    if (!want_logits) return NULL;
    rmsnorm(s->xb, s->x, m->norm, d, m->eps);
    lm_ctx lc = {m, s->xb, s->logits};
    parallel_for(m->vocab, 256, lm_range, &lc);
    return s->logits;
}

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n, sz);
    if (!p) die(1, "out of memory");
    return p;
}

static void state_init(const model_t *m, state_t *s, int max_seq) {
    int maxin = m->hidden > m->dim ? m->hidden : m->dim;
    if (m->nh * m->hd > maxin) maxin = m->nh * m->hd;
    int maxin_p = (maxin + 31) / 32 * 32;
    s->max_seq = max_seq;
    s->x = xcalloc(m->dim, 4); s->xb = xcalloc(m->dim, 4);
    s->q = xcalloc(m->nh * m->hd, 4); s->k = xcalloc(m->nkv * m->hd, 4); s->v = xcalloc(m->nkv * m->hd, 4);
    s->att_out = xcalloc(m->nh * m->hd, 4);
    s->h1 = xcalloc(m->hidden, 4); s->h2 = xcalloc(m->hidden, 4);
    s->logits = xcalloc(m->vocab, 4);
    s->att = xcalloc((size_t)m->nh * max_seq, 4);
    size_t kv = (size_t)m->nl * max_seq * m->nkv * m->hd;
    s->kc = xcalloc(kv, 4); s->vc = xcalloc(kv, 4);
    int half = m->hd / 2;
    s->cos_t = xcalloc((size_t)max_seq * half, 4); s->sin_t = xcalloc((size_t)max_seq * half, 4);
    for (int p = 0; p < max_seq; p++)
        for (int i = 0; i < half; i++) {
            double f = (double)p / pow((double)m->theta, 2.0 * i / m->hd);
            s->cos_t[(size_t)p * half + i] = (float)cos(f);
            s->sin_t[(size_t)p * half + i] = (float)sin(f);
        }
    int maxr = 0;
    for (int l = 0; l < m->nl; l++) {
        const layer_t *L = &m->L[l];
        const lb_linear *ls[7] = {&L->q, &L->k, &L->v, &L->o, &L->gate, &L->up, &L->down};
        for (int j = 0; j < 7; j++) if (ls[j]->r > maxr) maxr = ls[j]->r;
    }
    int maxr_p = (maxr + 31) / 32 * 32;
    s->S.xs = xcalloc(maxin_p, 4);
    s->S.z = xcalloc(maxr_p, 4);
    s->S.xh = xcalloc(maxin_p > maxr_p ? maxin_p : maxr_p, 2);
}

// ---------------------------------------------------------------- tokenizer (byte-level BPE, Qwen2 style)
typedef struct { uint64_t key; int rank, out; } merge_slot;
typedef struct {
    int n, nmerge;
    int byte_id[256];
    char **tok; int *len; uint8_t *special;
    merge_slot *tab; uint64_t mask;
    int *spec_ids; int nspec;
} tokenizer_t;

static uint64_t mix(uint64_t k) { k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33; return k; }

static void load_tokenizer(const char *path, tokenizer_t *t) {
    FILE *f = fopen(path, "rb");
    if (!f) die(2, "cannot open tokenizer file (model.lbit.tok)");
    uint32_t h[2]; int32_t nn[2];
    if (fread(h, 4, 2, f) != 2 || h[0] != 0x4B4F544C) die(2, "bad tokenizer file");
    if (fread(nn, 4, 2, f) != 2) die(2, "bad tokenizer file");
    t->n = nn[0]; t->nmerge = nn[1];
    if (fread(t->byte_id, 4, 256, f) != 256) die(2, "bad tokenizer file");
    t->tok = xcalloc(t->n, sizeof(char *)); t->len = xcalloc(t->n, sizeof(int)); t->special = xcalloc(t->n, 1);
    t->spec_ids = xcalloc(t->n, sizeof(int));
    for (int i = 0; i < t->n; i++) {
        int32_t l = 0; uint8_t sp = 0;
        if (fread(&l, 4, 1, f) != 1 || fread(&sp, 1, 1, f) != 1) die(2, "bad tokenizer file");
        t->len[i] = l; t->special[i] = sp;
        t->tok[i] = xcalloc(l + 1, 1);
        if (l && fread(t->tok[i], 1, l, f) != (size_t)l) die(2, "bad tokenizer file");
        if (sp && l) t->spec_ids[t->nspec++] = i;
    }
    uint64_t cap = 1; while (cap < (uint64_t)t->nmerge * 2) cap <<= 1;
    t->mask = cap - 1;
    t->tab = xcalloc(cap, sizeof(merge_slot));
    for (int i = 0; i < t->nmerge; i++) {
        int32_t tr[3];
        if (fread(tr, 4, 3, f) != 3) die(2, "bad tokenizer file");
        uint64_t key = ((uint64_t)(uint32_t)tr[0] << 32) | (uint32_t)tr[1];
        uint64_t hsh = mix(key) & t->mask;
        while (t->tab[hsh].key && t->tab[hsh].key != key + 1) hsh = (hsh + 1) & t->mask;
        if (!t->tab[hsh].key) { t->tab[hsh].key = key + 1; t->tab[hsh].rank = i; t->tab[hsh].out = tr[2]; }
    }
    fclose(f);
}

static int merge_lookup(const tokenizer_t *t, int a, int b, int *out) {
    uint64_t key = (((uint64_t)(uint32_t)a << 32) | (uint32_t)b) + 1;
    uint64_t h = mix(key - 1) & t->mask;
    while (t->tab[h].key) {
        if (t->tab[h].key == key) { *out = t->tab[h].out; return t->tab[h].rank; }
        h = (h + 1) & t->mask;
    }
    return -1;
}

static void bpe_chunk(const tokenizer_t *t, const uint8_t *p, int n, int *ids, int *nids) {
    int *w = xcalloc(n, sizeof(int));
    int m = n;
    for (int i = 0; i < n; i++) w[i] = t->byte_id[p[i]];
    for (;;) {
        int best = -1, bi = -1, bo = 0;
        for (int i = 0; i + 1 < m; i++) {
            int o, r = merge_lookup(t, w[i], w[i + 1], &o);
            if (r >= 0 && (best < 0 || r < best)) { best = r; bi = i; bo = o; }
        }
        if (bi < 0) break;
        w[bi] = bo;
        memmove(w + bi + 1, w + bi + 2, (m - bi - 2) * sizeof(int));
        m--;
    }
    for (int i = 0; i < m; i++) ids[(*nids)++] = w[i];
    free(w);
}

// Character classes for the Qwen2 pre-tokenizer pattern. Bytes >= 0x80 (any non-ASCII) count as letters, which is
// right for most text and wrong for non-ASCII punctuation (curly quotes, dashes); tokens then still decode to the
// same text, they are just split differently from the reference tokenizer.
static int isL(uint8_t c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80; }
static int isN(uint8_t c) { return c >= '0' && c <= '9'; }
static int isS(uint8_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }
static int isNL(uint8_t c) { return c == '\n' || c == '\r'; }

static int pre_token_len(const uint8_t *s, int n) {
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (s[0] == '\'' && n > 1) {
        int c1 = tolower(s[1]), c2 = n > 2 ? tolower(s[2]) : 0;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    }
    // [^\r\n\p{L}\p{N}]?\p{L}+
    {
        int i = 0;
        if (!isL(s[0]) && !isN(s[0]) && !isNL(s[0]) && n > 1 && isL(s[1])) i = 1;
        if (isL(s[i])) { while (i < n && isL(s[i])) i++; return i; }
    }
    // \p{N}
    if (isN(s[0])) return 1;
    // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
    {
        int i = s[0] == ' ' ? 1 : 0;
        if (i < n && !isS(s[i]) && !isL(s[i]) && !isN(s[i])) {
            while (i < n && !isS(s[i]) && !isL(s[i]) && !isN(s[i])) i++;
            while (i < n && isNL(s[i])) i++;
            return i;
        }
    }
    // whitespace
    int j = 0;
    while (j < n && isS(s[j])) j++;
    if (j > 0) {
        int last_nl = -1;
        for (int i = 0; i < j; i++) if (isNL(s[i])) last_nl = i;
        if (last_nl >= 0) return last_nl + 1;          // \s*[\r\n]+
        if (j == n) return j;                         // \s+(?!\S) at the end
        if (j > 1) return j - 1;                      // \s+(?!\S): leave one space for the next word
        return 1;                                     // \s+
    }
    return 1;
}

static int encode(const tokenizer_t *t, const char *text, int *ids, int cap) {
    int n = (int)strlen(text), nids = 0, i = 0;
    while (i < n) {
        int sid = -1, slen = 0;
        for (int k = 0; k < t->nspec; k++) {
            int id = t->spec_ids[k], l = t->len[id];
            if (l > slen && i + l <= n && memcmp(text + i, t->tok[id], l) == 0) { sid = id; slen = l; }
        }
        if (sid >= 0) {
            if (nids >= cap) die(2, "prompt is too long for --ctx");
            ids[nids++] = sid;
            i += slen;
            continue;
        }
        int end = i;
        while (end < n) {   // run up to the next special token
            int hit = 0;
            for (int k = 0; k < t->nspec && !hit; k++) {
                int id = t->spec_ids[k], l = t->len[id];
                if (end + l <= n && memcmp(text + end, t->tok[id], l) == 0) hit = 1;
            }
            if (hit) break;
            end++;
        }
        while (i < end) {
            int l = pre_token_len((const uint8_t *)text + i, end - i);
            if (nids + l > cap) die(2, "prompt is too long for --ctx");
            bpe_chunk(t, (const uint8_t *)text + i, l, ids, &nids);
            i += l;
        }
    }
    return nids;
}

// ---------------------------------------------------------------- sampling
static uint64_t rng = 0x9E3779B97F4A7C15ULL;
static float frand(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (rng >> 40) / 16777216.0f; }
typedef struct { float p; int i; } pi_t;
static int cmp_pi(const void *a, const void *b) { float x = ((pi_t *)a)->p, y = ((pi_t *)b)->p; return x < y ? 1 : x > y ? -1 : 0; }
static int sample(float *logits, int n, float temp, float topp, pi_t *buf) {
    int best = 0;
    for (int i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
    if (temp <= 0) return best;
    float mx = logits[best], sum = 0;
    for (int i = 0; i < n; i++) { buf[i].p = expf((logits[i] - mx) / temp); buf[i].i = i; sum += buf[i].p; }
    qsort(buf, n, sizeof(pi_t), cmp_pi);
    float r = frand() * sum * topp, c = 0;
    for (int i = 0; i < n; i++) { c += buf[i].p; if (c >= r) return buf[i].i; }
    return buf[0].i;
}

// ---------------------------------------------------------------- main
static void usage(void) {
    fprintf(stderr,
            "usage: lilbit MODEL.lbit [-p PROMPT | -i \"tokens: 1 2 3\"] [-n STEPS] [-t TEMP] [--top-p P] [--seed N]\n"
            "              [--chat] [--threads N] [--ctx N] [--dump-logits FILE] [--print-ids] [--exact] [--quiet]\n"
            "  --exact keeps every sum in float32 (the default uses half precision where the CPU has it).\n"
            "  --chat wraps the prompt in Qwen3's chat template with thinking turned off.\n"
            "  --dump-logits writes float32 logits for every prompt position (for checking against PyTorch).\n");
    exit(2);
}

int main(int argc, char **argv) {
    if (argc < 2) usage();
    const char *model_path = argv[1], *prompt = NULL, *ids_arg = NULL, *dump = NULL;
    int steps = 64, chat = 0, quiet = 0, ctx = 2048, print_ids = 0;
    float temp = 0.f, topp = 0.9f;
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "-p") && v) { prompt = v; i++; }
        else if (!strcmp(a, "-i") && v) { ids_arg = v; i++; }
        else if (!strcmp(a, "-n") && v) { steps = atoi(v); i++; }
        else if (!strcmp(a, "-t") && v) { temp = atof(v); i++; }
        else if (!strcmp(a, "--top-p") && v) { topp = atof(v); i++; }
        else if (!strcmp(a, "--seed") && v) { rng = strtoull(v, NULL, 10) * 2654435761ULL + 1; i++; }
        else if (!strcmp(a, "--threads") && v) { g_threads = atoi(v); i++; }
        else if (!strcmp(a, "--ctx") && v) { ctx = atoi(v); i++; }
        else if (!strcmp(a, "--dump-logits") && v) { dump = v; i++; }
        else if (!strcmp(a, "--chat")) chat = 1;
        else if (!strcmp(a, "--quiet")) quiet = 1;
        else if (!strcmp(a, "--print-ids")) print_ids = 1;
        else if (!strcmp(a, "--exact")) g_exact = 1;
        else usage();
    }
    if (g_threads <= 0) g_threads = (int)sysconf(_SC_NPROCESSORS_ONLN);
    init_masks();
    init_hmasks();
    if (!prompt && !ids_arg) usage();

    double t0 = now_s();
    model_t m = {0};
    load_model(model_path, &m);
    char tokpath[4096];
    snprintf(tokpath, sizeof tokpath, "%s.tok", model_path);
    tokenizer_t tk = {0};
    load_tokenizer(tokpath, &tk);
    state_t s = {0};
    state_init(&m, &s, ctx);
    double t_load = now_s() - t0;

    int *ids = xcalloc(ctx, sizeof(int));
    int n = 0;
    if (ids_arg) {
        const char *p = strchr(ids_arg, ':') ? strchr(ids_arg, ':') + 1 : ids_arg;
        while (*p) {
            while (*p == ' ' || *p == ',') p++;
            if (!*p) break;
            if (n >= ctx) die(2, "too many tokens for --ctx");
            char *end;
            long v = strtol(p, &end, 10);
            if (end == p) die(2, "-i takes token ids: numbers separated by spaces or commas");
            if (v < 0 || v >= m.vocab) die(2, "-i has a token id outside the model's vocabulary");
            ids[n++] = (int)v;
            p = end;
        }
    } else {
        char *buf = NULL;
        if (chat) {
            size_t l = strlen(prompt) + 128;
            buf = xcalloc(l, 1);
            snprintf(buf, l, "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", prompt);
        }
        n = encode(&tk, buf ? buf : prompt, ids, ctx);
        free(buf);
    }
    if (n <= 0) die(2, "empty prompt");
    if (!print_ids) pool_start();
    if (print_ids) {
        for (int i = 0; i < n; i++) printf(i ? " %d" : "%d", ids[i]);
        printf("\n");
        return 0;
    }
    if (n + steps > ctx) steps = ctx - n;
    if (!quiet) {
        fprintf(stderr, "lilbit: %d layers, dim %d, %.2f GB file, %d threads, %s kernel, prompt %d tokens:", m.nl,
                m.dim, m.file_bytes / 1e9, g_threads,
#ifdef LB_F16
                g_exact ? "float32" : "float16",
#else
                "float32",
#endif
                n);
        for (int i = 0; i < n && i < 64; i++) fprintf(stderr, " %d", ids[i]);
        fprintf(stderr, "\n");
    }
    FILE *df = dump ? fopen(dump, "wb") : NULL;
    if (dump && !df) die(2, "cannot write --dump-logits file");

    double tp = now_s();
    float *logits = NULL;
    for (int i = 0; i < n; i++) {
        logits = forward(&m, &s, ids[i], i, df || i == n - 1);
        if (df) fwrite(logits, 4, m.vocab, df);
    }
    double t_prompt = now_s() - tp;
    if (df) fclose(df);
    if (!quiet && !ids_arg) fwrite(prompt, 1, strlen(prompt), stdout);
    fflush(stdout);

    pi_t *buf = xcalloc(m.vocab, sizeof(pi_t));
    double tg = now_s();
    int made = 0, pos = n;
    for (int k = 0; k < steps; k++) {
        int next = sample(logits, m.vocab, temp, topp, buf);
        if (next == m.eos || (next < tk.n && tk.special[next] && next != ids[0])) break;
        if (next < tk.n) fwrite(tk.tok[next], 1, tk.len[next], stdout);
        else printf("<%d>", next);
        fflush(stdout);
        made++;
        if (pos >= ctx) break;
        logits = forward(&m, &s, next, pos++, 1);
    }
    double t_gen = now_s() - tg;
    pool_stop();
    printf("\n");
    fflush(stdout);
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    double rss_gb = ru.ru_maxrss / 1e9;
#else
    double rss_gb = ru.ru_maxrss / 1e6;
#endif
    if (!quiet)
        fprintf(stderr,
                "lilbit: load %.2f s | prompt %d tok in %.2f s (%.1f tok/s) | generated %d tok in %.2f s (%.1f tok/s) | "
                "peak memory %.2f GB\n",
                t_load, n, t_prompt, n / t_prompt, made, t_gen, made > 0 ? made / t_gen : 0.0, rss_gb);
    return 0;
}
