#include <aclnnop/aclnn_softplus.h>
#include <aclnnop/aclnn_logsoftmax.h>
#include <aclnnop/aclnn_permute.h>
#include <aclnnop/aclnn_exp.h>
#include <aclnnop/aclnn_silu.h>
#include <aclnnop/aclnn_silu_backward.h>
#include <aclnnop/aclnn_sigmoid.h>
#include <aclnnop/aclnn_sigmoid_backward.h>
#include <aclnnop/aclnn_reduce_sum.h>
#include <aclnnop/aclnn_addmm.h>
#include <aclnnop/aclnn_mul.h>
#include <aclnnop/aclnn_index_select.h>
#include <aclnnop/aclnn_softmax.h>
#include <aclnnop/aclnn_batch_matmul.h>
#include <aclnnop/aclnn_flash_attention_score.h>
#include <aclnnop/aclnn_flash_attention_score_grad.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <aclnnop/aclnn_mm.h>
#include <aclnnop/aclnn_rms_norm.h>
#include <aclnnop/aclnn_rms_norm_grad.h>
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_swi_glu.h>
#include <aclnnop/aclnn_swi_glu_grad.h>
#include <aclnnop/aclnn_cast.h>
#include <array>
#include <stdexcept>
#include <algorithm>
namespace {
// All offsets count BF16 elements, including 2*L elements for L float statistics.
// The trainable weights and returned parameter gradients are FP32.
// Descriptors borrow device storage. All kernels run in queue order on one stream.
using B = uint16_t *;
constexpr int C = 256;
struct Desc {
    aclTensor *p;
    Desc(const Desc &) = delete;
    Desc &operator=(const Desc &) = delete;
    Desc(void *addr, int64_t m, int64_t n, bool tr = false, aclDataType dt = ACL_BF16) {
        int i = m == 0;
        int64_t dims[] = {m, n}, strides[] = {tr ? 1 : n, tr ? m : 1},
                store[] = {tr ? n : m, tr ? m : n};
        p = aclCreateTensor(dims + i, 2 - i, dt, strides + i, 0, ACL_FORMAT_ND, store + i, 2 - i,
                            addr);
        if (!p)
            throw std::runtime_error("descriptor");
    }
    Desc(void *addr, std::initializer_list<int64_t> dims, aclDataType dt = ACL_BF16) {
        int64_t st[4] = {};
        int64_t stride = 1;
        for (int i = int(dims.size()) - 1; i >= 0; i--) {
            st[i] = stride;
            stride *= dims.begin()[i];
        }
        p = aclCreateTensor(dims.begin(), dims.size(), dt, st, 0, ACL_FORMAT_ND, dims.begin(),
                            dims.size(), addr);
        if (!p)
            throw std::runtime_error("shape");
    }
    Desc(float *addr, int g, int m, int n, bool tr) {
        int64_t dims[] = {g, m, n}, strides[] = {m * n, tr ? 1 : n, tr ? m : 1},
                store[] = {g, tr ? n : m, tr ? m : n};
        p = aclCreateTensor(dims, 3, ACL_FLOAT, strides, 0, ACL_FORMAT_ND, store, 3, addr);
        if (!p)
            throw std::runtime_error("batch descriptor");
    }
    ~Desc() {
        aclDestroyTensor(p);
    }
};
void check(int rc, const char *name) {
    if (rc)
        throw std::runtime_error(std::string(name) + ":" + std::to_string(rc));
}
template <int L> struct BlockOp {
    static constexpr int N = C * L;
    aclrtStream s;
    void *work;
    aclScalar *one;
    BlockOp(aclrtStream a, void *w) : s(a), work(w) {
        float unit = 1;
        one = aclCreateScalar(&unit, ACL_FLOAT);
    }
    ~BlockOp() {
        aclDestroyScalar(one);
    }
    template <typename A, typename F, typename... Args>
    void submit(const char *id, A setup, F fn, Args... args) {
        uint64_t bytes = 0;
        aclOpExecutor *e = nullptr;
        check(setup(args..., &bytes, &e), id);
        if (bytes > 128 * 1024 * 1024)
            throw std::runtime_error("scratch " + std::to_string(bytes));
        check(fn(work, bytes, e, s), id);
    }
    void mm(B a, B b, B y, int m, int k, int n, bool ta = false, bool tb = false) {
        Desc x(a, m, k, ta), w(b, k, n, tb), out(y, m, n);
        submit("mm", aclnnMmGetWorkspaceSize, aclnnMm, x.p, w.p, out.p, int8_t(0));
    }
    void add(B a, B b, B y) {
        Desc x(a, L, C), w(b, L, C), out(y, L, C);
        submit("add", aclnnAddGetWorkspaceSize, aclnnAdd, x.p, w.p, one, out.p);
    }
    void rms(B a, B w, B y, B r) {
        Desc x(a, L, C), g(w, 0, C), out(y, L, C), stat(r, L, 1, false, ACL_FLOAT);
        submit("rms", aclnnRmsNormGetWorkspaceSize, aclnnRmsNorm, x.p, g.p, 1.e-6, out.p, stat.p);
    }
    void drms(B dy, B a, B w, B dx, B dw, B r) {
        Desc d(dy, L, C), x(a, L, C), g(w, 0, C), out(dx, L, C), dg(dw, 0, C, false, ACL_FLOAT),
            stat(r, L, 1, false, ACL_FLOAT);
        submit("drms", aclnnRmsNormGradGetWorkspaceSize, aclnnRmsNormGrad, d.p, x.p, stat.p, g.p,
               out.p, dg.p);
    }
    void glu(B a, B y, int h) {
        Desc x(a, L, h * 2), out(y, L, h);
        submit("glu", aclnnSwiGluGetWorkspaceSize, aclnnSwiGlu, x.p, int64_t(-1), out.p);
    }
    void dglu(B dy, B a, B dx, int h) {
        Desc d(dy, L, h), x(a, L, h * 2), out(dx, L, h * 2);
        submit("dglu", aclnnSwiGluGradGetWorkspaceSize, aclnnSwiGluGrad, d.p, x.p, int64_t(-1),
               out.p);
    }
    void cast(B a, B b, int count, bool up = false) {
        Desc x(a, 0, count, false, up ? ACL_BF16 : ACL_FLOAT),
            out(b, 0, count, false, up ? ACL_FLOAT : ACL_BF16);
        submit("cast", aclnnCastGetWorkspaceSize, aclnnCast, x.p, up ? ACL_FLOAT : ACL_BF16, out.p);
    }
    void grad(B g, B x, B w, B dx, B dw, B buf, int k, int n) {
        mm(g, w, dx, L, n, k);
        mm(g, x, buf, n, L, k, true, false);
        cast(buf, dw, k * n, true);
    }
    void pre(B *p, bool back) {
        B x = p[0], w = p[1], r = w + 3 * C * C, g = r + 2 * L, y = g + C;
        if (!back) {
            cast(p[2], g, C);
            cast(p[3], w, 3 * C * C);
            rms(x, g, y, r);
            mm(y, w, p[4], L, C, 3 * C, false, true);
        } else {
            grad(p[2], y, w, p[6], p[5], p[6] + N, C, 3 * C);
            drms(p[6], x, g, p[3], p[4], r);
        }
    }
    void post(B *p, int h, bool back) {
        B a = p[0], x = p[1], w = x + N, d = w + C * C, b = d + C * h * 2, g = b + h * C, r = g + C,
          y = r + 2 * L, gate = y + N, act = gate + 2 * L * h;
        if (!back) {
            cast(p[3], w, C * C);
            cast(p[4], g, C);
            cast(p[5], d, C * h * 2);
            cast(p[6], b, h * C);
            mm(a, w, p[8], L, C, C, false, true);
            add(p[2], p[8], x);
            rms(x, g, y, r);
            mm(y, d, gate, L, C, 2 * h, false, true);
            glu(gate, act, h);
            mm(act, b, p[8], L, h, C, false, true);
            add(x, p[8], p[7]);
        } else {
            B tmp = p[9], da = tmp + 2 * C * h, dgate = da + L * h;
            grad(p[2], act, b, da, p[8], tmp, h, C);
            dglu(da, gate, dgate, h);
            grad(dgate, y, d, da, p[7], tmp, C, h * 2);
            drms(da, x, g, dgate, p[6], r);
            add(dgate, p[2], p[3]);
            grad(p[3], a, w, p[4], p[5], tmp, C, C);
        }
    }
    // The 32-wide branch writes the reduced content projection after 7
    // zero rows. The alignment branch produces query features and two gates.
    using Taps = uint32_t (*)(uint32_t, aclrtStream, void *, void *, void *, uint32_t, uint32_t);
    void front(B *p, bool align, bool back, Taps taps) {
        // Both paths save x, gamma, FP32 inverse RMS, normalized x and BF16
        // weights. Forward reads FP32 parameters, backward returns FP32 gradients.

        int size = align ? 96 : 32;
        B x = p[0], g = p[1], r = g + C, y = r + L * 2, w = y + N, extra = w + C * size;
        if (!back) {
            cast(p[2], g, C);
            cast(p[3], w, size * C);
            rms(x, g, y, r);
            if (align) {
                cast(p[4], extra, 2 * C);
                mm(y, w, p[7], L, C, 96, false, true);
                cast(p[7], p[5], L * 96, true);
                mm(y, extra, p[7], L, C, 2, false, true);
                cast(p[7], p[6], L * 2, true);
            } else {
                check(aclrtMemsetAsync(p[5], 448, 0, 448, s), "zero taps");
                mm(y, w, p[5] + 224, L, C, 32, false, true);
                check(taps(40, s, p[5], p[5], p[4], 128, 0), "taps");
            }
        } else {
            if (align) {
                B tmp = p[8], ds = tmp + N, dg = ds + N, buf = dg + N;
                cast(p[2], dg, 96 * L);
                grad(dg, y, w, tmp, p[6], buf, C, 96);
                cast(p[3], dg, 2 * L);
                grad(dg, y, extra, ds, p[7], buf, C, 2);
                add(tmp, ds, dg);
                drms(dg, x, g, p[4], p[5], r);
            } else {
                B tmp = p[6], dz = tmp + N;
                check(taps(40, s, p[2], p[2], dz, 128, 1), "dtaps");
                grad(dz + 224, y, w, tmp, p[5], dz + 224 + L * 32, C, 32);
                drms(tmp, x, g, p[3], p[4], r);
            }
        }
    }

    // Pointers 0..13 are shared by the layer forward and backward.
    using Pack = uint32_t (*)(uint32_t, aclrtStream, void *, void *, void *, void *, void *, void *,
                              void *, void *, uint32_t, uint32_t);
    void bmm(float *a, float *b, float *out, int g, int m, int k, int n, bool ta = false,
             bool tb = false) {
        Desc x(a, g, m, k, ta), y(b, g, k, n, tb), z(out, g, m, n, false);
        submit("bmm", aclnnBatchMatMulGetWorkspaceSize, aclnnBatchMatMul, x.p, y.p, z.p, int8_t(0));
    }
    // Tape layout in FP32 head elements: Q, double-width K and V, local
    // probabilities, page probabilities, unrounded Y. The output gradient
    // of the direct head is included in both page values and normalization.
    void reader(B *p, bool back, const Pack *fn, int tile = 0) {
        auto a = p[0], k = p[1], v = p[2], meta = p[3], par = p[4], geom = p[5];
        float *q = (float *)p[6], *keys = q + N, *vals = keys + 2 * N, *hot = vals + 2 * N,
              *cold = hot + 2 * N, *y = cold + N / 4;
        float *tmp = (float *)p[7];
        if (!back) {
            auto out = p[8], head = p[9];
            float *pair = tmp, *logits = pair + 4 * N, *w = tmp, *z = logits;
            check(fn[0](40, s, a, k, v, q, keys, vals, a, a, L, tile), "pack");
            bmm(q, keys, pair, 1024, 64, 32, 128, false, true);
            check(fn[1](40, s, pair, geom, logits, a, a, a, a, a, 512, 0), "score");
            check(fn[2](40, s, a, k, meta, par, logits, a, a, a, L, tile), "qk");
            Desc src(logits, {512, 64, 144}, ACL_FLOAT), dst(w, {512, 64, 144}, ACL_FLOAT);
            submit("softmax", aclnnSoftmaxGetWorkspaceSize, aclnnSoftmax, src.p, int64_t(-1),
                   dst.p);
            check(fn[3](40, s, w, hot, a, a, a, a, a, a, L, 0), "split");
            bmm(hot, vals, z, 512, 64, 128, 64);
            check(fn[4](40, s, v, meta, w, z, y, head, out, cold, L, tile), "pool");
        } else {
            auto head = p[8], dy = p[9], dh = p[10], result = p[11], remote = p[12];
            float *gy = tmp, *g = tmp + N, *delta = g + N, *dw = delta + 4 * L, *dv = dw + 2 * N,
                  *ds = dv + 2 * N;
            float *dq = gy, *dk = dw;
            check(fn[0](40, s, dy, dh, y, head, gy, g, delta, a, L, 0), "prep");
            bmm(gy, vals, dw, 512, 64, 64, 128, false, true);
            bmm(hot, gy, dv, 512, 128, 64, 64, true);
            check(fn[1](40, s, hot, dw, delta, geom, ds, a, a, a, L, 0), "ds");
            bmm(ds, keys, dq, 1024, 64, 128, 32);
            bmm(ds, q, dk, 1024, 128, 64, 32, true);
            check(fn[2](40, s, a, k, v, meta, par, cold, g, remote, L, tile), "far");
            check(fn[3](40, s, dq, dk, dv, remote, result, a, a, a, L, tile), "merge");
        }
    }

    using F = float *;
    void gather(F x, B ids, F y) {
        Desc a(x, {L, 96}, ACL_FLOAT), b(ids, {L}, ACL_INT64), c(y, {L, 96}, ACL_FLOAT);
        submit("permute", aclnnIndexSelectGetWorkspaceSize, aclnnIndexSelect, a.p, int64_t(0), b.p,
               c.p);
    }
    void project(F x, F w, F y, int m, int k, int n, bool ta = false, bool tb = false,
                 F bias = nullptr) {
        Desc a((void *)x, m, k, ta, ACL_FLOAT), b((void *)w, k, n, tb, ACL_FLOAT),
            out((void *)y, m, n, false, ACL_FLOAT);
        if (!bias)
            submit("mm32", aclnnMmGetWorkspaceSize, aclnnMm, a.p, b.p, out.p, int8_t(0));
        else {
            Desc c(bias, {n}, ACL_FLOAT);
            submit("judge", aclnnAddmmGetWorkspaceSize, aclnnAddmm, c.p, a.p, b.p, one, one, out.p,
                   int8_t(0));
        }
    }
    void binary(F x, F z, F y, int n, bool multiply = false) {
        Desc a(x, {n}, ACL_FLOAT), b(z, {n}, ACL_FLOAT), c(y, {n}, ACL_FLOAT);
        if (multiply)
            submit("product", aclnnMulGetWorkspaceSize, aclnnMul, a.p, b.p, c.p);
        else
            submit("plus", aclnnAddGetWorkspaceSize, aclnnAdd, a.p, b.p, one, c.p);
    }
    void sum(F x, F y, int cols) {
        int64_t zero = 0;
        auto dim = aclCreateIntArray(&zero, 1);
        Desc a(x, {L, cols}, ACL_FLOAT), b(y, {cols}, ACL_FLOAT);
        submit("reduce", aclnnReduceSumGetWorkspaceSize, aclnnReduceSum, a.p, dim, false, ACL_FLOAT,
               b.p);
        aclDestroyIntArray(dim);
    }
    // Forward saves 1,087 floats per token. The adjoint uses 1,762
    // temporary floats per token. The scan owns [384,800) in this arena.
    // Keep the incoming 4x4 matrix outside the Gram output region.
    void state(B *p, bool back, const Pack *fn) {
        auto raw = (F)p[0], rate = (F)p[1], same = (F)p[2], w = (F)p[5], b = (F)p[6], v0 = (F)p[7],
             c = (F)p[8], params = (F)p[9];
        F x = (F)p[10], mem = x + 96 * L, d = mem + 384 * L, norm = d + 384 * L, z = norm + 4 * L,
          avg = z + 24 * L;
        F h = avg + L, act = h + 48 * L, write = act + 48 * L, trace = write + L, y = (F)p[12],
          len = trace + 96 * L;
        F scratch = (F)p[11], packed = scratch + 384 * L;
        auto scan = [&](F a, F weights, F out, int heads) {
            check(fn[0](40, s, a, weights, same, packed, x, x, x, x, heads, back ? 2 : 0), "local");
            check(fn[0](40, s, packed, weights, same, out, x, x, x, x, heads, back ? 3 : 1),
                  "carry");
        };
        auto unit = [&](F a, F out, F src, F dest, F r, int n) {
            check(fn[1](40, s, a, out, src, dest, r, x, x, x, n, back ? 3 : 2), "unit");
        };
        Desc pre(h, {L, 48}, ACL_FLOAT), hidden(act, {L, 48}, ACL_FLOAT),
            gate(write, {L}, ACL_FLOAT);
        if (!back) {
            gather(raw, p[3], x);
            scan(x, rate, scratch, 4);
            check(fn[2](40, s, scratch, same, mem, x, x, x, x, x, 4, 0), "link");
            unit(mem, d, x, x, norm, 4 * L);
            F a = scratch, gram = a + 8 * L, out = gram + 16 * L, logit = out + L;
            check(fn[3](40, s, x, mem, d, a, x, x, x, x, L, 2), "stats");
            bmm(d, d, gram, L, 4, 96, 4, false, true);
            check(fn[4](40, s, a, gram, z, avg, x, x, x, x, L, 0), "features");
            project(z, w, h, L, 24, 48, false, true, b);
            submit("activation", aclnnSiluGetWorkspaceSize, aclnnSilu, pre.p, hidden.p);
            project(act, v0, out, L, 48, 1, false, true, c);
            check(fn[5](40, s, avg, out, params, logit, x, x, x, x, L, 0), "logit");
            Desc logits(logit, {L}, ACL_FLOAT);
            submit("gate", aclnnSigmoidGetWorkspaceSize, aclnnSigmoid, logits.p, gate.p);
            scan(x, write, scratch, 1);
            check(fn[2](40, s, scratch, same, trace, x, x, x, x, x, 1, 0), "link");
            gather(trace, p[4], packed);
            unit(packed, y, x, x, len, L);
        } else {
            F dy = (F)p[13], dx = (F)p[14], dr = (F)p[15], dw = (F)p[16], db = (F)p[17],
              dv0 = (F)p[18], dc = (F)p[19], dp = (F)p[20];
            F tmp = scratch + 1568 * L, tx = tmp + 96 * L, da = tx + 96 * L, dg = da + L;
            unit(x, y, dy, scratch, len, L);
            gather(scratch, p[3], tx);
            scan(tx, write, scratch, 1);
            check(fn[6](40, s, scratch, x, trace, write, tmp, da, x, x, 1, 0), "trace_grad");
            Desc upstream(da, {L}, ACL_FLOAT), dlog(dg, {L}, ACL_FLOAT);
            submit("sigmoid_grad", aclnnSigmoidBackwardGetWorkspaceSize, aclnnSigmoidBackward,
                   upstream.p, gate.p, dlog.p);
            sum(dg, dc, 1);
            binary(dg, avg, da, L, true);
            sum(da, dp, 1);
            project(dg, act, dv0, 1, L, 48, true);
            F dh = scratch, du = dh + 48 * L, dz = du + 48 * L, ds = dz + 24 * L,
              gram = scratch + 384 * L;
            project(dg, v0, du, L, 1, 48);
            Desc dact(du, {L, 48}, ACL_FLOAT), dpre(dh, {L, 48}, ACL_FLOAT);
            submit("silu_grad", aclnnSiluBackwardGetWorkspaceSize, aclnnSiluBackward, dact.p, pre.p,
                   dpre.p);
            sum(dh, db, 48);
            project(dh, z, dw, 48, L, 24, true);
            project(dh, w, dz, L, 48, 24);
            check(fn[4](40, s, ds, gram, dz, params, dg, x, x, x, L, 1), "split");
            F md = scratch + 416 * L, dd = md + 384 * L, dcross = dd + 384 * L;
            check(fn[3](40, s, x, mem, d, ds, tx, md, dd, x, L, 3), "stats_grad");
            check(fn[7](40, s, d, gram, scratch, x, x, x, x, x, L, 0), "gram_grad");
            binary(dd, scratch, scratch, 384 * L);
            unit(mem, d, scratch, dd, norm, 4 * L);
            binary(dd, md, scratch, 384 * L);
            // Keep both direct derivatives out of the prefix-scan scratch.
            binary(tmp, tx, dcross, 96 * L);
            scan(scratch, rate, dd, 4);
            check(fn[6](40, s, dd, x, mem, rate, scratch, dr, x, x, 4, 0), "rates_grad");
            binary(dcross, scratch, md, 96 * L);
            gather(md, p[4], dx);
        }
    }

    void stats_layout(F a, F b, bool reverse) {
        Desc x(a, {512, reverse ? 16 : 3, reverse ? 3 : 16}, ACL_FLOAT);
        Desc y(b, {512, reverse ? 3 : 16, reverse ? 16 : 3}, ACL_FLOAT);
        int64_t dims[] = {0, 2, 1};
        auto order = aclCreateIntArray(dims, 3);
        submit("axes", aclnnPermuteGetWorkspaceSize, aclnnPermute, x.p, order, y.p);
        aclDestroyIntArray(order);
    }
    void align(B *p, bool back, const Pack *fn) {
        F q = (F)p[0], bias = (F)p[1], x = (F)p[2], mem = (F)p[3], w = (F)p[4], taps = (F)p[5];
        F dir = (F)p[6], dn = dir + 96 * L, stats = dn + L, gates = stats + 3 * L,
          len = gates + 2 * L, padded = len + 2 * L;
        F y = (F)p[7], tmp = (F)p[8];
        auto filter = reinterpret_cast<Taps>(fn[3]);
        if (!back) {
            check(fn[0](40, s, q, dir, q, q, dn, q, q, q, L, 0), "query_norm");
            check(fn[1](40, s, x, mem, x, tmp, x, x, x, x, L, 0), "stats");
            stats_layout(tmp, stats, false);
            project(stats, w, tmp, L, 3, 2, false, true);
            binary(tmp, bias, tmp + 2 * L, L * 2);
            Desc logits(tmp + 2 * L, {L * 2}, ACL_FLOAT), gate(gates, {L * 2}, ACL_FLOAT);
            submit("exp", aclnnExpGetWorkspaceSize, aclnnExp, logits.p, gate.p);
            check(fn[2](40, s, x, dir, mem, gates, padded, q, q, q, L, 0), "pack");
            check(filter(40, s, padded, taps, tmp, 128, 128), "align_filter");
            check(fn[0](40, s, tmp, y, q, q, len, q, q, q, L * 2, 2), "key_norm");
        } else {
            F dy = (F)p[9], flip = (F)p[10], dq = (F)p[11], dg = (F)p[12], dx = (F)p[13],
              dm = (F)p[14], dw = (F)p[15], dt = (F)p[16];
            F dv = tmp + 192 * L + 23 * 192, da = dv + 192 * L, db = da + 96 * L;
            check(fn[0](40, s, y, y, dy, tmp, len, q, q, q, L * 2, 3), "dkey_norm");
            check(aclrtMemsetAsync(tmp + 192 * L, 23 * 192 * 4, 0, 23 * 192 * 4, s), "align_pad");
            check(filter(40, s, tmp, flip, dv, 128, 128), "filter_grad");
            check(reinterpret_cast<Taps>(fn[4])(40, s, padded, tmp, dt, 128, 128), "filter_dw");
            check(fn[2](40, s, x, dir, mem, gates, dv, da, db, dg, L, 1), "gate_grad");
            bmm(dg, stats, dw, 64, 2, 128, 3, true);
            project(dg, w, tmp, L, 2, 3);
            stats_layout(tmp, tmp + 3 * L, true);
            check(fn[1](40, s, x, mem, x, tmp + 3 * L, tmp + 6 * L, tmp + 102 * L, x, x, L, 1),
                  "dstats");
            binary(da, tmp + 6 * L, dx, 96 * L);
            binary(db, tmp + 102 * L, dm, 96 * L);
            Desc u(db, {L * 96}, ACL_FLOAT), v(tmp, {L * 96}, ACL_FLOAT);
            float scale = .12f;
            auto factor = aclCreateScalar(&scale, ACL_FLOAT);
            submit("query_grad", aclnnMulsGetWorkspaceSize, aclnnMuls, u.p, factor, v.p);
            aclDestroyScalar(factor);
            check(fn[0](40, s, dir, dir, tmp, dq, dn, q, q, q, L, 1), "dquery_norm");
        }
    }

    void scalar(B x, B y, float scale) {
        Desc in(x, L, C), out(y, L, C);
        auto factor = aclCreateScalar(&scale, ACL_FLOAT);
        submit("mix_scale", aclnnMulsGetWorkspaceSize, aclnnMuls, in.p, factor, out.p);
        aclDestroyScalar(factor);
    }
    void features(B *p, bool back, Pack unit) {
        // Two projections of the local features, with separate FP32 lengths.
        B local = p[0], phrase = p[1], a = p[2], b = p[3];
        B wa = p[4], wb = wa + 288 * C, la = wb + 96 * C, lb = la + 2 * 3 * L;
        B key = p[5], hist = p[6], tmp = p[7], buf = tmp + L * 288;
        if (!back) {
            cast(a, wa, 288 * C);
            cast(b, wb, 96 * C);
            mm(local, wa, tmp, L, C, 288, false, true);
            cast(tmp, buf, L * 288, true);
            check(unit(40, s, buf, key, key, key, la, key, key, key, 3 * L, 0), "local_norm");
            mm(phrase, wb, tmp, L, C, 96, false, true);
            cast(tmp, buf, L * 96, true);
            check(unit(40, s, buf, hist, hist, hist, lb, hist, hist, hist, L, 0), "phrase_norm");
        } else {
            check(unit(40, s, key, key, p[8], buf, la, key, key, key, 3 * L, 1), "local_norm_grad");
            cast(buf, tmp, L * 288);
            grad(tmp, local, wa, p[10], p[12], buf, C, 288);
            check(unit(40, s, hist, hist, p[9], buf, lb, key, key, key, L, 1), "phrase_norm_grad");
            cast(buf, tmp, L * 96);
            grad(tmp, phrase, wb, p[11], p[13], buf, C, 96);
        }
    }
    void inject(B *p, bool back, bool upper) {
        B phrase = p[0], mem = p[1], w = p[2], read = p[3], x = p[4], skip = p[5];
        B wa = p[6], wb = wa + C * C, m = wb + 96 * C;
        B tmp = p[7], a = tmp, b = a + N, c = b + N;
        if (!back) {
            cast(mem, m, L * 96);
            cast(w, wa, C * C);
            cast(read, wb, 96 * C);
            mm(phrase, wa, a, L, C, C, false, true);
            scalar(a, b, .04f);
            if (upper)
                scalar(x, a, .01f);
            add(upper ? a : x, b, c);
            mm(m, wb, a, L, 96, C, false, true);
            scalar(a, b, .25f);
            add(c, b, upper ? a : p[8]);
            if (upper)
                add(a, skip, p[8]);
        } else {
            B g = p[8];
            scalar(g, a, .04f);
            grad(a, phrase, wa, p[9], p[11], b, C, C);
            scalar(g, a, .25f);
            grad(a, m, wb, c, p[12], b, 96, C);
            cast(c, p[10], L * 96, true);
            if (upper)
                scalar(g, p[13], .01f);
        }
    }

    void lowrank(B *p, const Pack *fn, bool fixed) {
        constexpr int rows = L * 64;
        auto dots = p[0], prior = p[1], par = p[2], ids = p[3], out = p[4], tape = p[5];
        F sims = (F)p[6], wide = sims + 3 * rows, gate = wide + 8 * rows, arg = gate + 24,
          prod = arg + rows;
        check(fn[0](40, s, dots, par, sims, wide, gate, arg, dots, dots, L, 0), "rank_pack");
        project(wide, gate, prod, rows, 8, 3, false, true);
        F plus = wide, mix = wide + 3 * rows;
        Desc src(prod, {L, 64, 3}, ACL_FLOAT), bias(prior, {L, 1, 3}, ACL_FLOAT),
            sum(plus, {L, 64, 3}, ACL_FLOAT), m(mix, {L, 64, 3}, ACL_FLOAT);
        submit("prior", aclnnAddGetWorkspaceSize, aclnnAdd, src.p, bias.p, one, sum.p);
        submit("mix", aclnnSoftmaxGetWorkspaceSize, aclnnSoftmax, sum.p, int64_t(-1), m.p);
        binary(sims, mix, prod, 3 * rows, true);
        F loc = wide + 6 * rows, base = loc + rows, logits = sims, logp = sims + rows, prob = prod,
          sig = prod + rows;
        Desc z(loc, {L, 64}, ACL_FLOAT);
        int64_t index = 2;
        auto dim = aclCreateIntArray(&index, 1);
        submit("locations", aclnnReduceSumGetWorkspaceSize, aclnnReduceSum, src.p, dim, false,
               ACL_FLOAT, z.p);
        aclDestroyIntArray(dim);
        float upper = 20;
        auto threshold = aclCreateScalar(&upper, ACL_FLOAT);
        Desc x(arg, {L, 64}, ACL_FLOAT), sp(base, {L, 64}, ACL_FLOAT);
        submit("softplus", aclnnSoftplusGetWorkspaceSize, aclnnSoftplus, x.p, one, threshold, sp.p);
        aclDestroyScalar(threshold);
        check(fn[1](40, s, ids, loc, base, logits, dots, dots, dots, dots, L, 0), "score_mask");
        Desc scores(logits, {L, 64}, ACL_FLOAT), lh(logp, {L, 64}, ACL_FLOAT);
        submit("confidence", aclnnLogSoftmaxGetWorkspaceSize, aclnnLogSoftmax, scores.p,
               int64_t(-1), lh.p);
        check(fn[2](40, s, dots, ids, loc, logp, out, dots, dots, dots, L, fixed), "choose");
        Desc hp(prob, {L, 64}, ACL_FLOAT), sa(sig, {L, 64}, ACL_FLOAT);
        submit("probs", aclnnExpGetWorkspaceSize, aclnnExp, lh.p, hp.p);
        submit("slope", aclnnSigmoidGetWorkspaceSize, aclnnSigmoid, x.p, sa.p);
        check(fn[3](40, s, mix, loc, prob, sig, tape, dots, dots, dots, L, 0), "score_tape");
    }

    void layer(B *p, int h, int mode, bool back, Pack pack) {
        // 0 x,1 pre_buf,2 raw,3 gamma,4 cs,5 coeff,6 mask,7 q,8 k,9 v,10 out,11 max,12 sum,13
        // post_buf forward:14 norm,15 qkv,16 wo,17 g,18 gate,19 down,20 y,21 tmp backward:14 dy,15
        // dx,16 dnorm,17 dwqkv,18 dwo,19 dg,20 dgate,21 ddown, 22 residual,23 da,24 dq,25 dk,26
        // dv,27 draw+partial,28 temp
        bool window = mode == 1, full = mode == 3;
        int b = window ? 16 : 1, u = L / b, n = window ? 576 : L;
        // Ledger keeps its exact expiry mask. Include a 512-column scheduling halo
        // during forward to preserve the reduction order. No future token is unmasked.
        // Backward can skip all future tiles with the same saved softmax statistics.
        int sparse = full ? 3 : window ? 1 : 0;
        if (!back) {
            B a[] = {p[0], p[1], p[14], p[15], p[2]};
            pre(a, false);
            check(pack(40, s, p[2], p[3], p[4], p[5], p[7], p[8], p[9], p[2], window ? 1 : 2, 0),
                  "pack");
        } else {
            B a[] = {p[10], p[13], p[14], p[22], p[23], p[18], p[19], p[20], p[21], p[28]};
            post(a, h, true);
        }
        Desc q(p[7], {b, u, C}), k(p[8], {b, n, C}), v(p[9], {b, n, C}), out(p[10], {b, u, C});
        Desc mask(p[6],
                  full ? std::initializer_list<int64_t>{2048, 2048}
                       : std::initializer_list<int64_t>{b, 1, u, n},
                  ACL_BOOL);
        Desc mx(p[11], {b, 4, u, 8}, ACL_FLOAT), den(p[12], {b, 4, u, 8}, ACL_FLOAT);
        char layout[] = "BSH";
        int64_t left = sparse ? 2147483647 : L, right = sparse ? 2147483647 : (back ? 0 : 512);
        if (!back) {
            submit("flash", aclnnFlashAttentionScoreGetWorkspaceSize, aclnnFlashAttentionScore, q.p,
                   k.p, v.p, nullptr, nullptr, nullptr, mask.p, nullptr, .125, 1., left, right, 4,
                   layout, 1, sparse, mx.p, den.p, nullptr, out.p);
            B a[] = {p[10], p[13], p[0], p[16], p[17], p[18], p[19], p[20], p[21]};
            post(a, h, false);
        } else {
            Desc dy(p[23], {b, u, C}), dq(p[24], {b, u, C}), dk(p[25], {b, n, C}),
                dv(p[26], {b, n, C});
            submit("flash_grad", aclnnFlashAttentionScoreGradGetWorkspaceSize,
                   aclnnFlashAttentionScoreGrad, q.p, k.p, v.p, dy.p, nullptr, nullptr, nullptr,
                   mask.p, mx.p, den.p, nullptr, out.p, nullptr, .125, 1., left, right, 4, layout,
                   1, sparse, dq.p, dk.p, dv.p, nullptr);
            check(
                pack(40, s, p[2], p[3], p[4], p[5], p[24], p[25], p[26], p[27], window ? 1 : 2, 1),
                "pack_grad");
            B a[] = {p[0], p[1], p[27], p[15], p[16], p[17], p[28]};
            pre(a, true);
            add(p[15], p[22], p[23]);
        }
    }
};
using Op = BlockOp<8192>;
} // namespace
extern "C" int train_block(B *args, int count, int h, int flags, void *launch) {
    try {
        constexpr int arities[] = {6, 8, 23, 30, 23, 30, 23, 30, 10, 11, 7, 8, 9, 10};
        const bool wide = flags >= 16;
        if (wide) {
            flags -= 16;
            if (flags != 0 && flags != 1 && flags != 8 && flags != 9 && flags != 12 && flags != 13)
                return -1;
        }
        if (flags < 0 || flags > 13 || !launch || count != arities[flags] || (h != 704 && h != 576))
            return -1;
        std::array<B, 30> p{};
        std::copy(args, args + count, p.begin());
        auto s = c10_npu::getCurrentNPUStream().stream();
        at_npu::native::OpCommand cmd;
        cmd.Name("FolioTrainLayer")
            .SetCustomHandler([=]() mutable -> int {
                try {
                    if (wide) {
                        BlockOp<32768> op(s, p[count - 1]);
                        if (flags < 2)
                            op.pre(p.data(), flags & 1);
                        else if (flags < 10)
                            op.post(p.data(), h, flags & 1);
                        else
                            op.front(p.data(), true, flags & 1, nullptr);
                        return 0;
                    }
                    Op op(s, p[count - 1]);
                    if (flags < 2)
                        op.pre(p.data(), flags & 1);
                    else if (flags >= 10)
                        op.front(p.data(), flags >= 12, flags & 1,
                                 reinterpret_cast<Op::Taps>(launch));
                    else if (flags >= 8)
                        op.post(p.data(), h, flags & 1);
                    else
                        op.layer(p.data(), h, flags / 2, flags & 1,
                                 reinterpret_cast<Op::Pack>(launch));
                    return 0;
                } catch (const std::exception &e) {
                    fprintf(stderr, "FolioTrainLayer %s\n", e.what());
                    return 1;
                }
            })
            .Run();
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "train_block %s\n", e.what());
        return 1;
    }
}
// A group holds device pointers only. The Python caller owns the buffers on
// the same stream. Copy the pointer arrays before OpCommand queues its work.
extern "C" int train_group(B *args, int count, int op, Op::Pack *kernels, int functions) {
    try {
        constexpr int inputs[] = {11, 14, 14, 22, 10, 18, 10, 15, 10, 15, 10, 15, 8, 8};
        constexpr int launches[] = {5, 4, 8, 8, 5, 5, 1, 1, 1, 1, 1, 1, 4, 4};
        int tile = op >= 14 ? (op - 12) / 2 : 0;
        if (tile > 4)
            return -1;
        if (tile)
            op &= 1;
        if (op < 0 || op > 13 || count != inputs[op] || functions != launches[op])
            return -1;
        std::array<B, 22> p{};
        std::array<Op::Pack, 8> fn{};
        std::copy(args, args + count, p.begin());
        std::copy(kernels, kernels + functions, fn.begin());
        auto s = c10_npu::getCurrentNPUStream().stream();
        at_npu::native::OpCommand cmd;
        cmd.Name("FolioTrainGroup")
            .SetCustomHandler([=]() mutable -> int {
                try {
                    Op run(s, p[count - 1]);
                    bool back = op & 1;
                    switch (op / 2) {
                    case 0:
                        run.reader(p.data(), back, fn.data(), tile);
                        break;
                    case 1:
                        run.state(p.data(), back, fn.data());
                        break;
                    case 2:
                        run.align(p.data(), back, fn.data());
                        break;
                    case 3:
                        run.features(p.data(), back, fn[0]);
                        break;
                    case 4:
                    case 5:
                        run.inject(p.data(), back, op >= 10);
                        break;
                    case 6:
                        run.lowrank(p.data(), fn.data(), back);
                        break;
                    }
                    return 0;
                } catch (const std::exception &e) {
                    fprintf(stderr, "FolioTrainGroup[%d] %s\n", op, e.what());
                    return 1;
                }
            })
            .Run();
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "train_group %s\n", e.what());
        return 1;
    }
}
