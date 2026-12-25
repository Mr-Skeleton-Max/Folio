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
constexpr int L = 8192, C = 256, N = C * L;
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
    ~Desc() {
        aclDestroyTensor(p);
    }
};
void check(int rc, const char *name) {
    if (rc)
        throw std::runtime_error(std::string(name) + ":" + std::to_string(rc));
}
struct Op {
    aclrtStream s;
    void *work;
    aclScalar *one;
    Op(aclrtStream a, void *w) : s(a), work(w) {
        float unit = 1;
        one = aclCreateScalar(&unit, ACL_FLOAT);
    }
    ~Op() {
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
} // namespace
extern "C" int train_block(B *args, int count, int h, int flags, void *launch) {
    try {
        constexpr int arities[] = {6, 8, 23, 30, 23, 30, 23, 30, 10, 11, 7, 8, 9, 10};
        if (flags < 0 || flags > 13 || !launch || count != arities[flags] || (h != 704 && h != 576))
            return -1;
        std::array<B, 30> p{};
        std::copy(args, args + count, p.begin());
        auto s = c10_npu::getCurrentNPUStream().stream();
        at_npu::native::OpCommand cmd;
        cmd.Name("FolioTrainLayer")
            .SetCustomHandler([=]() mutable -> int {
                try {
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
