// FP16/BF16 inference and BF16 training kernels. NVRTC provides the vector types and
// builtins, so compiling these kernels does not require the SDK headers.
using U16 = unsigned short;

__device__ __forceinline__ float unpack(U16 x) {
#ifdef ASH_BF16
    return __uint_as_float(unsigned(x) << 16);
#else
    float a;
    asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"(x));
    return a;
#endif
}

__device__ __forceinline__ U16 pack(float x) {
    U16 a;
#ifdef ASH_BF16
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(a) : "f"(x));
#else
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(a) : "f"(x));
#endif
    return a;
}

template <bool Add, bool Keep>
__device__ __forceinline__ float4 read4(
    int pos, const float4* residual, const ushort4* update, float4* state
) {
    float4 a = residual[pos];
    if (Add) {
        const ushort4 b = update[pos];
        a.x += unpack(b.x);
        a.y += unpack(b.y);
        a.z += unpack(b.z);
        a.w += unpack(b.w);
    }
    if (Keep) state[pos] = a;
    return a;
}

__device__ __forceinline__ float square_sum(float4 a) {
    return fmaf(a.w, a.w, fmaf(a.z, a.z, fmaf(a.y, a.y, a.x * a.x)));
}

__device__ __forceinline__ void store4(float4* out, float4 a, float4 w, float scale) {
    *out = make_float4(a.x * scale * w.x, a.y * scale * w.y,
                       a.z * scale * w.z, a.w * scale * w.w);
}

__device__ __forceinline__ void store4(ushort4* out, float4 a, float4 w, float scale) {
    *out = make_ushort4(pack(a.x * scale * w.x), pack(a.y * scale * w.y),
                        pack(a.z * scale * w.z), pack(a.w * scale * w.w));
}

// One warp owns the 48 float4s of a 192-wide row. Reduce the first 32 and
// last 16 separately to retain the FP32 order of PyTorch's vectorized RMSNorm.
// Only the input to the next linear layer is narrowed. State stays FP32.
template <bool Add, bool Keep, class Out>
__device__ __forceinline__ void normalize(
    const float4* residual, const ushort4* update, const float4* weight,
    float4* state, Out* normalized, int rows, float eps, float* inverse = nullptr
) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = id >> 5;
    const int lane = id & 31;
    if (row >= rows) return;
    const int base = row * 48 + lane;
    const float4 a = read4<Add, Keep>(base, residual, update, state);
    float4 b = make_float4(0, 0, 0, 0);
    if (lane < 16) b = read4<Add, Keep>(base + 32, residual, update, state);
    float lo = square_sum(a);
    float hi = square_sum(b);
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        lo += __shfl_xor_sync(0xffffffff, lo, d);
        hi += __shfl_xor_sync(0xffffffff, hi, d);
    }
    const float inv = rsqrtf(__fdiv_rn(lo + hi, 192.0f) + eps);
    if (inverse && lane == 0) inverse[row] = inv;
    store4(normalized + base, a, weight[lane], inv);
    if (lane < 16) store4(normalized + base + 32, b, weight[lane + 32], inv);
}

extern "C" __global__ void first_norm(
    const float4* __restrict__ residual, const float4* __restrict__ weight,
    ushort4* __restrict__ normalized, int rows, double eps
) {
    normalize<false, false>(residual, nullptr, weight, nullptr, normalized, rows, float(eps));
}

// The stack can pass residual == state and update == normalized. Each lane
// owns its vectors, and normalize reads both before replacing either one.
extern "C" __global__ void add_norm(
    const float4* residual, const ushort4* update,
    const float4* __restrict__ weight, float4* state,
    ushort4* normalized, int rows, double eps
) {
    normalize<true, true>(residual, update, weight, state, normalized, rows, float(eps));
}

extern "C" __global__ void last_norm(
    const float4* __restrict__ residual, const ushort4* __restrict__ update,
    const float4* __restrict__ weight, float4* __restrict__ normalized, int rows, double eps
) {
    normalize<true, false>(residual, update, weight, nullptr, normalized, rows, float(eps));
}

__device__ __forceinline__ U16 silu(U16 gate) {
    const float x = unpack(gate);
    // The separate SiLU operation rounds once before the product.
    return pack(x / (1.0f + expf(-x)));
}

__device__ __forceinline__ unsigned gated_pair(U16 a, U16 b, U16 x, U16 y) {
#ifdef ASH_BF16
    const auto pa = pack(unpack(silu(a)) * unpack(x));
    const auto pb = pack(unpack(silu(b)) * unpack(y));
    return unsigned(pa) | (unsigned(pb) << 16);
#else
    const unsigned gates = unsigned(silu(a)) | (unsigned(silu(b)) << 16);
    const unsigned up = unsigned(x) | (unsigned(y) << 16);
    unsigned result;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(result) : "r"(gates), "r"(up));
    return result;
#endif
}

// A private up projection can be overwritten after its last read.
extern "C" __global__ void silu_mul(
    const U16* __restrict__ gate, const U16* up, U16* output, int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n / 4) {
        const ushort4 g = reinterpret_cast<const ushort4*>(gate)[i];
        const ushort4 u = reinterpret_cast<const ushort4*>(up)[i];
        const unsigned lo = gated_pair(g.x, g.y, u.x, u.y);
        const unsigned hi = gated_pair(g.z, g.w, u.z, u.w);
        reinterpret_cast<ushort4*>(output)[i] =
            make_ushort4(U16(lo), U16(lo >> 16), U16(hi), U16(hi >> 16));
    } else if (i == n / 4) {
        for (int j = 4 * i; j < n; ++j) output[j] = pack(unpack(silu(gate[j])) * unpack(up[j]));
    }
}

// Read only the projected rows in the plan. Each group of 16 lanes writes
// three float4s per lane. Offsets refer to the checked 174-token schema, or
// its 110-token variant with the 64 choice slots omitted.
extern "C" __global__ void gather_tokens(
    const ushort4* global, const ushort4* tiles, const ushort4* bonds, const ushort4* shop,
    const ushort4* units, const ushort4* choices, const ushort4* mates, const ushort4* waves,
    const float4* types, const float4* tile_pos, const long long* indices, float4* state,
    int width, int stride, int nchoices
) {
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    if (col >= width) return;
    const int n = blockIdx.y;
    const long long token = indices[n * stride + col];
    // _compact_sequence pads with a copy of the global token. Never use
    // unchecked external indices for pointer arithmetic.
    const int k = (token >= 0 && token < 110 + nchoices) ? int(token) : 0;
    const ushort4* src;
    int kind;
    if (k == 0) {
        src = global + 48 * n;
        kind = 0;
    } else if (k < 37) {
        src = tiles + 48 * (n * 36 + k - 1);
        kind = 1;
    } else if (k < 63) {
        src = bonds + 48 * (n * 26 + k - 37);
        kind = 2;
    } else if (k < 68) {
        src = shop + 48 * (n * 5 + k - 63);
        kind = 3;
    } else if (k < 91) {
        src = units + 48 * (n * 23 + k - 68);
        kind = 4;
    } else if (k < 91 + nchoices) {
        src = choices + 48 * (n * 64 + k - 91);
        kind = 5;
    } else if (k < 94 + nchoices) {
        src = mates + 48 * (n * 3 + k - 91 - nchoices);
        kind = 6;
    } else {
        src = waves + 48 * (n * 16 + k - 94 - nchoices);
        kind = 7;
    }
    #pragma unroll
    for (int i = threadIdx.x % 16; i < 48; i += 16) {
        const ushort4 p = src[i];
        float4 x = make_float4(unpack(p.x), unpack(p.y), unpack(p.z), unpack(p.w));
        // Preserve FP32 addition order before the first RMSNorm.
        if (kind == 1) {
            const float4 pos = tile_pos[(k - 1) * 48 + i];
            x.x += pos.x;
            x.y += pos.y;
            x.z += pos.z;
            x.w += pos.w;
        }
        const float4 t = types[kind * 48 + i];
        state[(n * width + col) * 48 + i] = make_float4(
            x.x + t.x, x.y + t.y, x.z + t.z, x.w + t.w);
    }
}

#ifdef ASH_BF16
// Retain the inverse RMS for the matching PyTorch backward operation.
// Both the skip connection and its gradient stay in FP32.
extern "C" __global__ void training_norm(
    const float4* residual, const ushort4* update, const float4* weight,
    float4* state, ushort4* normalized, int rows, double eps, float* inverse
) {
    normalize<true, true>(residual, update, weight, state, normalized, rows, float(eps), inverse);
}

extern "C" __global__ void merge_grads(
    const ushort4* gate, const ushort4* up, float4* result, int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n / 4) return;
    const ushort4 a = gate[i], b = up[i];
    result[i] = make_float4(unpack(a.x) + unpack(b.x), unpack(a.y) + unpack(b.y),
                            unpack(a.z) + unpack(b.z), unpack(a.w) + unpack(b.w));
}

extern "C" __global__ void residual_grads(
    const float4* dx, const float4* skip, float4* state, ushort4* update, int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n / 4) return;
    const float4 a = dx[i], b = skip[i];
    const float4 d = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    state[i] = d;
    update[i] = make_ushort4(pack(d.x), pack(d.y), pack(d.z), pack(d.w));
}

__device__ __forceinline__ void gated_grads(
    U16 gate, U16 up, U16 dout, U16& dgate, U16& dup
) {
    // Preserve the intermediate BF16 roundings of silu(gate) * up.
    const float x = unpack(gate), d = unpack(dout);
    const float denom = 1.0f + expf(-x);
    const float sig = 1.0f / denom;
    const float dsilu = unpack(pack(d * unpack(up)));
    dgate = pack((dsilu * sig) * fmaf(x, 1.0f - sig, 1.0f));
    dup = pack(unpack(pack(x / denom)) * d);
}

extern "C" __global__ void silu_mul_backward(
    const ushort4* gate, const ushort4* up, const ushort4* grad,
    ushort4* dgate, ushort4* dup, int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n / 4) return;
    const ushort4 g = gate[i], u = up[i], d = grad[i];
    ushort4 a, b;
    gated_grads(g.x, u.x, d.x, a.x, b.x);
    gated_grads(g.y, u.y, d.y, a.y, b.y);
    gated_grads(g.z, u.z, d.z, a.z, b.z);
    gated_grads(g.w, u.w, d.w, a.w, b.w);
    dgate[i] = a;
    dup[i] = b;
}
#endif
