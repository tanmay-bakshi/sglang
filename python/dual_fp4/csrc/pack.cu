#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <tuple>

namespace {

struct Values {
  float value[8];
};

__device__ __forceinline__ float reciprocal(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ Values load_values(const __nv_bfloat16 *src) {
  const uint4 word = *reinterpret_cast<const uint4 *>(src);
  const uint32_t raw[4] = {word.x, word.y, word.z, word.w};
  Values result;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162 *>(&raw[i]);
    const float2 values = __bfloat1622float2(b);
    result.value[2 * i] = values.x;
    result.value[2 * i + 1] = values.y;
  }
  return result;
}

__device__ __forceinline__ float gelu_mul(float x, float up) {
  const float square_term = __fmul_rn(__fmul_rn(0.044715f, x), x);
  const float arg =
      __fmul_rn(0.7978845608028654f, __fmaf_rn(square_term, x, x));
  const float cdf = __fmul_rn(0.5f, 1.0f + tanhf(arg));
  return __bfloat162float(
      __float2bfloat16_rn(__fmul_rn(__fmul_rn(x, cdf), up)));
}

struct Encoded {
  uint32_t codes;
  uint8_t scale;
  float scale_value;
};

__device__ __forceinline__ Encoded encode(const Values &values, float inv,
                                          float inverse_of_inv) {
  float amax = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    amax = fmaxf(amax, fabsf(values.value[i]));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
  const __nv_fp8_e4m3 sf(__fmul_rn(inv, __fmul_rn(amax, reciprocal(6.0f))));
  const float scale_value = static_cast<float>(sf);
  const float multiplier =
      scale_value == 0.0f ? 0.0f : reciprocal(scale_value * inverse_of_inv);
  Values normalized;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    normalized.value[i] = values.value[i] * multiplier;
  }
  uint32_t codes;
  asm("{ .reg .b8 a,b,c,d;\n"
      "cvt.rn.satfinite.e2m1x2.f32 a,%2,%1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b,%4,%3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 c,%6,%5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 d,%8,%7;\n"
      "mov.b32 %0,{a,b,c,d}; }"
      : "=r"(codes)
      : "f"(normalized.value[0]), "f"(normalized.value[1]),
        "f"(normalized.value[2]), "f"(normalized.value[3]),
        "f"(normalized.value[4]), "f"(normalized.value[5]),
        "f"(normalized.value[6]), "f"(normalized.value[7]));
  return {codes, sf.__x, scale_value};
}

__device__ __forceinline__ Values remainder(const Values &x, const Encoded &q,
                                            float global) {
  // The reference magnitude decoder maps the negative-zero nibble to positive
  // zero.
  const uint32_t mag = q.codes & 0x77777777u;
  const uint32_t nonzero_signs = (mag << 1 | mag << 2 | mag << 3) & 0x88888888u;
  const uint32_t canonical = q.codes & (0x77777777u | nonzero_signs);
  uint32_t halves[4];
  asm("{ .reg .b8 a,b,c,d; mov.b32 {a,b,c,d},%4;\n"
      "cvt.rn.f16x2.e2m1x2 %0,a; cvt.rn.f16x2.e2m1x2 %1,b;\n"
      "cvt.rn.f16x2.e2m1x2 %2,c; cvt.rn.f16x2.e2m1x2 %3,d; }"
      : "=r"(halves[0]), "=r"(halves[1]), "=r"(halves[2]), "=r"(halves[3])
      : "r"(canonical));
  Values result;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __half22float2(*reinterpret_cast<__half2 *>(&halves[i]));
    result.value[2 * i] = __fsub_rn(
        x.value[2 * i], __fmul_rn(__fmul_rn(f.x, q.scale_value), global));
    result.value[2 * i + 1] = __fsub_rn(
        x.value[2 * i + 1], __fmul_rn(__fmul_rn(f.y, q.scale_value), global));
  }
  return result;
}

template <int K>
__device__ __forceinline__ int scale_offset(int row, int block) {
  return (row / 128) * (K / 64) * 512 + (block / 4) * 512 + (row % 32) * 16 +
         ((row % 128) / 32) * 4 + block % 4;
}

template <int K, int Threads, bool GeGLU>
__global__ void encode_pairs(const __nv_bfloat16 *input, const float *gptr,
                             const float *inverse_ptr, uint32_t *out,
                             uint8_t *scales, float *undo, int rows) {
  constexpr int vectors = K / 8;
  constexpr int fragments = (vectors + Threads - 1) / Threads;
  __shared__ float warp_peaks[Threads / 32];
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  if (row >= rows) {
    for (int block = t; block < K / 16; block += Threads) {
      scales[scale_offset<K>(2 * row, block)] = 0;
      scales[scale_offset<K>(2 * row + 1, block)] = 0;
    }
    return;
  }
  const float g = *gptr, inv = *inverse_ptr;
  const float inv_of_inv = reciprocal(inv);
  const __nv_bfloat16 *src = input + (size_t)row * K * (GeGLU ? 2 : 1);
  Values errors[fragments];
  float peak = 0;
#pragma unroll
  for (int frag = 0; frag < fragments; ++frag) {
    const int v = frag * Threads + t;
    Values x{};
    if (v < vectors) {
      x = load_values(src + v * 8);
      if constexpr (GeGLU) {
        const Values up = load_values(src + K + v * 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          x.value[i] = gelu_mul(x.value[i], up.value[i]);
        }
      }
    }
    const Encoded q = encode(x, inv, inv_of_inv);
    errors[frag] = remainder(x, q, g);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      peak = fmaxf(peak, fabsf(errors[frag].value[i]));
    }
    if (v < vectors) {
      out[(2 * row) * vectors + v] = q.codes;
      if ((v & 1) == 0)
        scales[scale_offset<K>(2 * row, v / 2)] = q.scale;
    }
  }
#pragma unroll
  for (int offset = 16; offset != 0; offset /= 2)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, offset));
  if ((t & 31) == 0)
    warp_peaks[t / 32] = peak;
  __syncthreads();
  peak = (t & 31) < Threads / 32 ? warp_peaks[t & 31] : 0.f;
#pragma unroll
  for (int offset = Threads / 64; offset != 0; offset /= 2)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, offset));
  peak = __shfl_sync(0xffffffff, peak, 0);
  float exponent = 0.f;
  if (peak > 0.f) {
    float ratio;
    asm("div.full.f32 %0, %1, %2;" : "=f"(ratio) : "f"(1536.f * g), "f"(peak));
    exponent = fminf(64.f, fmaxf(-64.f, floorf(log2f(ratio))));
  }
  const float boost = exp2f(exponent);
  if (t == 0)
    undo[row] = exp2f(-exponent);
#pragma unroll
  for (int frag = 0; frag < fragments; ++frag) {
    const int v = frag * Threads + t;
    Values boosted;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      boosted.value[i] =
          __bfloat162float(__float2bfloat16_rn(errors[frag].value[i] * boost));
    const Encoded q = encode(boosted, inv, inv_of_inv);
    if (v < vectors) {
      out[(2 * row + 1) * vectors + v] = q.codes;
      if ((v & 1) == 0)
        scales[scale_offset<K>(2 * row + 1, v / 2)] = q.scale;
    }
  }
}

template <int K, int Threads>
void launch(const at::Tensor &x, const at::Tensor &g, const at::Tensor &inv,
            at::Tensor &codes, at::Tensor &sf, at::Tensor &undo, bool geglu,
            cudaStream_t stream) {
  const auto a =
      reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr<at::BFloat16>());
  auto q = reinterpret_cast<uint32_t *>(codes.data_ptr<uint8_t>());
  auto s = reinterpret_cast<uint8_t *>(sf.data_ptr());
  const int blocks = sf.size(0) / 2;
  if (geglu) {
    encode_pairs<K, Threads, true><<<blocks, Threads, 0, stream>>>(
        a, g.data_ptr<float>(), inv.data_ptr<float>(), q, s,
        undo.data_ptr<float>(), x.size(0));
  } else {
    encode_pairs<K, Threads, false><<<blocks, Threads, 0, stream>>>(
        a, g.data_ptr<float>(), inv.data_ptr<float>(), q, s,
        undo.data_ptr<float>(), x.size(0));
  }
}

template <int K>
void dispatch(int threads, const at::Tensor &x, const at::Tensor &g,
              const at::Tensor &inv, at::Tensor &c, at::Tensor &s,
              at::Tensor &u, bool geglu, cudaStream_t stream) {
  switch (threads) {
  case 128:
    launch<K, 128>(x, g, inv, c, s, u, geglu, stream);
    break;
  case 256:
    launch<K, 256>(x, g, inv, c, s, u, geglu, stream);
    break;
  case 512:
    launch<K, 512>(x, g, inv, c, s, u, geglu, stream);
    break;
  default:
    TORCH_CHECK(false, "Unsupported pack CTA size");
  }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
native_pack(const at::Tensor &x, const at::Tensor &g, const at::Tensor &inv,
            bool geglu, int64_t threads) {
  TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kBFloat16 &&
                  x.is_contiguous() && x.is_cuda(),
              "Expected a contiguous CUDA BF16 matrix");
  TORCH_CHECK(g.device() == x.device() && inv.device() == x.device() &&
                  g.numel() == 1 && inv.numel() == 1,
              "Expected rank-local scalar scales");
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t rows = x.size(0), k = x.size(1) / (geglu ? 2 : 1);
  TORCH_CHECK((k == 5376 || k == 10752) && x.size(1) == k * (geglu ? 2 : 1),
              "Unsupported Gemma TP2 input width");
  const int64_t padded = ((2 * rows + 127) / 128) * 128;
  auto c = at::empty({2 * rows, k / 2}, x.options().dtype(at::kByte));
  auto s = at::empty({padded, k / 16}, x.options().dtype(at::kFloat8_e4m3fn));
  auto u = at::empty({rows}, x.options().dtype(at::kFloat));
  if (rows > 0) {
    const auto stream = at::cuda::getCurrentCUDAStream();
    if (k == 5376)
      dispatch<5376>(threads, x, g, inv, c, s, u, geglu, stream);
    else
      dispatch<10752>(threads, x, g, inv, c, s, u, geglu, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {c, s, u};
}

} // namespace

TORCH_LIBRARY(dual_fp4_cuda, m) {
  m.def("pack(Tensor x, Tensor g, Tensor inverse, bool geglu, int threads) -> "
        "(Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(dual_fp4_cuda, CUDA, m) { m.impl("pack", native_pack); }
