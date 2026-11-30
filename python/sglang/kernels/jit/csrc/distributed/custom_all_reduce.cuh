// Custom all-reduce kernels over the decoupled Communicator storage plane.
//
// Three algorithms are provided behind one entry point:
//   - 1shot_push: lamport-style push of local data to every peer's push
//     workspace, then a local polling reduce (best at small sizes).
//   - 1shot_pull: every rank reduces all peers' data (from the symmetric pull
//     workspaces, a CUDA-graph pointer table, or a multicast address).
//   - 2shot_pull: reduce-scatter fused with all-gather; each rank reduces its
//     shard in place so every workspace ends up holding the full result.
//
// Unlike the previous implementation, the kernels carry no storage or IPC
// logic: all pointers arrive via `CommunicatorObj` (owned by Python) and the
// per-call `AllReduceParams`.
#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>
#include <cuda_fp8.h>
#include <cmath>

#include <tvm/ffi/extra/stl.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <string>
#include <variant>

namespace {

using device::distributed::Counter, device::distributed::Semaphore;
using host::distributed::CommunicatorRef;

inline constexpr uint32_t kMaxWorldSize = device::distributed::kMaxWorldSize;

enum class PullMode {
  Graph,
  Eager,
  Multicast,  // also eager
};

template <typename T>
struct fp_trait {};

template <>
struct fp_trait<bf16_t> {
  using type = uint16_t;
  [[maybe_unused]]
  static constexpr uint16_t pos_zero = 0x0000u;
  [[maybe_unused]]
  static constexpr uint16_t neg_zero = 0x8000u;
};

template <>
struct fp_trait<fp16_t> {
  using type = uint16_t;
  [[maybe_unused]]
  static constexpr uint16_t pos_zero = 0x0000u;
  [[maybe_unused]]
  static constexpr uint16_t neg_zero = 0x8000u;
};

template <>
struct fp_trait<float> {
  using type = uint32_t;
  [[maybe_unused]]
  static constexpr uint32_t pos_zero = 0x00000000u;
  [[maybe_unused]]
  static constexpr uint32_t neg_zero = 0x80000000u;
};

template <typename DType>
SGL_DEVICE void clear_pos_zero(DType& val) {
  using Trait = fp_trait<DType>;
  const auto ptr = reinterpret_cast<typename Trait::type*>(&val);
  if (*ptr == Trait::pos_zero) *ptr = Trait::neg_zero;
}

template <typename DType>
SGL_DEVICE bool is_pos_zero(const DType& val) {
  using Trait = fp_trait<DType>;
  const auto ptr = reinterpret_cast<const typename Trait::type*>(&val);
  return *ptr == Trait::pos_zero;
}

template <typename DType>
SGL_DEVICE DType get_pos_zero() {
  using Trait = fp_trait<DType>;
  const auto value = Trait::pos_zero;
  return *reinterpret_cast<const DType*>(&value);
}

template <typename T2, size_t N, size_t M>
SGL_DEVICE auto reduce(device::AlignedVector<T2, N> (&vec)[M]) -> device::AlignedVector<T2, N> {
  fp32x2_t acc_vec[N];
#pragma unroll
  for (size_t i = 0; i < M; ++i) {
#pragma unroll
    for (size_t j = 0; j < N; ++j) {
      const auto [x, y] = device::cast<fp32x2_t>(vec[i][j]);
      auto& [acc_x, acc_y] = acc_vec[j];
      acc_x = i == 0 ? x : acc_x + x;
      acc_y = i == 0 ? y : acc_y + y;
    }
  }
  device::AlignedVector<T2, N> out_vec;
#pragma unroll
  for (size_t j = 0; j < N; ++j) {
    out_vec[j] = device::cast<T2>(acc_vec[j]);
  }
  return out_vec;
}

template <typename V>
SGL_DEVICE void ld_global_16B(V& x, const void* addr, int64_t vec_offset) {
  static_assert(alignof(V) == 16 && sizeof(V) == 16);
  addr = static_cast<const uint8_t*>(addr) + vec_offset * sizeof(V);
  uint4 val;
  asm volatile("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
               : "l"(addr));
  x = *reinterpret_cast<const V*>(&val);
}

template <typename V>
SGL_DEVICE void st_global_16B(const V& x, void* addr, int64_t vec_offset) {
  static_assert(alignof(V) == 16 && sizeof(V) == 16);
  const uint4 val = *reinterpret_cast<const uint4*>(&x);
  addr = static_cast<uint8_t*>(addr) + vec_offset * sizeof(V);
  asm volatile("st.global.v4.b32 [%4], {%0, %1, %2, %3};"
               :  //
               : "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w), "l"(addr));
}

template <typename V>
SGL_DEVICE void ld_relaxed_16B(V& x, const void* addr, int64_t vec_offset) {
  static_assert(alignof(V) == 16 && sizeof(V) == 16);
  addr = static_cast<const uint8_t*>(addr) + vec_offset * sizeof(V);
  uint4 val;
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
               : "l"(addr));
  x = *reinterpret_cast<const V*>(&val);
}

template <typename V>
SGL_DEVICE void st_relaxed_16B(const V& x, void* addr, int64_t vec_offset) {
  static_assert(alignof(V) == 16 && sizeof(V) == 16);
  const uint4 val = *reinterpret_cast<const uint4*>(&x);
  addr = static_cast<uint8_t*>(addr) + vec_offset * sizeof(V);
  asm volatile("st.relaxed.sys.global.v4.b32 [%4], {%0, %1, %2, %3};"
               :  //
               : "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w), "l"(addr));
}

template <typename V>
SGL_DEVICE void ld_multimem_16B(V& x, const void* mc_addr, int64_t vec_offset) {
#if SGL_ARCH_HOPPER_OR_GREATER
  static_assert(alignof(V) == 16 && sizeof(V) == 16);
  mc_addr = static_cast<const uint8_t*>(mc_addr) + vec_offset * 16;
  if constexpr (std::is_same_v<V, device::AlignedVector<fp32x2_t, 2>>) {
    float4 val;
    asm volatile("multimem.ld_reduce.weak.add.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(val.x), "=f"(val.y), "=f"(val.z), "=f"(val.w)
                 : "l"(mc_addr));
    x = *reinterpret_cast<const V*>(&val);
  } else {
    // Packed f16x2/bf16x2 results live in b32 registers ("=r"); .acc::f32 only
    // raises the accumulation precision, not the result register type — ptxas
    // rejects .f32 ("=f") destinations with "Arguments mismatch".
    uint4 val;
    if constexpr (std::is_same_v<V, device::AlignedVector<fp16x2_t, 4>>) {
      asm volatile("multimem.ld_reduce.weak.add.acc::f32.v4.f16x2 {%0, %1, %2, %3}, [%4];"
                   : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
                   : "l"(mc_addr));
    } else {
      static_assert(std::is_same_v<V, device::AlignedVector<bf16x2_t, 4>>);  // 4x bf16x2
      asm volatile("multimem.ld_reduce.weak.add.acc::f32.v4.bf16x2 {%0, %1, %2, %3}, [%4];"
                   : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
                   : "l"(mc_addr));
    }
    x = *reinterpret_cast<const V*>(&val);
  }
#else
  assert(false && "multimem load is only supported on Hopper or later architecture");
#endif
}

template <typename V>
SGL_DEVICE void st_multimem_16B(const V& x, void* mc_addr, int64_t vec_offset) {
#if SGL_ARCH_HOPPER_OR_GREATER
  static_assert(alignof(V) == 16 && sizeof(V) == 16);
  const auto val = *reinterpret_cast<const float4*>(&x);
  mc_addr = static_cast<uint8_t*>(mc_addr) + vec_offset * 16;
  asm volatile("multimem.st.weak.v4.f32 [%4], {%0, %1, %2, %3};"
               :
               : "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w), "l"(mc_addr));
#else
  assert(false && "multimem store is only supported on Hopper or later architecture");
#endif
}

template <uint32_t kWorldSize>
struct AllReduceParams {
  const void* __restrict__ input;
  void* __restrict__ output;
  uint32_t num_elements;
  uint32_t rank;
  void* const* __restrict__ graph_params;
  uint8_t* pull_workspaces[kWorldSize];    // must be symmetric memory
  uint8_t* push_workspaces[kWorldSize];    // must be symmetric memory
  Semaphore* pull_semaphores[kWorldSize];  // must be symmetric memory
  Counter* push_counter;
  uint8_t* pull_mc_workspace;  // must be a multicast address
  int64_t push_buffer_stride;  // per-buffer bytes; each rank holds 2 * world_size buffers
};

template <typename T, uint32_t kWorldSize, bool kUsePDL>
struct AllReducePushImpl {
 private:
  using T2 = packed_t<T>;
  /// NOTE: force 16B load/store to reduce register pressure
  static constexpr uint32_t kVecSize = 16 / sizeof(T2);
  static constexpr uint32_t kElemsPerVec = 16 / sizeof(T);
  using vec_t = device::AlignedVector<T2, kVecSize>;
  static_assert(kWorldSize <= kMaxWorldSize);

  static SGL_DEVICE bool sync_enter_push(const AllReduceParams<kWorldSize>& params) {
    device::PDLWaitPrimary<kUsePDL>();
    return (params.push_counter[blockIdx.x].get() % 2) != 0;
  }

  static SGL_DEVICE void sync_exit_push(const AllReduceParams<kWorldSize>& params) {
    device::PDLTriggerSecondary<kUsePDL>();
    __syncthreads();
    if (threadIdx.x == 0) {
      params.push_counter[blockIdx.x].inc(1);  // NOTE: u32 overflow is safe under mod 2
    }
  }

  static SGL_DEVICE void push_impl(uint32_t num_vecs, void* (&data)[kWorldSize], const void* src) {
    const auto num_threads = blockDim.x * gridDim.x;
    const auto global_tid = blockIdx.x * blockDim.x + threadIdx.x;
#pragma unroll
    for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
      vec_t vec;
      ld_global_16B(vec, src, vid);
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        clear_pos_zero(vec[j].x);
        clear_pos_zero(vec[j].y);
      }
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        st_relaxed_16B(vec, data[i], vid);
      }
    }
  }

  static SGL_DEVICE void poll_impl(uint32_t num_vecs, void* (&data)[kWorldSize], void* out) {
    // need polling to ensure data is ready
    const auto num_threads = blockDim.x * gridDim.x;
    const auto global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    // pos_zero-filled vec we write back after consuming each slot, so the
    // double-buffered phase comes back around with the "slot empty" marker
    // re-established.
    vec_t pos_zero_vec;
    {
      const auto z = get_pos_zero<T>();
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        pos_zero_vec[j].x = z;
        pos_zero_vec[j].y = z;
      }
    }
#pragma unroll
    for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
      vec_t vec[kWorldSize];
      do {
        bool has_zero = false;
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          ld_relaxed_16B(vec[i], data[i], vid);
        }
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
#pragma unroll
          for (uint32_t j = 0; j < kVecSize; ++j) {
            has_zero |= is_pos_zero(vec[i][j].x);
            has_zero |= is_pos_zero(vec[i][j].y);
          }
        }
        if (!has_zero) break;
      } while (true);
      const auto out_vec = reduce(vec);
      st_global_16B(out_vec, out, vid);
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        st_global_16B(pos_zero_vec, data[i], vid);
      }
    }
  }

 public:
  static SGL_DEVICE void forward_1shot(const AllReduceParams<kWorldSize>& params) {
    // push local data to peer ranks, then reduce locally
    const auto phase = sync_enter_push(params);
    const auto r = params.rank;
    const auto num_vecs = device::div_ceil(params.num_elements, kElemsPerVec);
    const auto stride_bytes = params.push_buffer_stride;
    const auto phase_stride_bytes = phase * stride_bytes * kWorldSize;

    // push to peer
    void* push_buf[kWorldSize];
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      push_buf[i] = params.push_workspaces[i] + r * stride_bytes + phase_stride_bytes;
    }
    push_impl(num_vecs, push_buf, params.input);

    // poll from local
    void* poll_buf[kWorldSize];
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      poll_buf[i] = params.push_workspaces[r] + i * stride_bytes + phase_stride_bytes;
    }
    poll_impl(num_vecs, poll_buf, params.output);

    sync_exit_push(params);
  }
};

template <typename T, uint32_t kWorldSize, PullMode kMode, bool kUsePDL>
struct AllReducePullImpl {
 private:
  using T2 = packed_t<T>;
  static constexpr uint32_t kVecSize = 16 / sizeof(T2);
  static constexpr uint32_t kElemsPerVec = 16 / sizeof(T);
  using vec_t = device::AlignedVector<T2, kVecSize>;
  static_assert(kWorldSize <= kMaxWorldSize);

  template <bool kFence>
  static SGL_DEVICE uint32_t sync_enter_pull(const AllReduceParams<kWorldSize>& params) {
    uint32_t current_counter_val = 0;
    if (const auto tx = threadIdx.x; tx < kWorldSize) {
      device::PDLWaitPrimary<kUsePDL>();
      const auto bx = blockIdx.x;
      const auto semaphore = &params.pull_semaphores[tx][bx];
      const auto counter = semaphore->counter_ptr();
      const auto current = tx == params.rank ? counter->inc(2 * kWorldSize) : 0;
      current_counter_val = current;
      if constexpr (kFence) {
        semaphore->put_release();
      } else {
        semaphore->put_relaxed();
      }
      if (tx == params.rank) {
        if constexpr (kFence) {
          while (semaphore->get_acquire() - current < kWorldSize)
            ;
        } else {
          while (semaphore->get_relaxed() - current < kWorldSize)
            ;
        }
      }
    }
    __syncthreads();
    return current_counter_val + kWorldSize;
  }

  template <bool kFence>
  static SGL_DEVICE void sync_exit_pull(const AllReduceParams<kWorldSize>& params, uint32_t current) {
    device::PDLTriggerSecondary<kUsePDL>();
    __syncthreads();
    if (const auto tx = threadIdx.x; tx < kWorldSize) {
      const auto bx = blockIdx.x;
      const auto semaphore = &params.pull_semaphores[tx][bx];
      if constexpr (kFence) {
        semaphore->put_release();
      } else {
        semaphore->put_relaxed();
      }
      if (tx == params.rank) {
        if constexpr (kFence) {
          while (semaphore->get_acquire() - current < kWorldSize)
            ;
        } else {
          while (semaphore->get_relaxed() - current < kWorldSize)
            ;
        }
      }
    }
  }

  template <bool kIs2shot>
  static SGL_DEVICE void reduce_impl(
      uint32_t num_vecs,  //
      [[maybe_unused]] void* (&data)[kWorldSize],
      [[maybe_unused]] void* out,
      [[maybe_unused]] void* mc_addr) {
    const auto num_threads = blockDim.x * gridDim.x;
    const auto global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
      if constexpr (kMode == PullMode::Multicast) {
        vec_t out_vec;
        ld_multimem_16B(out_vec, mc_addr, vid);
        if constexpr (kIs2shot) {
          // inplace write to workspace for 2-shot all reduce
          st_multimem_16B(out_vec, mc_addr, vid);
        } else {
          // write to output for 1-shot all reduce
          out_vec.store(out, vid);
        }
      } else {
        vec_t vec[kWorldSize];
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          vec[i].load(data[i], vid);
        }
        const auto out_vec = reduce(vec);
        if constexpr (kIs2shot) {
          // inplace write to buffer for 2-shot all reduce
#pragma unroll
          for (uint32_t i = 0; i < kWorldSize; ++i) {
            out_vec.store(data[i], vid);
          }
        } else {
          // write to output for 1-shot all reduce
          out_vec.store(out, vid);
        }
      }
    }
  }

 public:
  static SGL_DEVICE void forward_1shot(const AllReduceParams<kWorldSize>& params) {
    const auto total_num_vecs = device::div_ceil(params.num_elements, kElemsPerVec);
    void* data[kWorldSize];
    if constexpr (kMode == PullMode::Graph) {
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        data[i] = params.graph_params[i];
      }
    } else if constexpr (kMode == PullMode::Eager) {
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        data[i] = params.pull_workspaces[i];
      }
    }
    const auto counter = sync_enter_pull<false>(params);
    reduce_impl<false>(total_num_vecs, data, params.output, params.pull_mc_workspace);
    sync_exit_pull<false>(params, counter);
  }

  static SGL_DEVICE void forward_2shot(const AllReduceParams<kWorldSize>& params) {
    const auto total_num_vecs = device::div_ceil(params.num_elements, kElemsPerVec);
    const auto avg_vecs = total_num_vecs / kWorldSize;
    const auto rem_vecs = total_num_vecs % kWorldSize;
    // usually, hidden size is a multiple of 1024, so 1024 / 8 = 128 is typically 128-bytes aligned
    const auto local_vec_bias = avg_vecs * params.rank + min(params.rank, rem_vecs);
    const auto local_num_vecs = avg_vecs + (params.rank < rem_vecs ? 1 : 0);
    void* data[kWorldSize];
    if constexpr (kMode == PullMode::Graph) {
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        data[i] = reinterpret_cast<vec_t*>(params.graph_params[i]) + local_vec_bias;
      }
    } else if constexpr (kMode == PullMode::Eager) {
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        data[i] = reinterpret_cast<vec_t*>(params.pull_workspaces[i]) + local_vec_bias;
      }
    }
    const auto counter = sync_enter_pull<false>(params);
    const auto mc_addr = reinterpret_cast<vec_t*>(params.pull_mc_workspace) + local_vec_bias;
    reduce_impl<true>(local_num_vecs, data, params.output, mc_addr);
    sync_exit_pull<true>(params, counter);
  }
};

template <typename Impl, uint32_t kWorldSize, int kShot>
__global__ __launch_bounds__(1024, 1)  //
    void all_reduce_kernel(const __grid_constant__ AllReduceParams<kWorldSize> params) {
  static_assert(kShot == 1 || kShot == 2, "invalid shot");
  if constexpr (kShot == 1) {
    return Impl::forward_1shot(params);
  } else {
    return Impl::forward_2shot(params);
  }
}

template <uint32_t N>
__global__ void memcpy_kernel(void* __restrict__ dst, const void* __restrict__ src, uint32_t num_vecs) {
  static_assert(N % 4 == 0, "at least 4-bytes aligned for uint32_t load/store");
  using vec_t = device::AlignedVector<uint32_t, N / 4>;
  const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();
  if (tid < num_vecs) {
    vec_t vec;
    vec.load(src, tid);
    vec.store(dst, tid);
  }
}

// Pick the smallest block size whose grid still fits in one wave; the kernels
// are grid-stride so any choice is correct, this only tunes occupancy.
[[maybe_unused]]
uint32_t choose_block_size(uint32_t num_threads) {
  static const uint32_t kNumSM = [] {
    int device = 0, sm_count = 0;
    host::RuntimeDeviceCheck(cudaGetDevice(&device));
    host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
    return static_cast<uint32_t>(sm_count);
  }();
  for (const uint32_t block_size : {128u, 256u, 512u}) {
    if (host::div_ceil(num_threads, block_size) <= kNumSM) return block_size;
  }
  return 1024u;
}

template <typename T, uint32_t kWorldSize, bool kUsePDL>
struct AllReduceKernel {
 private:
  using Tensor = tvm::ffi::Tensor;
  using TensorView = tvm::ffi::TensorView;
  template <int kShot, PullMode kPullMode>
  static constexpr auto kernel_pull =
      all_reduce_kernel<AllReducePullImpl<T, kWorldSize, kPullMode, kUsePDL>, kWorldSize, kShot>;
  template <int kShot>
  static constexpr auto kernel_push = all_reduce_kernel<AllReducePushImpl<T, kWorldSize, kUsePDL>, kWorldSize, kShot>;

 public:
  static Tensor run(CommunicatorRef ref, Tensor in_, std::string algo, std::variant<TensorView, bool> pull_arg) {
    using namespace host;
    const auto& data = *ref.get();
    RuntimeCheck(algo == "1shot_pull" || algo == "2shot_pull" || algo == "1shot_push", "Invalid algo: ", algo);
    RuntimeCheck(data.world_size == kWorldSize, "Mismatch world size");
    RuntimeCheck(in_.IsContiguous(), "Input tensor must be contiguous");
    RuntimeCheck(is_type<T>(in_.dtype()), "Input dtype mismatch");
    RuntimeCheck(in_.device().device_type == kDLCUDA, "Only CUDA device is supported");
    RuntimeCheck(std::bit_cast<intptr_t>(in_.data_ptr()) % 16 == 0, "Input pointer is not properly aligned");
    const auto num_elems_int64 = in_.numel();
    const auto num_elems = static_cast<uint32_t>(num_elems_int64);
    RuntimeCheck(static_cast<int64_t>(num_elems) == num_elems_int64, "Number of items exceeds 4G limit");
    const bool use_graph = std::holds_alternative<TensorView>(pull_arg);
    const auto graph_ptr = use_graph ? std::get<TensorView>(pull_arg).data_ptr() : nullptr;
    const bool inplace = use_graph && algo == "2shot_pull";
    Tensor out = inplace ? in_ : ffi::empty_like(in_);
    AllReduceParams<kWorldSize> params{
        .input = in_.data_ptr(),
        .output = out.data_ptr(),
        .num_elements = num_elems,
        .rank = data.rank,
        .graph_params = static_cast<void* const*>(graph_ptr),
        .pull_workspaces = {},
        .push_workspaces = {},
        .pull_semaphores = {},
        .push_counter = data.push_counter,
        .pull_mc_workspace = data.pull_mc_workspace,
        .push_buffer_stride = data.push_bytes,
    };
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      params.pull_workspaces[i] = data.pull_workspaces[i];
      params.push_workspaces[i] = data.push_workspaces[i];
      params.pull_semaphores[i] = data.pull_semaphores[i];
    }
    const int64_t nbytes = num_elems_int64 * sizeof(T);
    RuntimeCheck(nbytes % 16 == 0, "Input bytes must be a multiple of 16, got: ", nbytes);
    const uint32_t num_vecs = num_elems / (16 / sizeof(T));
    const auto stream = LaunchKernel::resolve_device(in_.device());

    if (algo == "1shot_push") {
      RuntimeCheck(!use_graph, "Push mode doesn't have graph mode optimization");
      RuntimeCheck(nbytes <= data.push_bytes, "Input size ", nbytes, " exceeds push workspace size ", data.push_bytes);
      // the grid is bound to the counter array and must stay constant
      const uint32_t num_blocks = data.num_push_blocks;
      LaunchKernel(num_blocks, choose_block_size(num_vecs), stream)  //
          .enable_pdl(kUsePDL)(kernel_push<1>, params);
      return out;
    }

    using enum PullMode;
    RuntimeCheck(nbytes <= data.pull_bytes, "Input size ", nbytes, " exceeds pull workspace size ", data.pull_bytes);
    const auto pull_mode = use_graph ? Graph : std::get<bool>(pull_arg) ? Multicast : Eager;
    RuntimeCheck(pull_mode != Multicast || data.pull_mc_workspace != nullptr, "Multicast requires an mc workspace");

    const uint32_t num_blocks = data.num_pull_blocks;
    const auto cuda_memcpy = [&](void* dst, const void* src) {
      if constexpr (SGL_ARCH_HOPPER_OR_GREATER) {  // PDL memcpy is faster
        // based on micro benchmark, only enable when batch size is small + aligned
        constexpr int64_t threshold_MB = SGL_ARCH_BLACKWELL_OR_GREATER ? 1024 : 8;
        if (nbytes % device::kMaxVecBytes == 0 && nbytes <= threshold_MB * 1024 * 1024) {
          const auto copy_kernel = memcpy_kernel<device::kMaxVecBytes>;
          const uint32_t num_copy_vecs = nbytes / device::kMaxVecBytes;
          const uint32_t num_copy_threads = 128u;
          const uint32_t num_copy_blocks = div_ceil(num_copy_vecs, num_copy_threads);
          LaunchKernel(num_copy_blocks, num_copy_threads, stream)
              .enable_pdl(kUsePDL)(copy_kernel, dst, src, num_copy_vecs);
          return;
        }
      }
      // safe fallback to cudaMemcpyAsync for large size or older architecture
      RuntimeDeviceCheck(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToDevice, stream));
    };

    const auto local_workspace = data.pull_workspaces[data.rank];
    if (algo == "1shot_pull") {
      // first copy to workspace
      if (!use_graph) cuda_memcpy(local_workspace, in_.data_ptr());
      const auto kernel = (pull_mode == Graph) ? kernel_pull<1, Graph>
                          : pull_mode == Eager ? kernel_pull<1, Eager>
                                               : kernel_pull<1, Multicast>;
      // then launch kernel to reduce and write to output
      LaunchKernel(num_blocks, choose_block_size(num_vecs), stream)  //
          .enable_pdl(kUsePDL)(kernel, params);
    } else /* 2shot_pull */ {
      const uint32_t avg_vecs = div_ceil(num_vecs, kWorldSize);
      // first copy to workspace
      if (!use_graph) cuda_memcpy(local_workspace, in_.data_ptr());
      // then launch kernel to reduce in workspace
      const auto kernel = (pull_mode == Graph) ? kernel_pull<2, Graph>
                          : pull_mode == Eager ? kernel_pull<2, Eager>
                                               : kernel_pull<2, Multicast>;
      if (pull_mode == Multicast) {
        const auto max_blocks = data.num_multicast_blocks;
        constexpr uint32_t kMulticastNumThreads = 512u;
        // NOTE: too much traffic will degrade performance in multicast
        LaunchKernel(std::min(num_blocks, max_blocks), kMulticastNumThreads, stream)
            .enable_pdl(kUsePDL)(kernel, params);
      } else {
        LaunchKernel(num_blocks, choose_block_size(avg_vecs), stream)  //
            .enable_pdl(kUsePDL)(kernel, params);
      }
      // finally copy from workspace to output
      if (!use_graph) cuda_memcpy(out.data_ptr(), local_workspace);
    }
    return out;
  }
};

template <typename T, uint32_t kWorldSize, bool kUsePDL>
tvm::ffi::Tensor custom_all_reduce(
    CommunicatorRef comm, tvm::ffi::Tensor input, std::string algo, std::variant<tvm::ffi::TensorView, bool> pull_arg) {
  return AllReduceKernel<T, kWorldSize, kUsePDL>::run(comm, input, algo, pull_arg);
}


// ============================================================================
// Tier-3 Fused Blackwell NVLink P2P AllReduce + Gemma 4 Layer Epilogue Kernels
// ============================================================================
// Specialized for hidden_size = 5376 = 336 * 16 (exact 336 NVFP4 scale blocks).
// Uses 352 threads/block (11 warps; threads 0..335 each own 16 contiguous BF16
// elements = 2 x 16B vectors = 1 exact NVFP4 16-value block in registers).
// Launches gridDim.x = comm.num_push_blocks so push_counter[blockIdx.x] stays
// 100% phase-synchronized with regular AllReducePushImpl::forward_1shot.

constexpr uint32_t kGemma4Hidden = 5376;
constexpr uint32_t kGemma4ActiveThreads = 336;  // 5376 / 16
constexpr uint32_t kGemma4BlockThreads = 352;   // 11 warps
constexpr uint32_t kGemma4VecsPerRow = 672;     // 5376 / 8 (16B = 8 bf16)
constexpr uint32_t kGemma4Warps = 11;

SGL_DEVICE float rcp_approx_ftz(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

SGL_DEVICE uint8_t cvt_e2m1x2_f32(float lo, float hi) {
  uint32_t out;
  asm("{ .reg .b8 c; cvt.rn.satfinite.e2m1x2.f32 c, %2, %1; mov.b32 %0, {c, c, c, c}; }"
      : "=r"(out)
      : "f"(lo), "f"(hi));
  return static_cast<uint8_t>(out & 0xffu);
}

SGL_DEVICE void unpack_e2m1x2_f32(uint8_t byte, float& lo, float& hi) {
  const uint32_t mag = byte & 0x77u;
  const uint32_t nz = ((mag << 1) | (mag << 2) | (mag << 3)) & 0x88u;
  const uint32_t can = byte & (0x77u | nz);
  const uint32_t word = can | (can << 8) | (can << 16) | (can << 24);
  asm("{ .reg .b8 b0,b1,b2,b3; .reg .b16 h0,h1; .reg .b32 h;"
      " mov.b32 {b0,b1,b2,b3}, %2; cvt.rn.f16x2.e2m1x2 h, b0;"
      " mov.b32 {h0,h1}, h; cvt.f32.f16 %0, h0; cvt.f32.f16 %1, h1; }"
      : "=f"(lo), "=f"(hi)
      : "r"(word));
}

SGL_DEVICE uint8_t cvt_fp32_to_e4m3_u8(float x) {
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

SGL_DEVICE float cvt_e4m3_u8_to_fp32(uint8_t u) {
  const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(u), __NV_E4M3);
  return __half2float(__half(hr));
}

SGL_DEVICE int64_t dual_fp4_sf_offset_5376(int64_t row, int64_t block) {
  // Exact match to dual_fp4/kernels.py::_sf_offset(row, block, K=5376)
  // K // 64 = 84
  return (row / 128) * (84 * 512) + (block / 4) * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + (block % 4);
}

SGL_DEVICE float block_reduce_sum_352(float val, float* smem) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
#pragma unroll
  for (uint32_t off = 16; off > 0; off >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, off);
  }
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kGemma4Warps) ? smem[lane] : 0.0f;
#pragma unroll
    for (uint32_t off = 8; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  return smem[0];
}

SGL_DEVICE float block_reduce_max_352(float val, float* smem) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
#pragma unroll
  for (uint32_t off = 16; off > 0; off >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, off));
  }
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kGemma4Warps) ? smem[lane] : 0.0f;
#pragma unroll
    for (uint32_t off = 8; off > 0; off >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  return smem[0];
}

template <uint32_t kWorldSize>
struct Gemma4PostAttnDualFP4Params {
  const bf16_t* __restrict__ input;
  const bf16_t* __restrict__ residual;
  bf16_t* __restrict__ residual_out;
  const bf16_t* __restrict__ post_attn_w;
  const bf16_t* __restrict__ pre_ff_w;
  const float* __restrict__ global_scale;
  const float* __restrict__ global_scale_inv;
  uint8_t* __restrict__ codes;
  uint8_t* __restrict__ scales;
  float* __restrict__ undo;
  uint32_t num_rows;
  uint32_t padded_half_rows;  // padded / 2 where padded = ceil_div(2*num_rows, 128)*128
  uint32_t rank;
  float eps1;
  float eps2;
  uint8_t* push_workspaces[kWorldSize];
  Counter* push_counter;
  int64_t push_buffer_stride;
};

template <uint32_t kWorldSize, bool kUsePDL>
__global__ void gemma4_post_attn_dual_fp4_kernel(
    const Gemma4PostAttnDualFP4Params<kWorldSize> __grid_constant__ params) {
  using T = bf16_t;
  using T2 = packed_t<T>;
  using vec_t = device::AlignedVector<T2, 4>;  // 16B = 8 bf16

  __shared__ float smem[16];

  device::PDLWaitPrimary<kUsePDL>();
  const bool phase = (params.push_counter[blockIdx.x].get() % 2) != 0;
  const uint32_t tid = threadIdx.x;
  const bool active = tid < kGemma4ActiveThreads;

  const uint32_t r = params.rank;
  const int64_t stride_bytes = params.push_buffer_stride;
  const int64_t phase_stride_bytes = static_cast<int64_t>(phase) * stride_bytes * kWorldSize;

  void* push_buf[kWorldSize];
  void* poll_buf[kWorldSize];
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    push_buf[i] = params.push_workspaces[i] + r * stride_bytes + phase_stride_bytes;
    poll_buf[i] = params.push_workspaces[r] + i * stride_bytes + phase_stride_bytes;
  }

  // Pass 1: Push all rows assigned to this block to every peer's symmetric push buffer
  if (active) {
    for (uint32_t row = blockIdx.x; row < params.num_rows; row += gridDim.x) {
      const int64_t vid0 = static_cast<int64_t>(row) * kGemma4VecsPerRow + static_cast<int64_t>(tid) * 2;
      const int64_t vid1 = vid0 + 1;
      vec_t v0, v1;
      ld_global_16B(v0, params.input, vid0);
      ld_global_16B(v1, params.input, vid1);
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        clear_pos_zero(v0[j].x);
        clear_pos_zero(v0[j].y);
        clear_pos_zero(v1[j].x);
        clear_pos_zero(v1[j].y);
      }
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        st_relaxed_16B(v0, push_buf[i], vid0);
        st_relaxed_16B(v1, push_buf[i], vid1);
      }
    }
  }

  // Zero padding rows in scales (rows in [num_rows, padded_half_rows))
  if (active) {
    for (uint32_t row = blockIdx.x; row < params.padded_half_rows; row += gridDim.x) {
      if (row >= params.num_rows) {
        params.scales[dual_fp4_sf_offset_5376(2LL * row, tid)] = 0;
        params.scales[dual_fp4_sf_offset_5376(2LL * row + 1, tid)] = 0;
      }
    }
  }

  // Preload weights and global scales into registers once per CTA
  float w1f[16], w2f[16];
  if (active) {
    vec_t w1_0, w1_1, w2_0, w2_1;
    ld_global_16B(w1_0, params.post_attn_w, static_cast<int64_t>(tid) * 2);
    ld_global_16B(w1_1, params.post_attn_w, static_cast<int64_t>(tid) * 2 + 1);
    ld_global_16B(w2_0, params.pre_ff_w, static_cast<int64_t>(tid) * 2);
    ld_global_16B(w2_1, params.pre_ff_w, static_cast<int64_t>(tid) * 2 + 1);
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const auto [a, b] = device::cast<fp32x2_t>(w1_0[j]);
      w1f[2 * j] = a;
      w1f[2 * j + 1] = b;
      const auto [c, d] = device::cast<fp32x2_t>(w1_1[j]);
      w1f[8 + 2 * j] = c;
      w1f[8 + 2 * j + 1] = d;
      const auto [e, f] = device::cast<fp32x2_t>(w2_0[j]);
      w2f[2 * j] = e;
      w2f[2 * j + 1] = f;
      const auto [g0, g1] = device::cast<fp32x2_t>(w2_1[j]);
      w2f[8 + 2 * j] = g0;
      w2f[8 + 2 * j + 1] = g1;
    }
  }
  const float g = *params.global_scale;
  const float gi = *params.global_scale_inv;
  const float rcp_6 = rcp_approx_ftz(6.0f);
  const float rcp_gi = rcp_approx_ftz(gi);

  vec_t pos_zero_vec;
  {
    const auto z = get_pos_zero<T>();
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      pos_zero_vec[j].x = z;
      pos_zero_vec[j].y = z;
    }
  }

  // Pass 2: Poll local push_buf, reduce, post_attn_norm, residual += normed,
  //         pre_ff_norm, and exact two-plane dual_fp4 encode in registers.
  for (uint32_t row = blockIdx.x; row < params.num_rows; row += gridDim.x) {
    float hf[16];
    float ss1 = 0.0f;
    const int64_t vid0 = static_cast<int64_t>(row) * kGemma4VecsPerRow + static_cast<int64_t>(tid) * 2;
    const int64_t vid1 = vid0 + 1;

    if (active) {
      vec_t p0[kWorldSize], p1[kWorldSize];
      // Poll vid0
      do {
        bool has_zero = false;
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          ld_relaxed_16B(p0[i], poll_buf[i], vid0);
        }
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
#pragma unroll
          for (uint32_t j = 0; j < 4; ++j) {
            has_zero |= is_pos_zero(p0[i][j].x);
            has_zero |= is_pos_zero(p0[i][j].y);
          }
        }
        if (!has_zero) break;
      } while (true);

      // Poll vid1
      do {
        bool has_zero = false;
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          ld_relaxed_16B(p1[i], poll_buf[i], vid1);
        }
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
#pragma unroll
          for (uint32_t j = 0; j < 4; ++j) {
            has_zero |= is_pos_zero(p1[i][j].x);
            has_zero |= is_pos_zero(p1[i][j].y);
          }
        }
        if (!has_zero) break;
      } while (true);

      const vec_t red0 = reduce(p0);
      const vec_t red1 = reduce(p1);
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        st_global_16B(pos_zero_vec, poll_buf[i], vid0);
        st_global_16B(pos_zero_vec, poll_buf[i], vid1);
      }
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const auto [a, b] = device::cast<fp32x2_t>(red0[j]);
        hf[2 * j] = a;
        hf[2 * j + 1] = b;
        ss1 = fmaf(a, a, fmaf(b, b, ss1));
        const auto [c, d] = device::cast<fp32x2_t>(red1[j]);
        hf[8 + 2 * j] = c;
        hf[8 + 2 * j + 1] = d;
        ss1 = fmaf(c, c, fmaf(d, d, ss1));
      }
    }

    const float total_ss1 = block_reduce_sum_352(ss1, smem);
    const float inv_rms1 = rsqrtf(total_ss1 * (1.0f / static_cast<float>(kGemma4Hidden)) + params.eps1);

    float rf[16];
    float ss2 = 0.0f;
    if (active) {
      vec_t res0, res1;
      ld_global_16B(res0, params.residual, vid0);
      ld_global_16B(res1, params.residual, vid1);
      vec_t new_res0, new_res1;
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const auto [ra, rb] = device::cast<fp32x2_t>(res0[j]);
        const T2 n0 = device::cast<T2>(fp32x2_t{hf[2 * j] * inv_rms1 * w1f[2 * j],
                                                hf[2 * j + 1] * inv_rms1 * w1f[2 * j + 1]});
        const auto [na, nb] = device::cast<fp32x2_t>(n0);
        const T2 r0_bf = device::cast<T2>(fp32x2_t{ra + na, rb + nb});
        new_res0[j] = r0_bf;
        const auto [r0a, r0b] = device::cast<fp32x2_t>(r0_bf);
        rf[2 * j] = r0a;
        rf[2 * j + 1] = r0b;
        ss2 = fmaf(r0a, r0a, fmaf(r0b, r0b, ss2));

        const auto [rc, rd] = device::cast<fp32x2_t>(res1[j]);
        const T2 n1 = device::cast<T2>(fp32x2_t{hf[8 + 2 * j] * inv_rms1 * w1f[8 + 2 * j],
                                                hf[8 + 2 * j + 1] * inv_rms1 * w1f[8 + 2 * j + 1]});
        const auto [nc, nd] = device::cast<fp32x2_t>(n1);
        const T2 r1_bf = device::cast<T2>(fp32x2_t{rc + nc, rd + nd});
        new_res1[j] = r1_bf;
        const auto [r1a, r1b] = device::cast<fp32x2_t>(r1_bf);
        rf[8 + 2 * j] = r1a;
        rf[8 + 2 * j + 1] = r1b;
        ss2 = fmaf(r1a, r1a, fmaf(r1b, r1b, ss2));
      }
      st_global_16B(new_res0, params.residual_out, vid0);
      st_global_16B(new_res1, params.residual_out, vid1);
    }

    const float total_ss2 = block_reduce_sum_352(ss2, smem);
    const float inv_rms2 = rsqrtf(total_ss2 * (1.0f / static_cast<float>(kGemma4Hidden)) + params.eps2);

    // Pre-FF norm + Plane 1 encode + residual computation
    float rem[16];
    float local_rpeak = 0.0f;
    if (active) {
      float xf[16];
      float peak0 = 0.0f;
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const T2 x0_bf = device::cast<T2>(fp32x2_t{rf[2 * j] * inv_rms2 * w2f[2 * j],
                                                   rf[2 * j + 1] * inv_rms2 * w2f[2 * j + 1]});
        const auto [xa, xb] = device::cast<fp32x2_t>(x0_bf);
        xf[2 * j] = xa;
        xf[2 * j + 1] = xb;
        peak0 = fmaxf(peak0, fmaxf(fabsf(xa), fabsf(xb)));

        const T2 x1_bf = device::cast<T2>(fp32x2_t{rf[8 + 2 * j] * inv_rms2 * w2f[8 + 2 * j],
                                                   rf[8 + 2 * j + 1] * inv_rms2 * w2f[8 + 2 * j + 1]});
        const auto [xc, xd] = device::cast<fp32x2_t>(x1_bf);
        xf[8 + 2 * j] = xc;
        xf[8 + 2 * j + 1] = xd;
        peak0 = fmaxf(peak0, fmaxf(fabsf(xc), fabsf(xd)));
      }

      const uint8_t s0_u8 = cvt_fp32_to_e4m3_u8(gi * (peak0 * rcp_6));
      const float s0_f = cvt_e4m3_u8_to_fp32(s0_u8);
      const float norm0 = (s0_f == 0.0f) ? 0.0f : rcp_approx_ftz(s0_f * rcp_gi);

      uint8_t c0[8];
#pragma unroll
      for (uint32_t p = 0; p < 8; ++p) {
        c0[p] = cvt_e2m1x2_f32(xf[2 * p] * norm0, xf[2 * p + 1] * norm0);
      }
      uint64_t code0;
      memcpy(&code0, c0, 8);
      *reinterpret_cast<uint64_t*>(params.codes + (2LL * row) * (kGemma4Hidden / 2) + static_cast<int64_t>(tid) * 8) =
          code0;
      params.scales[dual_fp4_sf_offset_5376(2LL * row, tid)] = s0_u8;

      const float q_scale = s0_f * g;
#pragma unroll
      for (uint32_t p = 0; p < 8; ++p) {
        float u0, u1;
        unpack_e2m1x2_f32(c0[p], u0, u1);
        const float r0 = xf[2 * p] - (u0 * s0_f) * g;
        const float r1 = xf[2 * p + 1] - (u1 * s0_f) * g;
        rem[2 * p] = r0;
        rem[2 * p + 1] = r1;
        local_rpeak = fmaxf(local_rpeak, fmaxf(fabsf(r0), fabsf(r1)));
      }
      (void)q_scale;
    }

    const float row_peak = block_reduce_max_352(local_rpeak, smem);
    float exponent = 0.0f;
    if (row_peak > 0.0f) {
      const float ratio = (1536.0f * g) / row_peak;
      exponent = fmaxf(-64.0f, fminf(64.0f, floorf(log2f(ratio))));
    }
    if (tid == 0) {
      params.undo[row] = exp2f(-exponent);
    }

    if (active) {
      const float boost = exp2f(exponent);
      float peak1 = 0.0f;
#pragma unroll
      for (uint32_t k = 0; k < 16; ++k) {
        rem[k] *= boost;
        peak1 = fmaxf(peak1, fabsf(rem[k]));
      }
      const uint8_t s1_u8 = cvt_fp32_to_e4m3_u8(gi * (peak1 * rcp_6));
      const float s1_f = cvt_e4m3_u8_to_fp32(s1_u8);
      const float norm1 = (s1_f == 0.0f) ? 0.0f : rcp_approx_ftz(s1_f * rcp_gi);

      uint8_t c1[8];
#pragma unroll
      for (uint32_t p = 0; p < 8; ++p) {
        c1[p] = cvt_e2m1x2_f32(rem[2 * p] * norm1, rem[2 * p + 1] * norm1);
      }
      uint64_t code1;
      memcpy(&code1, c1, 8);
      *reinterpret_cast<uint64_t*>(params.codes + (2LL * row + 1) * (kGemma4Hidden / 2) +
                                   static_cast<int64_t>(tid) * 8) = code1;
      params.scales[dual_fp4_sf_offset_5376(2LL * row + 1, tid)] = s1_u8;
    }
  }

  __syncthreads();
  device::PDLTriggerSecondary<kUsePDL>();
  if (tid == 0) {
    params.push_counter[blockIdx.x].inc(1);
  }
}

template <uint32_t kWorldSize>
struct Gemma4PostMlpParams {
  const void* __restrict__ input;  // bf16 [M, 5376] when split_k == 1, or fp32 [split_k, M, 5376] when split_k > 1
  const bf16_t* __restrict__ residual;
  const bf16_t* __restrict__ post_ff_w;
  const void* __restrict__ layer_scalar;
  const bf16_t* __restrict__ next_in_w;
  bf16_t* __restrict__ residual_out;
  bf16_t* __restrict__ next_normed_out;
  uint32_t num_rows;
  uint32_t split_k;
  uint32_t rank;
  bool scalar_is_fp32;
  float eps_post;
  float eps_next;
  uint8_t* push_workspaces[kWorldSize];
  Counter* push_counter;
  int64_t push_buffer_stride;
};

template <uint32_t kWorldSize, bool kUsePDL>
__global__ void gemma4_post_mlp_kernel(
    const Gemma4PostMlpParams<kWorldSize> __grid_constant__ params) {
  using T = bf16_t;
  using T2 = packed_t<T>;
  using vec_t = device::AlignedVector<T2, 4>;  // 16B = 8 bf16

  __shared__ float smem[16];

  device::PDLWaitPrimary<kUsePDL>();
  const bool phase = (params.push_counter[blockIdx.x].get() % 2) != 0;
  const uint32_t tid = threadIdx.x;
  const bool active = tid < kGemma4ActiveThreads;

  const uint32_t r = params.rank;
  const int64_t stride_bytes = params.push_buffer_stride;
  const int64_t phase_stride_bytes = static_cast<int64_t>(phase) * stride_bytes * kWorldSize;

  void* push_buf[kWorldSize];
  void* poll_buf[kWorldSize];
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    push_buf[i] = params.push_workspaces[i] + r * stride_bytes + phase_stride_bytes;
    poll_buf[i] = params.push_workspaces[r] + i * stride_bytes + phase_stride_bytes;
  }

  // Pass 1: Push all rows assigned to this block (optionally reducing split_k FP32 partials in registers first)
  if (active) {
    const int64_t split_stride_elems = static_cast<int64_t>(params.num_rows) * kGemma4Hidden;
    for (uint32_t row = blockIdx.x; row < params.num_rows; row += gridDim.x) {
      const int64_t vid0 = static_cast<int64_t>(row) * kGemma4VecsPerRow + static_cast<int64_t>(tid) * 2;
      const int64_t vid1 = vid0 + 1;
      vec_t v0, v1;
      if (params.split_k == 1u) {
        ld_global_16B(v0, params.input, vid0);
        ld_global_16B(v1, params.input, vid1);
      } else {
        float acc[16];
#pragma unroll
        for (uint32_t k = 0; k < 16; ++k) acc[k] = 0.0f;
        const float* base_f = static_cast<const float*>(params.input) +
                              static_cast<int64_t>(row) * kGemma4Hidden + static_cast<int64_t>(tid) * 16;
        for (uint32_t s = 0; s < params.split_k; ++s) {
          const float* p = base_f + static_cast<int64_t>(s) * split_stride_elems;
          const float4 q0 = *reinterpret_cast<const float4*>(p);
          const float4 q1 = *reinterpret_cast<const float4*>(p + 4);
          const float4 q2 = *reinterpret_cast<const float4*>(p + 8);
          const float4 q3 = *reinterpret_cast<const float4*>(p + 12);
          acc[0] += q0.x; acc[1] += q0.y; acc[2] += q0.z; acc[3] += q0.w;
          acc[4] += q1.x; acc[5] += q1.y; acc[6] += q1.z; acc[7] += q1.w;
          acc[8] += q2.x; acc[9] += q2.y; acc[10] += q2.z; acc[11] += q2.w;
          acc[12] += q3.x; acc[13] += q3.y; acc[14] += q3.z; acc[15] += q3.w;
        }
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          v0[j] = device::cast<T2>(fp32x2_t{acc[2 * j], acc[2 * j + 1]});
          v1[j] = device::cast<T2>(fp32x2_t{acc[8 + 2 * j], acc[8 + 2 * j + 1]});
        }
      }
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        clear_pos_zero(v0[j].x);
        clear_pos_zero(v0[j].y);
        clear_pos_zero(v1[j].x);
        clear_pos_zero(v1[j].y);
      }
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        st_relaxed_16B(v0, push_buf[i], vid0);
        st_relaxed_16B(v1, push_buf[i], vid1);
      }
    }
  }

  // Preload weights and layer scalar
  float w_post[16], w_next[16];
  if (active) {
    vec_t wp0, wp1, wn0, wn1;
    ld_global_16B(wp0, params.post_ff_w, static_cast<int64_t>(tid) * 2);
    ld_global_16B(wp1, params.post_ff_w, static_cast<int64_t>(tid) * 2 + 1);
    ld_global_16B(wn0, params.next_in_w, static_cast<int64_t>(tid) * 2);
    ld_global_16B(wn1, params.next_in_w, static_cast<int64_t>(tid) * 2 + 1);
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const auto [a, b] = device::cast<fp32x2_t>(wp0[j]);
      w_post[2 * j] = a; w_post[2 * j + 1] = b;
      const auto [c, d] = device::cast<fp32x2_t>(wp1[j]);
      w_post[8 + 2 * j] = c; w_post[8 + 2 * j + 1] = d;
      const auto [e, f] = device::cast<fp32x2_t>(wn0[j]);
      w_next[2 * j] = e; w_next[2 * j + 1] = f;
      const auto [g0, g1] = device::cast<fp32x2_t>(wn1[j]);
      w_next[8 + 2 * j] = g0; w_next[8 + 2 * j + 1] = g1;
    }
  }
  const float scalar = params.scalar_is_fp32
                           ? *static_cast<const float*>(params.layer_scalar)
                           : __bfloat162float(*static_cast<const __nv_bfloat16*>(params.layer_scalar));

  vec_t pos_zero_vec;
  {
    const auto z = get_pos_zero<T>();
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      pos_zero_vec[j].x = z;
      pos_zero_vec[j].y = z;
    }
  }

  for (uint32_t row = blockIdx.x; row < params.num_rows; row += gridDim.x) {
    float hf[16];
    float ss1 = 0.0f;
    const int64_t vid0 = static_cast<int64_t>(row) * kGemma4VecsPerRow + static_cast<int64_t>(tid) * 2;
    const int64_t vid1 = vid0 + 1;

    if (active) {
      vec_t p0[kWorldSize], p1[kWorldSize];
      do {
        bool has_zero = false;
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) ld_relaxed_16B(p0[i], poll_buf[i], vid0);
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
#pragma unroll
          for (uint32_t j = 0; j < 4; ++j) {
            has_zero |= is_pos_zero(p0[i][j].x);
            has_zero |= is_pos_zero(p0[i][j].y);
          }
        }
        if (!has_zero) break;
      } while (true);

      do {
        bool has_zero = false;
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) ld_relaxed_16B(p1[i], poll_buf[i], vid1);
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
#pragma unroll
          for (uint32_t j = 0; j < 4; ++j) {
            has_zero |= is_pos_zero(p1[i][j].x);
            has_zero |= is_pos_zero(p1[i][j].y);
          }
        }
        if (!has_zero) break;
      } while (true);

      const vec_t red0 = reduce(p0);
      const vec_t red1 = reduce(p1);
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        st_global_16B(pos_zero_vec, poll_buf[i], vid0);
        st_global_16B(pos_zero_vec, poll_buf[i], vid1);
      }
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const auto [a, b] = device::cast<fp32x2_t>(red0[j]);
        hf[2 * j] = a; hf[2 * j + 1] = b;
        ss1 = fmaf(a, a, fmaf(b, b, ss1));
        const auto [c, d] = device::cast<fp32x2_t>(red1[j]);
        hf[8 + 2 * j] = c; hf[8 + 2 * j + 1] = d;
        ss1 = fmaf(c, c, fmaf(d, d, ss1));
      }
    }

    const float total_ss1 = block_reduce_sum_352(ss1, smem);
    const float inv_rms1 = rsqrtf(total_ss1 * (1.0f / static_cast<float>(kGemma4Hidden)) + params.eps_post);

    float out_f[16];
    float ss2 = 0.0f;
    if (active) {
      vec_t res0, res1;
      ld_global_16B(res0, params.residual, vid0);
      ld_global_16B(res1, params.residual, vid1);
      vec_t out_bf0, out_bf1;
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const auto [ra, rb] = device::cast<fp32x2_t>(res0[j]);
        const float o0 = (hf[2 * j] * inv_rms1 * w_post[2 * j] + ra) * scalar;
        const float o1 = (hf[2 * j + 1] * inv_rms1 * w_post[2 * j + 1] + rb) * scalar;
        const T2 b0 = device::cast<T2>(fp32x2_t{o0, o1});
        out_bf0[j] = b0;
        const auto [oa, ob] = device::cast<fp32x2_t>(b0);
        out_f[2 * j] = oa; out_f[2 * j + 1] = ob;
        ss2 = fmaf(oa, oa, fmaf(ob, ob, ss2));

        const auto [rc, rd] = device::cast<fp32x2_t>(res1[j]);
        const float o2 = (hf[8 + 2 * j] * inv_rms1 * w_post[8 + 2 * j] + rc) * scalar;
        const float o3 = (hf[8 + 2 * j + 1] * inv_rms1 * w_post[8 + 2 * j + 1] + rd) * scalar;
        const T2 b1 = device::cast<T2>(fp32x2_t{o2, o3});
        out_bf1[j] = b1;
        const auto [oc, od] = device::cast<fp32x2_t>(b1);
        out_f[8 + 2 * j] = oc; out_f[8 + 2 * j + 1] = od;
        ss2 = fmaf(oc, oc, fmaf(od, od, ss2));
      }
      st_global_16B(out_bf0, params.residual_out, vid0);
      st_global_16B(out_bf1, params.residual_out, vid1);
    }

    const float total_ss2 = block_reduce_sum_352(ss2, smem);
    const float inv_rms2 = rsqrtf(total_ss2 * (1.0f / static_cast<float>(kGemma4Hidden)) + params.eps_next);

    if (active) {
      vec_t n0, n1;
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        n0[j] = device::cast<T2>(fp32x2_t{out_f[2 * j] * inv_rms2 * w_next[2 * j],
                                          out_f[2 * j + 1] * inv_rms2 * w_next[2 * j + 1]});
        n1[j] = device::cast<T2>(fp32x2_t{out_f[8 + 2 * j] * inv_rms2 * w_next[8 + 2 * j],
                                          out_f[8 + 2 * j + 1] * inv_rms2 * w_next[8 + 2 * j + 1]});
      }
      st_global_16B(n0, params.next_normed_out, vid0);
      st_global_16B(n1, params.next_normed_out, vid1);
    }
  }

  __syncthreads();
  device::PDLTriggerSecondary<kUsePDL>();
  if (tid == 0) {
    params.push_counter[blockIdx.x].inc(1);
  }
}

template <typename T, uint32_t kWorldSize, bool kUsePDL>
void custom_all_reduce_post_attn_gemma4_dual_fp4(
    CommunicatorRef comm,
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView residual,
    tvm::ffi::TensorView post_attn_w,
    tvm::ffi::TensorView pre_ff_w,
    tvm::ffi::TensorView global_scale,
    tvm::ffi::TensorView global_scale_inv,
    tvm::ffi::TensorView residual_out,
    tvm::ffi::TensorView codes,
    tvm::ffi::TensorView scales,
    tvm::ffi::TensorView undo,
    double eps1,
    double eps2) {
  static_assert(std::is_same_v<T, bf16_t>, "Gemma4 fused post-attn AR requires bf16");
  using namespace host;
  const auto& data = *comm.get();
  RuntimeCheck(data.world_size == kWorldSize, "Communicator world size mismatch");
  const uint32_t num_rows = static_cast<uint32_t>(input.size(0));
  if (num_rows == 0) return;
  RuntimeCheck(input.size(1) == kGemma4Hidden, "Expected hidden=5376");
  const int64_t nbytes = static_cast<int64_t>(num_rows) * kGemma4Hidden * sizeof(bf16_t);
  RuntimeCheck(nbytes <= data.push_bytes, "Input bytes exceed push workspace size");
  const uint32_t padded_half_rows = static_cast<uint32_t>(scales.size(0) / 2);

  Gemma4PostAttnDualFP4Params<kWorldSize> params{};
  params.input = static_cast<const bf16_t*>(input.data_ptr());
  params.residual = static_cast<const bf16_t*>(residual.data_ptr());
  params.residual_out = static_cast<bf16_t*>(residual_out.data_ptr());
  params.post_attn_w = static_cast<const bf16_t*>(post_attn_w.data_ptr());
  params.pre_ff_w = static_cast<const bf16_t*>(pre_ff_w.data_ptr());
  params.global_scale = static_cast<const float*>(global_scale.data_ptr());
  params.global_scale_inv = static_cast<const float*>(global_scale_inv.data_ptr());
  params.codes = static_cast<uint8_t*>(codes.data_ptr());
  params.scales = static_cast<uint8_t*>(scales.data_ptr());
  params.undo = static_cast<float*>(undo.data_ptr());
  params.num_rows = num_rows;
  params.padded_half_rows = padded_half_rows;
  params.rank = data.rank;
  params.eps1 = static_cast<float>(eps1);
  params.eps2 = static_cast<float>(eps2);
  params.push_counter = data.push_counter;
  params.push_buffer_stride = data.push_bytes;
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    params.push_workspaces[i] = data.push_workspaces[i];
  }
  const auto stream = LaunchKernel::resolve_device(input.device());
  LaunchKernel(data.num_push_blocks, kGemma4BlockThreads, stream)
      .enable_pdl(kUsePDL)(gemma4_post_attn_dual_fp4_kernel<kWorldSize, kUsePDL>, params);
}

template <typename T, uint32_t kWorldSize, bool kUsePDL>
void custom_all_reduce_post_mlp_gemma4(
    CommunicatorRef comm,
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView residual,
    tvm::ffi::TensorView post_ff_w,
    tvm::ffi::TensorView layer_scalar,
    tvm::ffi::TensorView next_in_w,
    tvm::ffi::TensorView residual_out,
    tvm::ffi::TensorView next_normed_out,
    int64_t split_k,
    double eps_post,
    double eps_next) {
  static_assert(std::is_same_v<T, bf16_t>, "Gemma4 fused post-mlp AR requires bf16");
  using namespace host;
  const auto& data = *comm.get();
  RuntimeCheck(data.world_size == kWorldSize, "Communicator world size mismatch");
  const uint32_t num_rows = static_cast<uint32_t>(residual.size(0));
  if (num_rows == 0) return;
  RuntimeCheck(residual.size(1) == kGemma4Hidden, "Expected hidden=5376");
  const int64_t nbytes = static_cast<int64_t>(num_rows) * kGemma4Hidden * sizeof(bf16_t);
  RuntimeCheck(nbytes <= data.push_bytes, "Input bytes exceed push workspace size");

  Gemma4PostMlpParams<kWorldSize> params{};
  params.input = input.data_ptr();
  params.residual = static_cast<const bf16_t*>(residual.data_ptr());
  params.post_ff_w = static_cast<const bf16_t*>(post_ff_w.data_ptr());
  params.layer_scalar = layer_scalar.data_ptr();
  params.next_in_w = static_cast<const bf16_t*>(next_in_w.data_ptr());
  params.residual_out = static_cast<bf16_t*>(residual_out.data_ptr());
  params.next_normed_out = static_cast<bf16_t*>(next_normed_out.data_ptr());
  params.num_rows = num_rows;
  params.split_k = static_cast<uint32_t>(split_k);
  params.rank = data.rank;
  params.scalar_is_fp32 = (layer_scalar.dtype().code == kDLFloat && layer_scalar.dtype().bits == 32);
  params.eps_post = static_cast<float>(eps_post);
  params.eps_next = static_cast<float>(eps_next);
  params.push_counter = data.push_counter;
  params.push_buffer_stride = data.push_bytes;
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    params.push_workspaces[i] = data.push_workspaces[i];
  }
  const auto stream = LaunchKernel::resolve_device(residual.device());
  LaunchKernel(data.num_push_blocks, kGemma4BlockThreads, stream)
      .enable_pdl(kUsePDL)(gemma4_post_mlp_kernel<kWorldSize, kUsePDL>, params);
}

}  // namespace
