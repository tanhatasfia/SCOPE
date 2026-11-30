#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int GROUP = 128;
constexpr int N = 1024;
constexpr int OUTPUTS = 4;
constexpr int THREADS = OUTPUTS * 32;
constexpr int GROUP_WORDS = GROUP * 11 / 32;  // 44

// Each group occupies 176 bytes per output, aligned to 16 bytes.
// Four physical shared-memory slots hold raw activation/weight tiles.
template<int TM>
struct __align__(16) SharedSlot {
    __half x[TM][GROUP];
    uint32_t w[OUTPUTS][GROUP_WORDS];
};

// The compiler decides the final physical placement of these values.
// Check ptxas register/spill reports on the target GPU.
template<int TM>
struct RegisterSlot {
    int nx[TM][4];
    int nw[4];
    float sx[TM];
    float sw;
};

__device__ __forceinline__
void copy16(void* dst, const void* src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned shared_addr =
        static_cast<unsigned>(__cvta_generic_to_shared(dst));

    int bytes = valid ? 16 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(shared_addr), "l"(src), "r"(bytes)
        : "memory");
#else
    // Host validation rejects devices below SM80.
    *reinterpret_cast<uint4*>(dst) =
        valid ? *reinterpret_cast<const uint4*>(src)
              : make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__
void commit_load() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__
void wait_previous_load() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Keep the newest load group in flight.
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}

__device__ __forceinline__
void wait_all_loads() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__
float warp_max(float v) {
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, delta));
    }
    return v;
}

__device__ __forceinline__
int warp_sum(int v) {
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, delta);
    }
    return v;
}

template<int TM>
__device__ __forceinline__
void load_tile(
    SharedSlot<TM>& slot,
    const __half* x,
    const uint32_t* w,
    int64_t token_base,
    int output_base,
    int group,
    int64_t M,
    int K,
    int O,
    int words_per_row
) {
    constexpr int X_CHUNKS = TM * GROUP * sizeof(__half) / 16;
    constexpr int W_CHUNKS_PER_OUTPUT = GROUP_WORDS / 4;
    constexpr int TOTAL_CHUNKS =
        X_CHUNKS + OUTPUTS * W_CHUNKS_PER_OUTPUT;

    for (int chunk = threadIdx.x;
         chunk < TOTAL_CHUNKS;
         chunk += blockDim.x) {

        if (chunk < X_CHUNKS) {
            constexpr int CHUNKS_PER_TOKEN =
                GROUP * sizeof(__half) / 16;

            int token_offset = chunk / CHUNKS_PER_TOKEN;
            int vector_index = chunk % CHUNKS_PER_TOKEN;

            int64_t token = token_base + token_offset;
            bool valid = token < M;

            // Use an in-bounds source pointer even for zero-filled copies.
            int64_t safe_token = valid ? token : 0;

            const __half* src =
                x + safe_token * K + group * GROUP + vector_index * 8;

            __half* dst = &slot.x[token_offset][vector_index * 8];

            copy16(dst, src, valid);
        } else {
            int wc = chunk - X_CHUNKS;
            int output_offset = wc / W_CHUNKS_PER_OUTPUT;
            int vector_index = wc % W_CHUNKS_PER_OUTPUT;

            int output = output_base + output_offset;
            bool valid = output < O;
            int safe_output = valid ? output : 0;

            const uint32_t* src =
                w + static_cast<int64_t>(safe_output) * words_per_row
                  + group * GROUP_WORDS
                  + vector_index * 4;

            uint32_t* dst =
                &slot.w[output_offset][vector_index * 4];

            copy16(dst, src, valid);
        }
    }

    // Commit is called by every thread, including threads with no copy.
    commit_load();
}

template<int TM>
__device__ __forceinline__
void encode_tile(
    const SharedSlot<TM>& shared,
    RegisterSlot<TM>& registers
) {
    int lane = threadIdx.x & 31;

#pragma unroll
    for (int token = 0; token < TM; ++token) {
        float values[4];
        float scale = 0.0f;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            values[j] = __half2float(shared.x[token][lane + j * 32]);
            scale = fmaxf(scale, fabsf(values[j]));
        }

        scale = warp_max(scale);
        registers.sx[token] = scale;

        float safe_scale = scale == 0.0f ? 1.0f : scale;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float normalized = __fdiv_rn(values[j], safe_scale);
            float encoded = __fmul_rn(
                512.0f, __fadd_rn(1.0f, normalized));

            // Round to nearest, ties to even.
            int count = __float2int_rn(encoded);
            count = count < 0 ? 0 : count;
            count = count > N ? N : count;

            registers.nx[token][j] = count;
        }
    }
}

template<int TM>
__device__ __forceinline__
void unpack_tile(
    const SharedSlot<TM>& shared,
    RegisterSlot<TM>& registers,
    const float* scales,
    int output_base,
    int group,
    int O,
    int groups
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int output = output_base + warp;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int element = lane + j * 32;
        int bit = element * 11;
        int word = bit >> 5;
        int shift = bit & 31;

        uint32_t lo = shared.w[warp][word];
        uint32_t hi =
            word + 1 < GROUP_WORDS ? shared.w[warp][word + 1] : 0;

        registers.nw[j] =
            static_cast<int>(__funnelshift_r(lo, hi, shift) & 2047u);
    }

    float sw = 0.0f;
    if (lane == 0 && output < O) {
        sw = scales[static_cast<int64_t>(output) * groups + group];
    }

    registers.sw = __shfl_sync(0xffffffff, sw, 0);
}

template<int TM>
__device__ __forceinline__
void compute_tile(
    const RegisterSlot<TM>& registers,
    float (&accumulator)[TM]
) {
    int lane = threadIdx.x & 31;

#pragma unroll
    for (int token = 0; token < TM; ++token) {
        int numerator_sum = 0;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int nw = registers.nw[j];
            int nx = registers.nx[token][j];

            int lower = nw + nx - N;
            lower = lower > 0 ? lower : 0;

            int upper = nw < nx ? nw : nx;
            int a = (lower + upper) >> 1;
            int d = N - nw - nx + a;

            // p_hat = [2(a+d)-N]/N.
            numerator_sum += 2 * (a + d) - N;
        }

        numerator_sum = warp_sum(numerator_sum);

        if (lane == 0) {
            float normalized_sum =
                static_cast<float>(numerator_sum) * (1.0f / N);

            float contribution = __fmul_rn(
                __fmul_rn(normalized_sum, registers.sx[token]),
                registers.sw);

            accumulator[token] =
                __fadd_rn(accumulator[token], contribution);
        }
    }
}

template<int TM>
__global__
void ct_four_slot_kernel(
    const __half* __restrict__ x,
    const uint32_t* __restrict__ packed,
    const float* __restrict__ scales,
    const float* __restrict__ bias,
    __half* __restrict__ y,
    int64_t M,
    int K,
    int O
) {
    __shared__ SharedSlot<TM> shared[4];
    RegisterSlot<TM> registers[4];

    float accumulator[TM] = {};

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    int64_t output_tiles = (static_cast<int64_t>(O) + OUTPUTS - 1)
                           / OUTPUTS;

    int output_base =
        static_cast<int>(blockIdx.x % output_tiles) * OUTPUTS;

    int64_t token_base =
        (static_cast<int64_t>(blockIdx.x) / output_tiles) * TM;

    int groups = K / GROUP;
    int words_per_row = groups * GROUP_WORDS;

    // Explicit schedule:
    // L(T_t), E(T_{t-1}), U(T_{t-2}), C(T_{t-3}).
    // Three drain iterations complete the final tiles.
    for (int t = 0; t < groups + 3; ++t) {
        bool loading = t < groups;

        if (loading) {
            load_tile<TM>(
                shared[t & 3],
                x, packed,
                token_base, output_base, t,
                M, K, O, words_per_row);
        }

        if (t >= 1) {
            if (loading) {
                wait_previous_load();
            } else {
                wait_all_loads();
            }
        }

        // All producer threads must complete the required copy group.
        __syncthreads();

        int encode_group = t - 1;
        int unpack_group = t - 2;
        int compute_group = t - 3;

        // Unroll slot selection so register-slot indices are constant
        // in each branch. Actual register allocation remains compiler-dependent.
#pragma unroll
        for (int slot = 0; slot < 4; ++slot) {
            if (encode_group >= 0 && encode_group < groups
                && (encode_group & 3) == slot) {
                encode_tile<TM>(shared[slot], registers[slot]);
            }

            if (unpack_group >= 0 && unpack_group < groups
                && (unpack_group & 3) == slot) {
                unpack_tile<TM>(
                    shared[slot], registers[slot], scales,
                    output_base, unpack_group, O, groups);
            }

            if (compute_group >= 0 && compute_group < groups
                && (compute_group & 3) == slot) {
                compute_tile<TM>(registers[slot], accumulator);
            }
        }

        // Protect shared slots before their subsequent reuse.
        __syncthreads();
    }

    wait_all_loads();

    int output = output_base + warp;

    if (lane == 0 && output < O) {
        float calibrated_bias = bias[output];

#pragma unroll
        for (int token = 0; token < TM; ++token) {
            int64_t row = token_base + token;
            if (row < M) {
                float result =
                    __fadd_rn(accumulator[token], calibrated_bias);

                y[row * O + output] = __float2half_rn(result);
            }
        }
    }
}

}  // namespace

torch::Tensor ct_four_slot(
    torch::Tensor x,
    torch::Tensor packed,
    torch::Tensor scales,
    torch::Tensor bias
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA");
    TORCH_CHECK(packed.is_cuda() && scales.is_cuda() && bias.is_cuda(),
                "all tensors must be CUDA");

    TORCH_CHECK(
        x.device() == packed.device()
        && x.device() == scales.device()
        && x.device() == bias.device(),
        "all tensors must use the same CUDA device");

    TORCH_CHECK(x.scalar_type() == torch::kFloat16,
                "activations must be FP16");
    TORCH_CHECK(packed.scalar_type() == torch::kInt32,
                "packed weights must be int32 bit patterns");
    TORCH_CHECK(scales.scalar_type() == torch::kFloat32,
                "scales must be FP32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32,
                "calibrated bias must be FP32");

    TORCH_CHECK(
        x.is_contiguous() && packed.is_contiguous()
        && scales.is_contiguous() && bias.is_contiguous(),
        "all tensors must be contiguous");

    TORCH_CHECK(x.dim() == 2, "x must have shape [tokens, inputs]");
    TORCH_CHECK(packed.dim() == 2 && scales.dim() == 2,
                "packed and scales must be matrices");
    TORCH_CHECK(bias.dim() == 1, "bias must be a vector");

    int64_t M = x.size(0);
    int64_t K64 = x.size(1);
    int64_t O64 = packed.size(0);

    TORCH_CHECK(K64 > 0 && K64 % GROUP == 0,
                "input dimension must be a positive multiple of 128");
    TORCH_CHECK(K64 <= INT32_MAX && O64 > 0 && O64 <= INT32_MAX,
                "unsupported projection dimensions");

    int K = static_cast<int>(K64);
    int O = static_cast<int>(O64);
    int groups = K / GROUP;

    TORCH_CHECK(packed.size(1) == static_cast<int64_t>(groups) * GROUP_WORDS,
                "packed weight size mismatch");
    TORCH_CHECK(scales.size(0) == O && scales.size(1) == groups,
                "scale shape mismatch");
    TORCH_CHECK(bias.numel() == O, "bias shape mismatch");

    c10::cuda::CUDAGuard guard(x.device());

    cudaDeviceProp properties;
    C10_CUDA_CHECK(cudaGetDeviceProperties(&properties, x.get_device()));
    TORCH_CHECK(properties.major >= 8,
                "the asynchronous kernel requires SM80 or newer");

    auto y = torch::empty({M, O64}, x.options());
    if (M == 0) {
        return y;
    }

    // Decode: one token per CTA.
    // Prefill: two tokens per CTA, reusing the same loaded weights.
    int tokens_per_tile = M == 1 ? 1 : 2;

    int64_t output_tiles = (O64 + OUTPUTS - 1) / OUTPUTS;
    int64_t token_tiles = (M + tokens_per_tile - 1) / tokens_per_tile;
    int64_t blocks = output_tiles * token_tiles;

    TORCH_CHECK(blocks <= INT32_MAX, "launch grid is too large");

    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());

    const auto* xp =
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    const auto* wp =
        reinterpret_cast<const uint32_t*>(packed.data_ptr<int32_t>());
    auto* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());

    if (tokens_per_tile == 1) {
        ct_four_slot_kernel<1>
            <<<static_cast<unsigned>(blocks), THREADS, 0, stream.stream()>>>(
                xp, wp,
                scales.data_ptr<float>(),
                bias.data_ptr<float>(),
                yp, M, K, O);
    } else {
        ct_four_slot_kernel<2>
            <<<static_cast<unsigned>(blocks), THREADS, 0, stream.stream()>>>(
                xp, wp,
                scales.data_ptr<float>(),
                bias.data_ptr<float>(),
                yp, M, K, O);
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("linear", &ct_four_slot,
               "Packed CT projection with explicit four-slot CUDA pipeline");
}
