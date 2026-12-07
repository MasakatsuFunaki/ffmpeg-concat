// ---------------------------------------------------------------------------
// strikemamba_kernels.cu – CUDA C++ / Tensor-Core WMMA (SM >= 8.0) kernels for
// StrikeMamba-XL (FFMS v2).
//
// Compile to forward-compatible Ampere+ PTX (runs natively on SM 8.0 .. SM 12.0+):
//   nvcc -ptx -O3 -arch=compute_80 strikemamba_kernels.cu -o strikemamba_kernels.ptx
// ---------------------------------------------------------------------------

#include <cuda_fp16.h>
#include <mma.h>
#include <math_constants.h>
#include <stdint.h>

using namespace nvcuda;

namespace {

enum PixFmt : int {
    kFmtNv12 = 0,
    kFmtP010 = 1,
    kFmtBgr24 = 2,
    kFmtRgb24 = 3,
    kFmtBgra32 = 4,
    kFmtGray8 = 5,
};

enum ColorSpc : int {
    kCsBt709 = 0,
    kCsBt601 = 1,
    kCsBt2020 = 2,
};

__device__ __forceinline__ float clamp01(float v) {
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

__device__ __noinline__ float gelu_tanh_f32(float x) {
    const float x3 = x * x * x;
    const float inner = 0.79788456f * (x + 0.044715f * x3);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __noinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __noinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __noinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __noinline__ void yuv_to_rgb01(
    float y_norm, float u_norm, float v_norm,
    int color_space, int full_range,
    float& r, float& g, float& b) {
    float y = full_range ? y_norm : (y_norm * (255.0f / 219.0f) - (16.0f / 219.0f));
    float cb = full_range ? (u_norm - 0.5f) : ((u_norm - (128.0f / 255.0f)) * (255.0f / 224.0f));
    float cr = full_range ? (v_norm - 0.5f) : ((v_norm - (128.0f / 255.0f)) * (255.0f / 224.0f));

    if (color_space == kCsBt2020) {
        r = y + 1.4746f * cr;
        g = y - 0.1645531f * cb - 0.5713531f * cr;
        b = y + 1.8814f * cb;
    } else if (color_space == kCsBt601) {
        r = y + 1.402f * cr;
        g = y - 0.344136f * cb - 0.714136f * cr;
        b = y + 1.772f * cb;
    } else {
        // BT.709 default
        r = y + 1.5748f * cr;
        g = y - 0.187324f * cb - 0.468124f * cr;
        b = y + 1.8556f * cb;
    }
    r = clamp01(r);
    g = clamp01(g);
    b = clamp01(b);
}

__device__ __noinline__ void sample_pixel_rgb01(
    const uint8_t* plane0,
    const uint8_t* plane_uv,
    int x, int y,
    int src_w, int src_h,
    int pitch0, int pitch_uv,
    int pix_fmt, int color_space, int full_range,
    float& r, float& g, float& b) {
    x = max(0, min(x, src_w - 1));
    y = max(0, min(y, src_h - 1));

    if (pix_fmt == kFmtBgr24) {
        const uint8_t* p = plane0 + static_cast<size_t>(y) * pitch0 + x * 3;
        b = p[0] * (1.0f / 255.0f);
        g = p[1] * (1.0f / 255.0f);
        r = p[2] * (1.0f / 255.0f);
        return;
    }
    if (pix_fmt == kFmtRgb24) {
        const uint8_t* p = plane0 + static_cast<size_t>(y) * pitch0 + x * 3;
        r = p[0] * (1.0f / 255.0f);
        g = p[1] * (1.0f / 255.0f);
        b = p[2] * (1.0f / 255.0f);
        return;
    }
    if (pix_fmt == kFmtBgra32) {
        const uint8_t* p = plane0 + static_cast<size_t>(y) * pitch0 + x * 4;
        b = p[0] * (1.0f / 255.0f);
        g = p[1] * (1.0f / 255.0f);
        r = p[2] * (1.0f / 255.0f);
        return;
    }
    if (pix_fmt == kFmtGray8) {
        const uint8_t* p = plane0 + static_cast<size_t>(y) * pitch0 + x;
        r = g = b = p[0] * (1.0f / 255.0f);
        return;
    }
    if (pix_fmt == kFmtP010) {
        const auto* py = reinterpret_cast<const uint16_t*>(plane0 + static_cast<size_t>(y) * pitch0);
        const auto* puv = reinterpret_cast<const uint16_t*>(plane_uv + static_cast<size_t>(y >> 1) * pitch_uv);
        const int uv_x = (x >> 1) * 2;
        const float yn = py[x] * (1.0f / 65535.0f);
        const float un = puv[uv_x] * (1.0f / 65535.0f);
        const float vn = puv[uv_x + 1] * (1.0f / 65535.0f);
        yuv_to_rgb01(yn, un, vn, color_space, full_range, r, g, b);
        return;
    }

    // NV12 default
    const uint8_t* py = plane0 + static_cast<size_t>(y) * pitch0;
    const uint8_t* puv = plane_uv + static_cast<size_t>(y >> 1) * pitch_uv;
    const int uv_x = (x >> 1) * 2;
    const float yn = py[x] * (1.0f / 255.0f);
    const float un = puv[uv_x] * (1.0f / 255.0f);
    const float vn = puv[uv_x + 1] * (1.0f / 255.0f);
    yuv_to_rgb01(yn, un, vn, color_space, full_range, r, g, b);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

}  // namespace

extern "C" {

// ---------------------------------------------------------------------------
// 1. AnyRes 512x288 letterboxed/pillarboxed bilinear resize (RGB [0, 1] planar)
// ---------------------------------------------------------------------------
__global__ void sm_anyres_resize_512(
    const uint8_t* __restrict__ plane0,
    const uint8_t* __restrict__ plane_uv,
    int src_w, int src_h,
    int pitch0, int pitch_uv,
    int pix_fmt, int color_space, int full_range,
    int new_w, int new_h, int pad_x, int pad_y,
    float* __restrict__ canvas_512) {
    const int dx = blockIdx.x * blockDim.x + threadIdx.x;
    const int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= 512 || dy >= 288) {
        return;
    }

    const int plane_stride = 512 * 288;
    const int out_idx = dy * 512 + dx;

    if (dx < pad_x || dx >= pad_x + new_w || dy < pad_y || dy >= pad_y + new_h) {
        canvas_512[0 * plane_stride + out_idx] = 0.0f;
        canvas_512[1 * plane_stride + out_idx] = 0.0f;
        canvas_512[2 * plane_stride + out_idx] = 0.0f;
        return;
    }

    const float ax = static_cast<float>(dx - pad_x);
    const float ay = static_cast<float>(dy - pad_y);
    const float fx = fminf(fmaxf((ax + 0.5f) * (static_cast<float>(src_w) / static_cast<float>(new_w)) - 0.5f, 0.0f),
                           static_cast<float>(src_w - 1));
    const float fy = fminf(fmaxf((ay + 0.5f) * (static_cast<float>(src_h) / static_cast<float>(new_h)) - 0.5f, 0.0f),
                           static_cast<float>(src_h - 1));

    const int x0 = static_cast<int>(floorf(fx));
    const int y0 = static_cast<int>(floorf(fy));
    const int x1 = min(x0 + 1, src_w - 1);
    const int y1 = min(y0 + 1, src_h - 1);
    const float wx = fx - static_cast<float>(x0);
    const float wy = fy - static_cast<float>(y0);

    const int xs[2] = {x0, x1};
    const int ys[2] = {y0, y1};
    const float ws_x[2] = {1.0f - wx, wx};
    const float ws_y[2] = {1.0f - wy, wy};
    float acc_r = 0.0f;
    float acc_g = 0.0f;
    float acc_b = 0.0f;
    #pragma unroll 1
    for (int iy = 0; iy < 2; ++iy) {
        #pragma unroll 1
        for (int ix = 0; ix < 2; ++ix) {
            float sr = 0.0f, sg = 0.0f, sb = 0.0f;
            sample_pixel_rgb01(plane0, plane_uv, xs[ix], ys[iy], src_w, src_h,
                               pitch0, pitch_uv, pix_fmt, color_space, full_range, sr, sg, sb);
            const float w = ws_x[ix] * ws_y[iy];
            acc_r += sr * w;
            acc_g += sg * w;
            acc_b += sb * w;
        }
    }

    canvas_512[0 * plane_stride + out_idx] = acc_r;
    canvas_512[1 * plane_stride + out_idx] = acc_g;
    canvas_512[2 * plane_stride + out_idx] = acc_b;
}

// ---------------------------------------------------------------------------
// 2. Box-2x2 downsample 512x288 -> 256x144 luma + 144 global patches [144, 768]
// ---------------------------------------------------------------------------
__global__ void sm_box2x2_global_patches_and_luma(
    const float* __restrict__ canvas_512,
    float* __restrict__ luma_256,
    half* __restrict__ global_patches_f16) {
    const int gx = blockIdx.x * blockDim.x + threadIdx.x;
    const int gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= 256 || gy >= 144) {
        return;
    }

    const int plane_stride = 512 * 288;
    const int x0 = gx * 2;
    const int y0 = gy * 2;
    const int i00 = y0 * 512 + x0;
    const int i10 = i00 + 1;
    const int i01 = i00 + 512;
    const int i11 = i01 + 1;

    const float r = 0.25f * (canvas_512[i00] + canvas_512[i10] + canvas_512[i01] + canvas_512[i11]);
    const float g = 0.25f * (canvas_512[plane_stride + i00] + canvas_512[plane_stride + i10] +
                             canvas_512[plane_stride + i01] + canvas_512[plane_stride + i11]);
    const float b = 0.25f * (canvas_512[2 * plane_stride + i00] + canvas_512[2 * plane_stride + i10] +
                             canvas_512[2 * plane_stride + i01] + canvas_512[2 * plane_stride + i11]);

    luma_256[gy * 256 + gx] = 0.299f * r + 0.587f * g + 0.114f * b;

    const int patch_idx = (gy >> 4) * 16 + (gx >> 4);
    const int pix_in_patch = (gy & 15) * 16 + (gx & 15);
    half* patch_dst = global_patches_f16 + patch_idx * 768;
    patch_dst[0 * 256 + pix_in_patch] = __float2half(r * 2.0f - 1.0f);
    patch_dst[1 * 256 + pix_in_patch] = __float2half(g * 2.0f - 1.0f);
    patch_dst[2 * 256 + pix_in_patch] = __float2half(b * 2.0f - 1.0f);
}

// ---------------------------------------------------------------------------
// 3. Saliency Foveation: score 576 cells (32x18 of 16x16 on 512x288)
//    grid=(576, 1, 1), block=(16, 16, 1)
// ---------------------------------------------------------------------------
__global__ void sm_score_fovea_cells_576(
    const float* __restrict__ canvas_512,
    float* __restrict__ cell_scores_576) {
    __shared__ float s_luma[16][16];
    __shared__ float s_warp_sums[8];

    const int cell_idx = blockIdx.x;
    if (cell_idx >= 576) {
        return;
    }
    const int hy = cell_idx >> 5;   // / 32
    const int hx = cell_idx & 31;   // % 32
    const int tx = threadIdx.x;     // 0..15
    const int ty = threadIdx.y;     // 0..15

    const int px = hx * 16 + tx;
    const int py = hy * 16 + ty;
    const int plane_stride = 512 * 288;
    const int idx = py * 512 + px;

    const float r = canvas_512[0 * plane_stride + idx];
    const float g = canvas_512[1 * plane_stride + idx];
    const float b = canvas_512[2 * plane_stride + idx];
    const float luma = 0.299f * r + 0.587f * g + 0.114f * b;
    s_luma[ty][tx] = luma;
    __syncthreads();

    const int nx = min(tx + 1, 15);
    const int ny = min(ty + 1, 15);
    const float dlx = fabsf(s_luma[ty][nx] - luma);
    const float dly = fabsf(s_luma[ny][tx] - luma);
    const float sat = fmaxf(r, fmaxf(g, b)) - fminf(r, fminf(g, b));
    const float detail = dlx + dly + 0.5f * sat;

    const int tid = ty * 16 + tx;
    const float wsum = warp_reduce_sum(detail);
    if ((tid & 31) == 0) {
        s_warp_sums[tid >> 5] = wsum;
    }
    __syncthreads();

    if (tid < 8) {
        float total = s_warp_sums[tid];
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            total += __shfl_xor_sync(0xffu, total, offset);
        }
        if (tid == 0) {
            cell_scores_576[cell_idx] = total * (1.0f / 256.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Select Top-48 cells (descending score, tie-break smaller idx), sort
//    chosen 48 indices ascending, and extract 48 foveated patches [48, 768].
//    grid=(48, 1, 1), block=(256, 1, 1)
// ---------------------------------------------------------------------------
__global__ void sm_select_top48_and_extract(
    const float* __restrict__ canvas_512,
    const float* __restrict__ cell_scores_576,
    int32_t* __restrict__ out_top48_sorted_idx,
    half* __restrict__ out_fov_patches_f16) {
    __shared__ int s_chosen_idx[48];

    const int tid = threadIdx.x;
    if (tid == 0) {
        // Exact deterministic top-48 selection over 576 cells (descending score, tie-break smaller idx).
        uint32_t used_mask[18];
        #pragma unroll 1
        for (int i = 0; i < 18; ++i) {
            used_mask[i] = 0u;
        }
        #pragma unroll 1
        for (int k = 0; k < 48; ++k) {
            int best_i = -1;
            float best_s = -1.0e30f;
            #pragma unroll 1
            for (int i = 0; i < 576; ++i) {
                if ((used_mask[i >> 5] & (1u << (i & 31))) != 0u) {
                    continue;
                }
                const float s = cell_scores_576[i];
                if (best_i < 0 || s > best_s) {
                    best_s = s;
                    best_i = i;
                }
            }
            used_mask[best_i >> 5] |= (1u << (best_i & 31));
            s_chosen_idx[k] = best_i;
        }
        // Sort chosen 48 indices ascending (insertion sort on 48 ints).
        for (int i = 1; i < 48; ++i) {
            const int key = s_chosen_idx[i];
            int j = i - 1;
            while (j >= 0 && s_chosen_idx[j] > key) {
                s_chosen_idx[j + 1] = s_chosen_idx[j];
                --j;
            }
            s_chosen_idx[j + 1] = key;
        }
    }
    __syncthreads();

    const int slot = blockIdx.x;
    if (slot >= 48) {
        return;
    }
    const int cell_idx = s_chosen_idx[slot];
    if (tid == 0) {
        out_top48_sorted_idx[slot] = cell_idx;
    }

    const int hy = cell_idx >> 5;
    const int hx = cell_idx & 31;
    const int py = tid >> 4;
    const int px = tid & 15;
    const int plane_stride = 512 * 288;
    const int src_idx = (hy * 16 + py) * 512 + (hx * 16 + px);

    const float r = canvas_512[0 * plane_stride + src_idx];
    const float g = canvas_512[1 * plane_stride + src_idx];
    const float b = canvas_512[2 * plane_stride + src_idx];

    half* dst = out_fov_patches_f16 + slot * 768;
    dst[0 * 256 + tid] = __float2half(r * 2.0f - 1.0f);
    dst[1 * 256 + tid] = __float2half(g * 2.0f - 1.0f);
    dst[2 * 256 + tid] = __float2half(b * 2.0f - 1.0f);
}

// ---------------------------------------------------------------------------
// 5. Compute Motion 4-Vector m[0..3] from 256x144 luma (L_prev, L_t, L_next)
//    grid=(1, 1, 1), block=(256, 1, 1)
// ---------------------------------------------------------------------------
__global__ void sm_compute_motion_vec4(
    const float* __restrict__ luma_prev,
    const float* __restrict__ luma_curr,
    const float* __restrict__ luma_next,
    half* __restrict__ out_motion_f16) {
    __shared__ double s_acc[5][8];

    const int tid = threadIdx.x;
    double sum_m0 = 0.0;
    double sum_m1 = 0.0;
    double sum_gt = 0.0;
    double sum_gp = 0.0;
    double sum_gn = 0.0;

    constexpr int kPixels = 256 * 144;
    #pragma unroll 1
    for (int idx = tid; idx < kPixels; idx += 256) {
        const int y = idx >> 8;
        const int x = idx & 255;
        const int nx = min(x + 1, 255);
        const int ny = min(y + 1, 143);
        const int idx_rx = y * 256 + nx;
        const int idx_dy = ny * 256 + x;

        const float lt = luma_curr[idx];
        const float lp = luma_prev[idx];
        const float ln = luma_next[idx];

        sum_m0 += static_cast<double>(fabsf(lt - lp));
        sum_m1 += static_cast<double>(fabsf(ln - lt));
        sum_gt += static_cast<double>(fabsf(luma_curr[idx_rx] - lt) + fabsf(luma_curr[idx_dy] - lt));
        sum_gp += static_cast<double>(fabsf(luma_prev[idx_rx] - lp) + fabsf(luma_prev[idx_dy] - lp));
        sum_gn += static_cast<double>(fabsf(luma_next[idx_rx] - ln) + fabsf(luma_next[idx_dy] - ln));
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    double vals[5] = {sum_m0, sum_m1, sum_gt, sum_gp, sum_gn};
    #pragma unroll 1
    for (int c = 0; c < 5; ++c) {
        double v = vals[c];
        #pragma unroll 1
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, offset);
        }
        if (lane == 0) {
            s_acc[c][warp] = v;
        }
    }
    __syncthreads();

    if (tid == 0) {
        double tot[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        #pragma unroll 1
        for (int w = 0; w < 8; ++w) {
            #pragma unroll 1
            for (int c = 0; c < 5; ++c) {
                tot[c] += s_acc[c][w];
            }
        }
        constexpr double kInvN = 1.0 / static_cast<double>(kPixels);
        const float m0 = static_cast<float>(tot[0] * kInvN);
        const float m1 = static_cast<float>(tot[1] * kInvN);
        const float gt = static_cast<float>(tot[2] * kInvN);
        const float gp = static_cast<float>(tot[3] * kInvN);
        const float gn = static_cast<float>(tot[4] * kInvN);
        const float m2 = gt - 0.5f * (gp + gn);
        const float m3 = gt;

        out_motion_f16[0] = __float2half(m0);
        out_motion_f16[1] = __float2half(m1);
        out_motion_f16[2] = __float2half(m2);
        out_motion_f16[3] = __float2half(m3);
    }
}

// ---------------------------------------------------------------------------
// 6. Tensor-Core WMMA Linear Layer (SM >= 8.0, 16x16x16 FP16->FP32 MMA):
//    Y[M, N] = epilogue(X[M, K] @ W[N, K]^T + bias[N], residual[M, N])
//    Requires: K % 16 == 0, N % 16 == 0. M can be any positive integer!
//    epilogue_mode: 0 = identity, 1 = GELU_tanh, 2 = add residual[M, N]
//    grid=(ceil_div(N, 32), ceil_div(M, 32), 1), block=(128, 1, 1) [4 warps]
// ---------------------------------------------------------------------------
__global__ void sm_wmma_linear_f16(
    const half* __restrict__ X,
    const half* __restrict__ W,
    const half* __restrict__ bias,
    const half* __restrict__ residual,
    half* __restrict__ Y,
    int M, int N, int K,
    int epilogue_mode) {
    constexpr int kSkew = 8;
    __shared__ half sA[32][32 + kSkew];
    __shared__ half sB[32][32 + kSkew];
    __shared__ float sC[4][256];

    const int tid = threadIdx.x;          // 0..127
    const int warp_id = tid >> 5;         // 0..3
    const int warp_m = warp_id >> 1;      // 0..1
    const int warp_n = warp_id & 1;       // 0..1

    const int block_m = blockIdx.y * 32;
    const int block_n = blockIdx.x * 32;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int k0 = 0; k0 < K; k0 += 32) {
        // 128 threads load 32x32 = 1024 half elements for sA and sB (8 elements/thread).
        #pragma unroll 1
        for (int idx = tid; idx < 1024; idx += 128) {
            const int r = idx >> 5;
            const int c = idx & 31;
            const int gm = block_m + r;
            const int gk = k0 + c;
            sA[r][c] = (gm < M && gk < K) ? X[static_cast<size_t>(gm) * K + gk]
                                          : __float2half(0.0f);

            const int gn = block_n + r;
            sB[r][c] = (gn < N && gk < K) ? W[static_cast<size_t>(gn) * K + gk]
                                          : __float2half(0.0f);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            if (k0 + ks < K) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
                wmma::load_matrix_sync(a_frag, &sA[warp_m * 16][ks], 32 + kSkew);
                wmma::load_matrix_sync(b_frag, &sB[warp_n * 16][ks], 32 + kSkew);
                wmma::mma_sync(acc, a_frag, b_frag, acc);
            }
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(sC[warp_id], acc, 16, wmma::mem_row_major);
    __syncthreads();

    const int lane = tid & 31;
    const int base_m = block_m + warp_m * 16;
    const int base_n = block_n + warp_n * 16;

    #pragma unroll 1
    for (int idx = lane; idx < 256; idx += 32) {
        const int rm = idx >> 4;
        const int rn = idx & 15;
        const int gm = base_m + rm;
        const int gn = base_n + rn;
        if (gm < M && gn < N) {
            float v = sC[warp_id][idx];
            if (bias != nullptr) {
                v += __half2float(bias[gn]);
            }
            if (epilogue_mode == 1) {
                v = gelu_tanh_f32(v);
            } else if (epilogue_mode == 2 && residual != nullptr) {
                v += __half2float(residual[static_cast<size_t>(gm) * N + gn]);
            }
            Y[static_cast<size_t>(gm) * N + gn] = __float2half(v);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. General Small/Narrow Linear Layer (for K=2, K=4, N=1, N=3, or M=1 GEMV):
//    Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]
//    out_f32 != nullptr writes float*, out_f16 != nullptr writes half*
//    grid=(N, M, 1), block=(32, 1, 1) [1 warp per (m, n) output element]
// ---------------------------------------------------------------------------
__global__ void sm_small_linear_f16(
    const half* __restrict__ X,
    const half* __restrict__ W,
    const half* __restrict__ bias,
    half* __restrict__ out_f16,
    float* __restrict__ out_f32,
    int M, int N, int K,
    int apply_sigmoid) {
    const int n = blockIdx.x;
    const int m = blockIdx.y;
    if (m >= M || n >= N) {
        return;
    }

    const int lane = threadIdx.x;
    const half* x_row = X + static_cast<size_t>(m) * K;
    const half* w_row = W + static_cast<size_t>(n) * K;

    float sum = 0.0f;
    for (int k = lane; k < K; k += 32) {
        sum += __half2float(x_row[k]) * __half2float(w_row[k]);
    }
    sum = warp_reduce_sum(sum);

    if (lane == 0) {
        if (bias != nullptr) {
            sum += __half2float(bias[n]);
        }
        if (apply_sigmoid != 0) {
            sum = sigmoid_f32(sum);
        }
        const size_t idx = static_cast<size_t>(m) * N + n;
        if (out_f16 != nullptr) {
            out_f16[idx] = __float2half(sum);
        }
        if (out_f32 != nullptr) {
            out_f32[idx] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// 8. LayerNorm (eps = 1e-5f, FP32 mean/variance):
//    grid=(M, 1, 1), block=(256, 1, 1)
// ---------------------------------------------------------------------------
__global__ void sm_layernorm_f16(
    const half* __restrict__ X,
    const half* __restrict__ gamma,
    const half* __restrict__ beta,
    half* __restrict__ Y,
    int M, int D) {
    __shared__ float s_sum[8];
    __shared__ float s_mean;
    __shared__ float s_inv_std;

    const int m = blockIdx.x;
    if (m >= M) {
        return;
    }
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const half* x_row = X + static_cast<size_t>(m) * D;
    half* y_row = Y + static_cast<size_t>(m) * D;

    float local_sum = 0.0f;
    for (int j = tid; j < D; j += 256) {
        local_sum += __half2float(x_row[j]);
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) {
        s_sum[warp] = local_sum;
    }
    __syncthreads();

    if (tid < 8) {
        float tot = s_sum[tid];
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            tot += __shfl_xor_sync(0xffu, tot, offset);
        }
        if (tid == 0) {
            s_mean = tot / static_cast<float>(D);
        }
    }
    __syncthreads();

    const float mean = s_mean;
    float local_var = 0.0f;
    for (int j = tid; j < D; j += 256) {
        const float diff = __half2float(x_row[j]) - mean;
        local_var += diff * diff;
    }
    local_var = warp_reduce_sum(local_var);
    if (lane == 0) {
        s_sum[warp] = local_var;
    }
    __syncthreads();

    if (tid < 8) {
        float tot = s_sum[tid];
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            tot += __shfl_xor_sync(0xffu, tot, offset);
        }
        if (tid == 0) {
            s_inv_std = rsqrtf(tot / static_cast<float>(D) + 1.0e-5f);
        }
    }
    __syncthreads();

    const float inv_std = s_inv_std;
    for (int j = tid; j < D; j += 256) {
        const float norm = (__half2float(x_row[j]) - mean) * inv_std;
        const float out = norm * __half2float(gamma[j]) + __half2float(beta[j]);
        y_row[j] = __float2half(out);
    }
}

// ---------------------------------------------------------------------------
// 9. Assemble Vision 194 Tokens [194, d_model]:
//    tok[0] = cls_strike + motion_proj_out
//    tok[1] = cls_sem
//    tok[2..145] = global_proj[0..143] + global_pos[0..143]
//    tok[146..193] = fov_proj[0..47] + fov_pos[top48_idx[0..47]]
//    grid=(194, 1, 1), block=(256, 1, 1)
// ---------------------------------------------------------------------------
__global__ void sm_assemble_vis_tokens(
    const half* __restrict__ cls_strike,
    const half* __restrict__ cls_sem,
    const half* __restrict__ motion_proj_out,
    const half* __restrict__ global_proj,
    const half* __restrict__ global_pos,
    const half* __restrict__ fov_proj,
    const half* __restrict__ fov_pos,
    const int32_t* __restrict__ top48_idx,
    half* __restrict__ out_vis_tokens,
    int D) {
    const int t = blockIdx.x;
    if (t >= 194) {
        return;
    }
    half* dst = out_vis_tokens + static_cast<size_t>(t) * D;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        float v = 0.0f;
        if (t == 0) {
            v = __half2float(cls_strike[j]) + __half2float(motion_proj_out[j]);
        } else if (t == 1) {
            v = __half2float(cls_sem[j]);
        } else if (t < 146) {
            const int gp = t - 2;
            v = __half2float(global_proj[static_cast<size_t>(gp) * D + j]) +
                __half2float(global_pos[static_cast<size_t>(gp) * D + j]);
        } else {
            const int fp = t - 146;
            const int cell = max(0, min(top48_idx[fp], 575));
            v = __half2float(fov_proj[static_cast<size_t>(fp) * D + j]) +
                __half2float(fov_pos[static_cast<size_t>(cell) * D + j]);
        }
        dst[j] = __float2half(v);
    }
}

// ---------------------------------------------------------------------------
// 10. Assemble Text Tokens [S, d_model] = tok_embed[id] + txt_pos[t]
//     grid=(S, 1, 1), block=(256, 1, 1)
// ---------------------------------------------------------------------------
__global__ void sm_assemble_txt_tokens(
    const int32_t* __restrict__ token_ids,
    const half* __restrict__ tok_embed,
    const half* __restrict__ txt_pos,
    half* __restrict__ out_txt_tokens,
    int S, int vocab_size, int D) {
    const int t = blockIdx.x;
    if (t >= S) {
        return;
    }
    const int tok_id = max(0, min(token_ids[t], vocab_size - 1));
    const half* emb_row = tok_embed + static_cast<size_t>(tok_id) * D;
    const half* pos_row = txt_pos + static_cast<size_t>(t) * D;
    half* dst = out_txt_tokens + static_cast<size_t>(t) * D;

    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        dst[j] = __float2half(__half2float(emb_row[j]) + __half2float(pos_row[j]));
    }
}

// ---------------------------------------------------------------------------
// 11. FlashAttention-2 Online-Softmax Kernel (head_dim == 64):
//     Supports both packed QKV (is_cross == 0: qkv [S, 3*D]) and separate
//     Q [S_q, D], K [S_kv, D], V [S_kv, D] (is_cross == 1).
//     Optional token_ids [S_kv]: masks key j with -1e4f iff token_ids[j] == 0.
//     grid=(S_q, n_heads, 1), block=(64, 1, 1)
// ---------------------------------------------------------------------------
__global__ void sm_flash_attention_h64(
    const half* __restrict__ q_or_qkv,
    const half* __restrict__ k_sep,
    const half* __restrict__ v_sep,
    const int32_t* __restrict__ pad_token_ids,
    half* __restrict__ attn_out,
    int S_q, int S_kv, int n_heads, int is_cross) {
    constexpr int kTileKv = 32;
    __shared__ half sK[kTileKv][64];
    __shared__ half sV[kTileKv][64];
    __shared__ int sPad[kTileKv];
    __shared__ float sHalfDot[2];

    const int q_idx = blockIdx.x;
    const int h_idx = blockIdx.y;
    const int d = threadIdx.x;  // 0..63
    if (q_idx >= S_q || h_idx >= n_heads) {
        return;
    }

    const int D = n_heads * 64;
    const float scale = 0.125f;  // 1 / sqrt(64)

    const half* q_ptr = (is_cross != 0)
                            ? (q_or_qkv + static_cast<size_t>(q_idx) * D + h_idx * 64)
                            : (q_or_qkv + static_cast<size_t>(q_idx) * (3 * D) + h_idx * 64);
    const float q_val = __half2float(q_ptr[d]) * scale;

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    float acc_o = 0.0f;

    const int warp_id = d >> 5;   // 0 or 1
    const int lane = d & 31;

    #pragma unroll 1
    for (int kv_base = 0; kv_base < S_kv; kv_base += kTileKv) {
        const int tile_len = min(kTileKv, S_kv - kv_base);
        #pragma unroll 1
        for (int t = 0; t < tile_len; ++t) {
            const int kv_idx = kv_base + t;
            const half* k_row = (is_cross != 0)
                                    ? (k_sep + static_cast<size_t>(kv_idx) * D + h_idx * 64)
                                    : (q_or_qkv + static_cast<size_t>(kv_idx) * (3 * D) + D + h_idx * 64);
            const half* v_row = (is_cross != 0)
                                    ? (v_sep + static_cast<size_t>(kv_idx) * D + h_idx * 64)
                                    : (q_or_qkv + static_cast<size_t>(kv_idx) * (3 * D) + 2 * D + h_idx * 64);
            sK[t][d] = k_row[d];
            sV[t][d] = v_row[d];
        }
        if (d < tile_len) {
            sPad[d] = (pad_token_ids != nullptr && pad_token_ids[kv_base + d] == 0) ? 1 : 0;
        }
        __syncthreads();

        #pragma unroll 1
        for (int t = 0; t < tile_len; ++t) {
            float partial = q_val * __half2float(sK[t][d]);
            partial = warp_reduce_sum(partial);
            if (lane == 0) {
                sHalfDot[warp_id] = partial;
            }
            __syncthreads();

            float score = sHalfDot[0] + sHalfDot[1];
            if (sPad[t] != 0) {
                score += -1.0e4f;
            }

            const float m_new = fmaxf(m_i, score);
            const float alpha = expf(m_i - m_new);
            const float beta = expf(score - m_new);
            acc_o = acc_o * alpha + beta * __half2float(sV[t][d]);
            l_i = l_i * alpha + beta;
            m_i = m_new;
            __syncthreads();
        }
    }

    const float inv_l = 1.0f / fmaxf(l_i, 1.0e-20f);
    attn_out[static_cast<size_t>(q_idx) * D + h_idx * 64 + d] = __float2half(acc_o * inv_l);
}

// ---------------------------------------------------------------------------
// 12. L2 Normalize 512-D semantic vector (FP16 in -> FP32 unit vector out)
//     grid=(1, 1, 1), block=(256, 1, 1)
// ---------------------------------------------------------------------------
__global__ void sm_l2_normalize_512_to_f32(
    const half* __restrict__ in_f16,
    float* __restrict__ out_f32) {
    __shared__ float s_sum[8];
    __shared__ float s_inv_norm;

    const int tid = threadIdx.x;
    const float v0 = __half2float(in_f16[tid]);
    const float v1 = __half2float(in_f16[tid + 256]);
    float sq = v0 * v0 + v1 * v1;
    sq = warp_reduce_sum(sq);

    if ((tid & 31) == 0) {
        s_sum[tid >> 5] = sq;
    }
    __syncthreads();

    if (tid < 8) {
        float tot = s_sum[tid];
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            tot += __shfl_xor_sync(0xffu, tot, offset);
        }
        if (tid == 0) {
            s_inv_norm = (tot > 1.0e-24f) ? rsqrtf(tot) : 0.0f;
        }
    }
    __syncthreads();

    const float inv = s_inv_norm;
    out_f32[tid] = v0 * inv;
    out_f32[tid + 256] = v1 * inv;
}

// ---------------------------------------------------------------------------
// 13. Convert FP16 vector <-> FP32 vector + Temporal Bi-Mamba Stem & Ops
// ---------------------------------------------------------------------------
__global__ void sm_f16_to_f32(const half* __restrict__ src, float* __restrict__ dst, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __half2float(src[idx]);
    }
}

__global__ void sm_f32_to_f16(const float* __restrict__ src, half* __restrict__ dst, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2half(src[idx]);
    }
}

__global__ void sm_add_inplace_f16(half* __restrict__ dst, const half* __restrict__ addend, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2half(__half2float(dst[idx]) + __half2float(addend[idx]));
    }
}

__global__ void sm_flip_seq_f16(
    const half* __restrict__ src,
    half* __restrict__ dst,
    int T, int D) {
    const int t = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T && j < D) {
        dst[static_cast<size_t>(T - 1 - t) * D + j] = src[static_cast<size_t>(t) * D + j];
    }
}

// Depthwise 1D Conv (kernel=3, symmetric zero pad=1) + SiLU over x chunk [0..d_in) of xz [T, 2*d_in]
// grid=(ceil_div(d_in, 256), T, 1), block=(256, 1, 1)
__global__ void sm_mamba_conv1d_silu(
    const half* __restrict__ xz,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,
    half* __restrict__ out_xc,
    int T, int d_in) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= d_in || t >= T) {
        return;
    }

    const size_t row_stride = static_cast<size_t>(2 * d_in);
    const float xm1 = (t > 0) ? __half2float(xz[static_cast<size_t>(t - 1) * row_stride + c]) : 0.0f;
    const float x0 = __half2float(xz[static_cast<size_t>(t) * row_stride + c]);
    const float xp1 = (t + 1 < T) ? __half2float(xz[static_cast<size_t>(t + 1) * row_stride + c]) : 0.0f;

    const half* w = conv_w + static_cast<size_t>(c) * 3;
    const float conv = xm1 * __half2float(w[0]) + x0 * __half2float(w[1]) + xp1 * __half2float(w[2]) +
                       __half2float(conv_b[c]);
    out_xc[static_cast<size_t>(t) * d_in + c] = __float2half(silu_f32(conv));
}

// Mamba Selective Scan (d_state = 16):
//   is_bwd == 0: writes y_fwd[t, c] = y * silu(z)
//   is_bwd == 1: writes y_buf[T - 1 - t, c] = 0.5f * (y_buf[T - 1 - t, c] + y * silu(z))
// grid=(ceil_div(d_in, 128), 1, 1), block=(128, 1, 1)
__global__ void sm_mamba_selective_scan(
    const half* __restrict__ xz,
    const half* __restrict__ xc,
    const half* __restrict__ ssm_out,
    const half* __restrict__ A_log,
    const half* __restrict__ D_vec,
    half* __restrict__ y_buf,
    int T, int d_in, int is_bwd) {
    __shared__ float s_BC[32];

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int tid = threadIdx.x;
    const bool valid_c = (c < d_in);

    float A_reg[16];
    float state[16];
    float D_reg = 0.0f;

    if (valid_c) {
        const half* a_row = A_log + static_cast<size_t>(c) * 16;
        #pragma unroll 1
        for (int s = 0; s < 16; ++s) {
            A_reg[s] = -expf(__half2float(a_row[s]));
            state[s] = 0.0f;
        }
        D_reg = __half2float(D_vec[c]);
    }

    const size_t ssm_stride = static_cast<size_t>(d_in + 32);
    const size_t xz_stride = static_cast<size_t>(2 * d_in);

    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        if (tid < 32) {
            s_BC[tid] = __half2float(ssm_out[static_cast<size_t>(t) * ssm_stride + d_in + tid]);
        }
        __syncthreads();

        if (valid_c) {
            const float dt_raw = __half2float(ssm_out[static_cast<size_t>(t) * ssm_stride + c]);
            const float dt = softplus_f32(dt_raw);
            const float x_val = __half2float(xc[static_cast<size_t>(t) * d_in + c]);

            float y = D_reg * x_val;
            #pragma unroll 1
            for (int s = 0; s < 16; ++s) {
                state[s] = expf(dt * A_reg[s]) * state[s] + (dt * s_BC[s]) * x_val;
                y += state[s] * s_BC[16 + s];
            }

            const float z_val = __half2float(xz[static_cast<size_t>(t) * xz_stride + d_in + c]);
            const float y_dir = y * silu_f32(z_val);

            if (is_bwd == 0) {
                y_buf[static_cast<size_t>(t) * d_in + c] = __float2half(y_dir);
            } else {
                const size_t dst_idx = static_cast<size_t>(T - 1 - t) * d_in + c;
                const float y_fwd = __half2float(y_buf[dst_idx]);
                y_buf[dst_idx] = __float2half(0.5f * (y_fwd + y_dir));
            }
        }
        __syncthreads();
    }
}

}  // extern "C"
