#pragma once

#include "kernel_common.h"
#include <omp.h>

// ----------------------------------------------------------------------------
// Vectorized memory operations

__device__ inline float4 ld_vec(const float *address)
{
    return *reinterpret_cast<const float4 *>(address);
}

__device__ inline void st_vec(float *address, float4 val)
{
    *reinterpret_cast<float4 *>(address) = val;
}

// ----------------------------------------------------------------------------
// Original matmul kernel 4

__global__ void __launch_bounds__(16 * 16)
    matmul_forward_kernel4(
        float *out,
        const float *inp,
        const float *weight,
        const float *bias,
        int C, int OC)
{
    // Each thread handles 8x8 output elements.
    // Each block handles 128x128 output elements.

    int oc = 8 * (blockIdx.y * blockDim.y + threadIdx.y);

    __shared__ float lhs_s[128][32];
    __shared__ float rhs_s[128][32];

    inp += 128 * blockIdx.x * C;
    weight += 128 * blockIdx.y * C;
    out += 128 * blockIdx.x * OC + 128 * blockIdx.y;

    float vals[8][8] = {};

    if (bias != NULL)
    {
        for (int i = 0; i < 8; i++)
        {
            for (int j = 0; j < 8; j += 4)
            {
                float4 b = ld_vec(bias + oc + j);

                vals[i][j + 0] = b.x;
                vals[i][j + 1] = b.y;
                vals[i][j + 2] = b.z;
                vals[i][j + 3] = b.w;
            }
        }
    }

    int si_start = 4 * (16 * threadIdx.y + threadIdx.x);

    for (int so = 0; so < C; so += 32)
    {
        __syncthreads();

        int xmod8 = threadIdx.x % 8;
        int xby8 = threadIdx.x / 8;
        int xo = 4 * xmod8;

        for (int y = 2 * threadIdx.y + xby8;
             y < 128; y += 32)
        {
            st_vec(&lhs_s[y][xo],
                   ld_vec(inp + y * C + so + xo));

            st_vec(&rhs_s[y][xo],
                   ld_vec(weight + y * C + so + xo));
        }

        __syncthreads();

        for (int si = si_start; si < si_start + 32; si += 4)
        {
            float4 rhs[8];

            for (int u = 0; u < 8; ++u)
            {
                rhs[u] = ld_vec(
                    &rhs_s[u + 8 * threadIdx.y][si % 32]);
            }

            for (int ii = 0; ii < 8; ++ii)
            {
                float4 lhs = ld_vec(
                    &lhs_s[ii + 8 * threadIdx.x][si % 32]);

                for (int ji = 0; ji < 8; ++ji)
                {
                    vals[ii][ji] += lhs.x * rhs[ji].x;
                    vals[ii][ji] += lhs.y * rhs[ji].y;
                    vals[ii][ji] += lhs.z * rhs[ji].z;
                    vals[ii][ji] += lhs.w * rhs[ji].w;
                }
            }
        }
    }

    for (int i = 0; i < 8; ++i)
    {
        for (int j = 0; j < 8; j += 4)
        {
            float4 result;

            result.x = vals[i][j + 0];
            result.y = vals[i][j + 1];
            result.z = vals[i][j + 2];
            result.w = vals[i][j + 3];

            st_vec(
                out + (8 * threadIdx.x + i) * OC + 8 * threadIdx.y + j,
                result);
        }
    }
}

// ----------------------------------------------------------------------------
// Baseline kernel launcher

inline void matmul_forward4(
    float *out,
    const float *inp,
    const float *weight,
    const float *bias,
    int B, int T, int C, int OC)
{
    constexpr int sqrt_block_size = 16;

    // Original kernel does not handle partial tiles.
    if ((B * T) % 128 != 0 ||
        OC % 128 != 0 ||
        C % 32 != 0)
    {
        fprintf(stderr,
                "Unsupported matrix dimensions for kernel 4.\n");

        exit(EXIT_FAILURE);
    }

    dim3 gridDim(
        ceil_div(B * T, 8 * sqrt_block_size),
        ceil_div(OC, 8 * sqrt_block_size));

    dim3 blockDim(sqrt_block_size, sqrt_block_size);

    matmul_forward_kernel4<<<gridDim, blockDim>>>(
        out, inp, weight, bias, C, OC);

    cudaCheck(cudaGetLastError());
}