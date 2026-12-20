#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

// Integer ceiling division
inline int ceil_div(int a, int b)
{
    return (a + b - 1) / b;
}

// CUDA error checking
inline void cuda_check(cudaError_t error,
                       const char *file, int line)
{
    if (error != cudaSuccess)
    {
        fprintf(stderr, "[CUDA ERROR] at %s:%d:\n%s\n",
                file, line, cudaGetErrorString(error));

        exit(EXIT_FAILURE);
    }
}

#define cudaCheck(err) cuda_check((err), __FILE__, __LINE__)

// cuBLAS error checking
inline void cublas_check(cublasStatus_t status,
                         const char *file, int line)
{
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        fprintf(stderr, "[cuBLAS ERROR]: %d at %s:%d\n",
                status, file, line);

        exit(EXIT_FAILURE);
    }
}

#define cublasCheck(status) cublas_check((status), __FILE__, __LINE__)