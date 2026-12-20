#pragma once

#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <cstddef>
#include "workloads.h"

// ----------------------------------------------------------------------------
// Correctness configuration

constexpr unsigned int RANDOM_SEED = 42;

constexpr double ABS_TOL = 1e-3;
constexpr double REL_TOL = 1e-4;

// ----------------------------------------------------------------------------
// Input generation

inline void initialize_random(
    std::vector<float> &data,
    std::mt19937 &generator)
{
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (float &value : data)
    {
        value = dist(generator);
    }
}

// ----------------------------------------------------------------------------
// CPU reference with FP64 accumulation

inline void matmul_forward_cpu(
    float *out,
    const float *inp,
    const float *weight,
    const float *bias,
    int B, int T, int C, int OC)
{
#pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++)
    {
        for (int t = 0; t < T; t++)
        {
            float *out_bt = out + (b * T + t) * OC;
            const float *inp_bt = inp + (b * T + t) * C;

            for (int o = 0; o < OC; o++)
            {
                double val = bias ? bias[o] : 0.0;
                const float *wrow = weight + o * C;

                for (int i = 0; i < C; i++)
                {
                    val += static_cast<double>(inp_bt[i]) * wrow[i];
                }

                out_bt[o] = static_cast<float>(val);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Correctness results

struct CorrectnessResult
{
    bool passed = true;

    double max_abs_error = 0.0;
    double rmse = 0.0;

    size_t failed_elements = 0;
};

// ----------------------------------------------------------------------------
// Output validation

inline CorrectnessResult validate_output(
    const float *output,
    const float *reference,
    size_t size)
{
    CorrectnessResult result;
    double squared_error_sum = 0.0;

    for (size_t i = 0; i < size; i++)
    {
        double actual = output[i];
        double expected = reference[i];

        if (!std::isfinite(actual) || !std::isfinite(expected))
        {
            result.passed = false;
            result.failed_elements++;

            result.max_abs_error = INFINITY;
            squared_error_sum = INFINITY;

            continue;
        }

        double error = std::abs(actual - expected);

        result.max_abs_error = std::max(result.max_abs_error, error);

        squared_error_sum += error * error;

        double tolerance = ABS_TOL + REL_TOL * std::abs(expected);

        if (error > tolerance)
        {
            result.passed = false;
            result.failed_elements++;
        }
    }

    result.rmse = size > 0
                      ? std::sqrt(squared_error_sum / size)
                      : 0.0;

    return result;
}