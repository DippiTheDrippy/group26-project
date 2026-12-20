#pragma once

#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>

#include "../kernels/kernel_common.h"

// ----------------------------------------------------------------------------
// Benchmark configuration

constexpr int WARMUP_ITERATIONS = 20;
constexpr int TIMED_ITERATIONS = 100;
constexpr int BENCHMARK_RUNS = 5;

// ----------------------------------------------------------------------------
// Benchmark results

struct TimingResult
{
    double median_ms = 0.0;
    double mean_ms = 0.0;
    double stddev_ms = 0.0;

    double min_ms = 0.0;
    double max_ms = 0.0;

    std::vector<double> run_times;
};

// ----------------------------------------------------------------------------
// Generic kernel benchmarking

template <typename KernelLauncher>
TimingResult benchmark_kernel(KernelLauncher launch)
{
    TimingResult result;

    cudaEvent_t start, stop;

    cudaCheck(cudaEventCreate(&start));
    cudaCheck(cudaEventCreate(&stop));

    for (int run = 0; run < BENCHMARK_RUNS; run++)
    {
        // Warm-up iterations
        for (int i = 0; i < WARMUP_ITERATIONS; i++)
            launch();

        cudaCheck(cudaDeviceSynchronize());

        // Start timing
        cudaCheck(cudaEventRecord(start));

        for (int i = 0; i < TIMED_ITERATIONS; i++)
            launch();

        // Stop timing
        cudaCheck(cudaEventRecord(stop));
        cudaCheck(cudaEventSynchronize(stop));

        float elapsed_ms = 0.0f;

        cudaCheck(cudaEventElapsedTime(
            &elapsed_ms, start, stop));

        double average_ms =
            static_cast<double>(elapsed_ms) / TIMED_ITERATIONS;

        result.run_times.push_back(average_ms);
    }

    cudaCheck(cudaEventDestroy(start));
    cudaCheck(cudaEventDestroy(stop));

    // Mean execution time
    result.mean_ms = std::accumulate(
                         result.run_times.begin(),
                         result.run_times.end(),
                         0.0) /
                     BENCHMARK_RUNS;

    // Sample standard deviation
    double variance = 0.0;

    for (double time : result.run_times)
    {
        double difference = time - result.mean_ms;
        variance += difference * difference;
    }

    result.stddev_ms =
        std::sqrt(variance / (BENCHMARK_RUNS - 1));

    // Median, minimum and maximum
    std::vector<double> sorted = result.run_times;

    std::sort(sorted.begin(), sorted.end());

    result.median_ms = sorted[BENCHMARK_RUNS / 2];
    result.min_ms = sorted.front();
    result.max_ms = sorted.back();

    return result;
}

// ----------------------------------------------------------------------------
// Performance metrics

inline double calculate_gflops(
    double flops,
    double time_ms)
{
    return flops / (time_ms * 1e6);
}

inline double calculate_speedup(
    double baseline_ms,
    double evaluated_ms)
{
    return baseline_ms / evaluated_ms;
}