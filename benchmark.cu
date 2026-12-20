#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>
#include <string>
#include <functional>
#include <filesystem>

#include "project/kernels/matmul_baseline.cuh"
#include "project/benchmark/workloads.h"
#include "project/benchmark/correctness.h"
#include "project/benchmark/timing.cuh"

// ----------------------------------------------------------------------------
// Kernel registry

using KernelFunction = std::function<void(
    float *, const float *, const float *, const float *,
    int, int, int, int)>;

struct Kernel
{
    std::string name;
    KernelFunction launch;
};

std::vector<Kernel> get_kernels()
{
    return {
        {"baseline", matmul_forward4}

        // Future implementations:
        // {"opt1", matmul_optimized1},
        // {"cublas", matmul_cublas},
        // {"cublaslt", matmul_cublaslt}
    };
}

// ----------------------------------------------------------------------------
// Command-line arguments

struct Options
{
    std::string kernel = "baseline";
    std::string workload = "dev";
    std::string output = "project/results/benchmarks.csv";

    bool profile = false;
};

Options parse_arguments(int argc, char **argv)
{
    Options options;

    for (int i = 1; i < argc; i++)
    {
        std::string arg = argv[i];

        if (arg == "--kernel" && i + 1 < argc)
            options.kernel = argv[++i];

        else if (arg == "--workload" && i + 1 < argc)
            options.workload = argv[++i];

        else if (arg == "--output" && i + 1 < argc)
            options.output = argv[++i];

        else if (arg == "--profile")
            options.profile = true;

        else if (arg == "--help")
        {
            std::cout
                << "Usage: ./matmul_bench [options]\n"
                << "  --kernel baseline|all\n"
                << "  --workload dev|all|<workload_id>\n"
                << "  --output <csv_path>\n"
                << "  --profile\n";

            exit(EXIT_SUCCESS);
        }
        else
        {
            std::cerr << "Invalid argument: " << arg << "\n";
            exit(EXIT_FAILURE);
        }
    }

    return options;
}

// ----------------------------------------------------------------------------
// Workload identification

std::string workload_id(const Workload &w)
{
    return w.name + "_" + std::to_string(w.M());
}

// ----------------------------------------------------------------------------
// CSV export

void save_result(
    const std::string &path,
    const Kernel &kernel,
    const Workload &w,
    const CorrectnessResult &correctness,
    const TimingResult &timing)
{
    std::filesystem::path file_path(path);

    if (file_path.has_parent_path())
    {
        std::filesystem::create_directories(
            file_path.parent_path());
    }

    bool write_header =
        !std::filesystem::exists(file_path) ||
        std::filesystem::file_size(file_path) == 0;

    std::ofstream file(path, std::ios::app);

    if (!file)
    {
        std::cerr << "Could not open: " << path << "\n";
        exit(EXIT_FAILURE);
    }

    if (write_header)
    {
        file << "kernel,workload,B,T,M,K,N,"
             << "median_ms,mean_ms,stddev_ms,"
             << "min_ms,max_ms,gflops,"
             << "max_abs_error,rmse,failed_elements,passed,"
             << "run1_ms,run2_ms,run3_ms,run4_ms,run5_ms\n";
    }

    file << std::setprecision(10)
         << kernel.name << ","
         << workload_id(w) << ","
         << w.B << ","
         << w.T << ","
         << w.M() << ","
         << w.K() << ","
         << w.N() << ","
         << timing.median_ms << ","
         << timing.mean_ms << ","
         << timing.stddev_ms << ","
         << timing.min_ms << ","
         << timing.max_ms << ","
         << calculate_gflops(w.flops(), timing.median_ms) << ","
         << correctness.max_abs_error << ","
         << correctness.rmse << ","
         << correctness.failed_elements << ","
         << correctness.passed;

    for (double time : timing.run_times)
        file << "," << time;

    file << "\n";
}

// ----------------------------------------------------------------------------
// Execute one workload for all selected kernels

bool run_workload(
    const Workload &w,
    const std::vector<Kernel> &kernels,
    const Options &options)
{
    std::cout << "\n========================================\n"
              << "Workload: " << workload_id(w) << "\n"
              << "M=" << w.M()
              << ", K=" << w.K()
              << ", N=" << w.N() << "\n"
              << "========================================\n";

    size_t inp_size = (size_t)w.M() * w.K();
    size_t weight_size = (size_t)w.N() * w.K();
    size_t bias_size = w.N();
    size_t out_size = (size_t)w.M() * w.N();

    // ------------------------------------------------------------------------
    // Host memory and reproducible input generation

    std::vector<float> h_inp(inp_size);
    std::vector<float> h_weight(weight_size);
    std::vector<float> h_bias(bias_size);

    std::vector<float> h_out;
    std::vector<float> h_reference;

    std::mt19937 generator(RANDOM_SEED);

    initialize_random(h_inp, generator);
    initialize_random(h_weight, generator);
    initialize_random(h_bias, generator);

    // ------------------------------------------------------------------------
    // Device memory allocation

    float *d_inp, *d_weight, *d_bias, *d_out;

    cudaCheck(cudaMalloc(&d_inp, inp_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_weight, weight_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_bias, bias_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_out, out_size * sizeof(float)));

    cudaCheck(cudaMemcpy(
        d_inp, h_inp.data(),
        inp_size * sizeof(float),
        cudaMemcpyHostToDevice));

    cudaCheck(cudaMemcpy(
        d_weight, h_weight.data(),
        weight_size * sizeof(float),
        cudaMemcpyHostToDevice));

    cudaCheck(cudaMemcpy(
        d_bias, h_bias.data(),
        bias_size * sizeof(float),
        cudaMemcpyHostToDevice));

    // ------------------------------------------------------------------------
    // Compute CPU reference once per workload

    if (!options.profile)
    {
        h_out.resize(out_size);
        h_reference.resize(out_size);

        std::cout << "Computing CPU reference...\n";

        matmul_forward_cpu(
            h_reference.data(),
            h_inp.data(),
            h_weight.data(),
            h_bias.data(),
            w.B, w.T, w.C, w.OC);
    }

    // ------------------------------------------------------------------------
    // Evaluate each selected kernel

    bool all_passed = true;

    for (const Kernel &kernel : kernels)
    {
        std::cout << "\nKernel: " << kernel.name << "\n";

        auto launch = [&]()
        {
            kernel.launch(
                d_out, d_inp, d_weight, d_bias,
                w.B, w.T, w.C, w.OC);
        };

        // Profiling mode: only one kernel execution
        if (options.profile)
        {
            launch();
            cudaCheck(cudaDeviceSynchronize());
            continue;
        }

        // --------------------------------------------------------------------
        // Correctness verification

        // Initialize output to NaN to detect unwritten elements.
        cudaCheck(cudaMemset(
            d_out, 0xFF, out_size * sizeof(float)));

        launch();
        cudaCheck(cudaDeviceSynchronize());

        cudaCheck(cudaMemcpy(
            h_out.data(), d_out,
            out_size * sizeof(float),
            cudaMemcpyDeviceToHost));

        CorrectnessResult correctness = validate_output(
            h_out.data(),
            h_reference.data(),
            out_size);

        std::cout << "Correctness: "
                  << (correctness.passed ? "PASS" : "FAIL")
                  << "\n";

        std::cout << "Max absolute error: "
                  << correctness.max_abs_error << "\n";

        std::cout << "RMSE: "
                  << correctness.rmse << "\n";

        std::cout << "Failed elements: "
                  << correctness.failed_elements << "\n";

        if (!correctness.passed)
        {
            std::cerr << "Skipping timing: incorrect output.\n";
            all_passed = false;
            continue;
        }

        // --------------------------------------------------------------------
        // Performance evaluation

        TimingResult timing = benchmark_kernel(launch);

        double gflops = calculate_gflops(
            w.flops(), timing.median_ms);

        std::cout << std::fixed << std::setprecision(6)
                  << "Median: " << timing.median_ms << " ms\n"
                  << "Mean:   " << timing.mean_ms << " ms\n"
                  << "Stddev: " << timing.stddev_ms << " ms\n"
                  << "GFLOP/s: " << gflops << "\n"
                  << std::defaultfloat;

        save_result(
            options.output,
            kernel, w,
            correctness, timing);
    }

    // ------------------------------------------------------------------------
    // Cleanup

    cudaCheck(cudaFree(d_inp));
    cudaCheck(cudaFree(d_weight));
    cudaCheck(cudaFree(d_bias));
    cudaCheck(cudaFree(d_out));

    return all_passed;
}

// ----------------------------------------------------------------------------
// Main

int main(int argc, char **argv)
{
    Options options = parse_arguments(argc, argv);

    // Select kernels
    std::vector<Kernel> kernels;

    for (const Kernel &kernel : get_kernels())
    {
        if (options.kernel == "all" ||
            options.kernel == kernel.name)
        {
            kernels.push_back(kernel);
        }
    }

    if (kernels.empty())
    {
        std::cerr << "Unknown kernel: "
                  << options.kernel << "\n";
        return EXIT_FAILURE;
    }

    // Select workloads
    std::vector<Workload> workloads;

    if (options.workload == "all")
    {
        workloads = get_workloads();
    }
    else if (options.workload == "dev")
    {
        workloads = get_development_workloads();
    }
    else
    {
        for (const Workload &w : get_workloads())
        {
            if (workload_id(w) == options.workload)
                workloads.push_back(w);
        }
    }

    if (workloads.empty())
    {
        std::cerr << "Unknown workload: "
                  << options.workload << "\n";
        return EXIT_FAILURE;
    }

    // Initialize CUDA context
    cudaCheck(cudaSetDevice(0));
    cudaCheck(cudaFree(0));

    std::cout << "Selected kernels: " << kernels.size() << "\n"
              << "Selected workloads: " << workloads.size() << "\n"
              << "Profiling mode: " << options.profile << "\n";

    // Run experiments
    bool all_passed = true;

    for (const Workload &w : workloads)
    {
        if (!run_workload(w, kernels, options))
            all_passed = false;
    }

    std::cout << "\nExperiments completed.\n";

    if (!options.profile)
        std::cout << "Results saved to: "
                  << options.output << "\n";

    return all_passed ? EXIT_SUCCESS : EXIT_FAILURE;
}