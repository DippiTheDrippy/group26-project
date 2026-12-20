#pragma once

#include <vector>
#include <string>

struct Workload
{
    std::string name;

    int B;  // Batch size
    int T;  // Sequence length
    int C;  // Input channels
    int OC; // Output channels

    int M() const { return B * T; }
    int K() const { return C; }
    int N() const { return OC; }

    double flops() const
    {
        return 2.0 * M() * K() * N();
    }
};

// All 16 experimental configurations
inline std::vector<Workload> get_workloads()
{
    std::vector<Workload> workloads;

    const int batch_sizes[] = {1, 2, 4, 8};
    const int seq_lengths[] = {128, 256, 512, 1024};

    for (int i = 0; i < 4; i++)
    {
        int B = batch_sizes[i];
        int T = seq_lengths[i];

        workloads.push_back({"QKV", B, T, 768, 2304});
        workloads.push_back({"Attention", B, T, 768, 768});
        workloads.push_back({"FFN_Expansion", B, T, 768, 3072});
        workloads.push_back({"FFN_Contraction", B, T, 3072, 768});
    }

    return workloads;
}

// Representive workloads for iterative optimization
inline std::vector<Workload> get_development_workloads()
{
    return {
        {"Attention", 1, 128, 768, 768},
        {"QKV", 8, 512, 768, 2304},
        {"FFN_Expansion", 8, 1024, 768, 3072}};
}