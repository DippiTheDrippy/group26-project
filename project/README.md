# # GPT-2 Matrix Multiplication Optimization

This project investigates profiling-guided optimization of matrix multiplication in the FP32 implementation of GPT-2 in `llm.c`.

## Project Structure

| Directory | Description |
|---|---|
| `benchmark/` | Workload definitions, numerical correctness verification and timing utilities. |
| `kernels/` | Baseline and optimized CUDA kernel implementations, library implementations and shared utilities. |
| `results/` | Benchmark results in CSV format and Nsight profiling reports. |

The main experimental entry point, `benchmark.cu`, is located in the repository root.

## Compilation

From the repository root:

```bash
make benchmark
```

## Benchmarking

Run all 16 baseline workload configurations:

```bash
./matmul_bench --kernel baseline --workload all
```

Run the three representative development workloads:

```bash
./matmul_bench --kernel baseline --workload dev
```

Each configuration is evaluated using:

- 5 benchmark runs.
- 20 warm-up iterations per run.
- 100 timed executions per run.
- Median execution time, standard deviation and GFLOP/s.
- Numerical correctness against a CPU reference with FP64 accumulation and a fixed random seed.

## Profiling

Profile representative small, medium and large workloads using Nsight Compute:

```bash
mkdir -p project/results/profiling

for workload in Attention_128 QKV_2048 FFN_Expansion_8192; do
    ncu --set full \
        -o "project/results/profiling/baseline_${workload}" \
        ./matmul_bench --kernel baseline \
        --workload "$workload" --profile
done
```

Profiling is performed separately from benchmarking to identify hardware bottlenecks and guide kernel optimization.