/**
 * Measure ULP divergence between CPU and GPU expf/logf.
 *
 * For specific inputs relevant to the EML tree search, compare
 * what expf()/logf() produce on GPU vs what the host CPU computes.
 * The divergence explains why GPU f32 and CPU f32 give different
 * results for the same tree.
 *
 * Build: nvcc -O3 -o ulp_divergence analysis/ulp_divergence.cu
 * Run:   ./ulp_divergence
 */

#include <cstdio>
#include <cmath>
#include <cstdint>

// Reinterpret f32 as u32 for ULP comparison
__host__ __device__ uint32_t f32_bits(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return bits;
}

__host__ __device__ int32_t ulp_diff(float a, float b) {
    int32_t ai = (int32_t)f32_bits(a);
    int32_t bi = (int32_t)f32_bits(b);
    if (ai < 0) ai = (int32_t)0x80000000 - ai;
    if (bi < 0) bi = (int32_t)0x80000000 - bi;
    return ai - bi;
}

// GPU kernel: evaluate exp and log at test points, store results
__global__ void eval_math(
    const float* __restrict__ inputs,
    float* exp_results,
    float* log_results,
    float* eml_results,  // eml(a,b) = exp(a) - log(b) for pairs
    int n_single,
    int n_pairs
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Single-argument: exp and log
    if (idx < n_single) {
        float x = inputs[idx];
        exp_results[idx] = expf(x);
        log_results[idx] = logf(x);
    }

    // Pairs: eml(inputs[2*i], inputs[2*i+1])
    if (idx < n_pairs) {
        float a = inputs[n_single + 2 * idx];
        float b = inputs[n_single + 2 * idx + 1];
        eml_results[idx] = fminf(expf(a), 1e30f) - logf(b);
    }
}

int main() {
    // Test values relevant to our search points
    const int N_SINGLE = 12;
    float h_inputs_single[N_SINGLE] = {
        // Leaf values: One=1.0, Var0, Var1, NegInf (for binary test points)
        1.0f, 0.3f, 0.7f, -INFINITY,   // point 1
        1.0f, 0.8f, 0.2f, -INFINITY,   // point 2
        1.0f, 0.15f, 0.55f, -INFINITY, // point 3
    };

    // Pairs: eml(a, b) for common subtrees
    const int N_PAIRS = 8;
    float h_inputs_pairs[2 * N_PAIRS] = {
        // eml(One, Var0) = exp(1) - ln(x)
        1.0f, 0.3f,
        1.0f, 0.7f,
        // eml(Var0, One) = exp(x) - ln(1) = exp(x)
        0.3f, 1.0f,
        0.7f, 1.0f,
        // eml(NegInf, eml(Var0, One)) = exp(-inf) - ln(exp(x)) = 0 - x = -x
        // Can't nest easily, but let's do the inner eml first
        // eml(Var0, Var1) = exp(x) - ln(y)
        0.3f, 0.7f,
        0.8f, 0.2f,
        // eml(NegInf, X) = exp(-inf) - ln(X) = -ln(X)
        -INFINITY, 1.349858807f, // exp(0.3)
        -INFINITY, 2.718281828f, // exp(1.0) = e
    };

    // Allocate total input buffer
    const int TOTAL_INPUTS = N_SINGLE + 2 * N_PAIRS;
    float h_inputs[TOTAL_INPUTS];
    for (int i = 0; i < N_SINGLE; i++) h_inputs[i] = h_inputs_single[i];
    for (int i = 0; i < 2 * N_PAIRS; i++) h_inputs[N_SINGLE + i] = h_inputs_pairs[i];

    // CPU evaluation
    printf("=== CPU vs GPU expf/logf ULP divergence ===\n\n");

    printf("--- exp(x) ---\n");
    printf("%12s  %16s  %16s  %8s\n", "input", "cpu_exp", "gpu_exp", "ulp_diff");
    for (int i = 0; i < N_SINGLE; i++) {
        float x = h_inputs_single[i];
        float cpu_exp = expf(x);
        printf("%12.6f  %16.9e  ", x, cpu_exp);
        // GPU value filled in after kernel
        printf("(pending)         %8s\n", "");
    }

    printf("\n--- log(x) ---\n");
    printf("%12s  %16s  %16s  %8s\n", "input", "cpu_log", "gpu_log", "ulp_diff");
    for (int i = 0; i < N_SINGLE; i++) {
        float x = h_inputs_single[i];
        float cpu_log = logf(x);
        printf("%12.6f  %16.9e  ", x, cpu_log);
        printf("(pending)         %8s\n", "");
    }

    // Allocate device memory
    float *d_inputs, *d_exp, *d_log, *d_eml;
    cudaMalloc(&d_inputs, TOTAL_INPUTS * sizeof(float));
    cudaMalloc(&d_exp, N_SINGLE * sizeof(float));
    cudaMalloc(&d_log, N_SINGLE * sizeof(float));
    cudaMalloc(&d_eml, N_PAIRS * sizeof(float));

    cudaMemcpy(d_inputs, h_inputs, TOTAL_INPUTS * sizeof(float), cudaMemcpyHostToDevice);

    // Launch kernel
    int block = 256;
    int grid = (max(N_SINGLE, N_PAIRS) + block - 1) / block;
    eval_math<<<grid, block>>>(d_inputs, d_exp, d_log, d_eml, N_SINGLE, N_PAIRS);
    cudaDeviceSynchronize();

    // Read back results
    float h_gpu_exp[N_SINGLE], h_gpu_log[N_SINGLE], h_gpu_eml[N_PAIRS];
    cudaMemcpy(h_gpu_exp, d_exp, N_SINGLE * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_gpu_log, d_log, N_SINGLE * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_gpu_eml, d_eml, N_PAIRS * sizeof(float), cudaMemcpyDeviceToHost);

    // Print comparison
    printf("\n=== Actual CPU vs GPU comparison ===\n\n");

    printf("--- expf(x) ---\n");
    printf("%12s  %16s  %16s  %8s  %12s\n", "input", "cpu", "gpu", "ulp", "abs_diff");
    int max_exp_ulp = 0;
    for (int i = 0; i < N_SINGLE; i++) {
        float x = h_inputs_single[i];
        float cpu = expf(x);
        float gpu = h_gpu_exp[i];
        int ulp = ulp_diff(cpu, gpu);
        if (abs(ulp) > max_exp_ulp) max_exp_ulp = abs(ulp);
        printf("%12.6f  %16.9e  %16.9e  %8d  %12.2e\n",
               x, cpu, gpu, ulp, fabsf(cpu - gpu));
    }
    printf("Max ULP diff for exp: %d\n", max_exp_ulp);

    printf("\n--- logf(x) ---\n");
    printf("%12s  %16s  %16s  %8s  %12s\n", "input", "cpu", "gpu", "ulp", "abs_diff");
    int max_log_ulp = 0;
    for (int i = 0; i < N_SINGLE; i++) {
        float x = h_inputs_single[i];
        float cpu = logf(x);
        float gpu = h_gpu_log[i];
        int ulp = ulp_diff(cpu, gpu);
        if (abs(ulp) > max_log_ulp) max_log_ulp = abs(ulp);
        printf("%12.6f  %16.9e  %16.9e  %8d  %12.2e\n",
               x, cpu, gpu, ulp, fabsf(cpu - gpu));
    }
    printf("Max ULP diff for log: %d\n", max_log_ulp);

    printf("\n--- eml(a,b) = expf(a) - logf(b) ---\n");
    printf("%8s  %8s  %16s  %16s  %8s  %12s\n", "a", "b", "cpu", "gpu", "ulp", "abs_diff");
    int max_eml_ulp = 0;
    for (int i = 0; i < N_PAIRS; i++) {
        float a = h_inputs_pairs[2*i];
        float b = h_inputs_pairs[2*i+1];
        float cpu = fminf(expf(a), 1e30f) - logf(b);
        float gpu = h_gpu_eml[i];
        int ulp = ulp_diff(cpu, gpu);
        if (abs(ulp) > max_eml_ulp) max_eml_ulp = abs(ulp);
        printf("%8.4f  %8.4f  %16.9e  %16.9e  %8d  %12.2e\n",
               a, b, cpu, gpu, ulp, fabsf(cpu - gpu));
    }
    printf("Max ULP diff for eml: %d\n", max_eml_ulp);

    cudaFree(d_inputs);
    cudaFree(d_exp);
    cudaFree(d_log);
    cudaFree(d_eml);

    return 0;
}
