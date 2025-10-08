#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_fp16.h>
#include <cublasLt.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) do { \
    cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        fprintf(stderr, "CUDA Error: %s:%d, %s\n", __FILE__, __LINE__, cudaGetErrorString(status)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t status = (call); \
    if (status != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS Error: %s:%d, status = %d\n", __FILE__, __LINE__, status); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

int main(int argc, char **argv) {
    if (argc < 4) {
        printf("Usage: %s M N K [rounds=10]\n", argv[0]);
        return 0;
    }

    int M = atoi(argv[1]);
    int N = atoi(argv[2]);
    int K = atoi(argv[3]);
    int rounds = (argc > 4) ? atoi(argv[4]) : 10;

    printf("Benchmark GEMM: A[%d x %d] * B[%d x %d] = C[%d x %d], %d rounds\n",
           M, K, K, N, M, N, rounds);

    // Allocate host and device buffers
    size_t bytesA = M * K * sizeof(__half);
    size_t bytesB = K * N * sizeof(__half);
    size_t bytesC = M * N * sizeof(__half);

    __half *d_A, *d_B;
    __half *d_C;
    CUDA_CHECK(cudaMalloc((void**)&d_A, bytesA));
    CUDA_CHECK(cudaMalloc((void**)&d_B, bytesB));
    CUDA_CHECK(cudaMalloc((void**)&d_C, bytesC));

    // Random initialize A, B
    std::vector<__half> h_A(M*K), h_B(K*N);
    for (int i = 0; i < M*K; ++i) h_A[i] = __float2half((float)(rand()%5 - 2));
    for (int i = 0; i < K*N; ++i) h_B[i] = __float2half((float)(rand()%5 - 2));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytesB, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_C, 0, bytesC));

    // cuBLASLt setup
    cublasLtHandle_t ltHandle;
    CUBLAS_CHECK(cublasLtCreate(&ltHandle));

    cublasLtMatmulDesc_t operationDesc;
    cublasLtMatrixLayout_t layoutA, layoutB, layoutC;

    cublasComputeType_t computeType = CUBLAS_COMPUTE_16F;
    cudaDataType_t scaleType = CUDA_R_16F;
    cudaDataType_t Atype = CUDA_R_16F;
    cudaDataType_t Btype = CUDA_R_16F;
    cudaDataType_t Ctype = CUDA_R_16F;

    CUBLAS_CHECK(cublasLtMatmulDescCreate(&operationDesc, computeType, scaleType));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layoutA, Atype, M, K, M));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layoutB, Btype, K, N, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layoutC, Ctype, M, N, M));

    // Set transpose options (non-transposed)
    cublasOperation_t opA = CUBLAS_OP_N, opB = CUBLAS_OP_N;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(operationDesc,
        CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(operationDesc,
        CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));

    __half alpha_fp16 = __float2half(1.0f), beta_fp16 = __float2half(0.0f);
    float alpha_fp32 = 1.0f, beta_fp32 = 0.0f;
    void *alpha_ptr = &alpha_fp32;
    void *beta_ptr = &beta_fp32;

    // Find best algorithm
    cublasLtMatmulPreference_t preference;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    size_t workspaceSize = 1 << 26; // 64 MB workspace
    void *dWorkspace;
    CUDA_CHECK(cudaMalloc(&dWorkspace, workspaceSize));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &workspaceSize, sizeof(workspaceSize)));

    cublasLtMatmulHeuristicResult_t heuristicResult = {};
    int returnedResults = 0;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
        ltHandle, operationDesc, layoutA, layoutB, layoutC, layoutC,
        preference, 1, &heuristicResult, &returnedResults));

    if (returnedResults == 0) {
        fprintf(stderr, "No suitable cuBLASLt algorithm found.\n");
        exit(EXIT_FAILURE);
    }

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Warmup
    for (int i = 0; i < 3; ++i) {
        CUBLAS_CHECK(cublasLtMatmul(ltHandle,
            operationDesc, alpha_ptr,
            d_A, layoutA,
            d_B, layoutB, beta_ptr,
            d_C, layoutC, d_C, layoutC,
            &heuristicResult.algo, dWorkspace, workspaceSize, 0));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Benchmark
    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < rounds; ++i) {
        CUBLAS_CHECK(cublasLtMatmul(ltHandle,
            operationDesc, alpha_ptr,
            d_A, layoutA,
            d_B, layoutB, beta_ptr,
            d_C, layoutC, d_C, layoutC,
            &heuristicResult.algo, dWorkspace, workspaceSize, 0));
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));

    float avg_ms = total_ms / rounds;
    double flops = 2.0 * M * N * K;
    double tflops = flops / (avg_ms / 1000.0) / 1e12;

    printf("Average time: %.3f ms, Perf: %.2f TFLOP/s\n", avg_ms, tflops);

    // Cleanup
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(dWorkspace));

    CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(preference));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(layoutA));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(layoutB));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(layoutC));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(operationDesc));
    CUBLAS_CHECK(cublasLtDestroy(ltHandle));

    return 0;
}

