#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "limlog.h"
#include <fstream>
#include <limits.h>
#include <float.h>
#include <stdlib.h>
#include <assert.h>
#include <string.h>
#include "utils.h"
#include <cstdio>
#include <cstdlib>
#include <string>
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

// ============================
// Float32 version
// ============================
__global__ void init_tensor_f32(float* data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int v = (idx % 10) - 5;
        data[idx] = static_cast<float>(v);
    }
}

// ============================
// FP16 version
// ============================
__global__ void init_tensor_f16(__half* data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int v = (idx % 10) - 5;
        data[idx] = __float2half(static_cast<float>(v));
    }
}

void init_wrap(void *data, size_t N, std::string dtype) {
    uint64_t threads = 1024;
    uint64_t blocks = (N + threads - 1) / threads;
    dim3 blockSize(threads);
    dim3 gridSize(blocks);
    if ("fp32" == dtype) {
      init_tensor_f32<<<gridSize, blockSize>>>((float*)data, N);
    } else {
      init_tensor_f16<<<gridSize, blockSize>>>((__half *)data, N);
    }
    cudaError_t status = cudaGetLastError();
    MLOG_ERROR << "init_tensor last error:" << cudaGetErrorString(status) << ", dtype:" << dtype
      << ", N: " << N << ", blocks: " << blocks << ", threads: " << threads;
    cudaDeviceSynchronize();
}

// Struct to hold one line of data
struct GemmRecord {
    int M, N, K;
    int ta, tb;
    std::string abc_dtype;
    std::string acc_dtype;
};
void do_one_bench(cublasLtHandle_t ltHandle, void *dWorkspace, size_t workspaceSize, int rounds,
    void *d_A, void *d_B, void *d_C,
    int M, int N, int K, int ta, int tb, const std::string &abc_dtype, const std::string &acc_dtype) {
    MLOG_INFO << "bench begin M: " << M
      << " ,N: " << N
      << " ,K: " << K
      << " ,ta: " << ta
      << " ,tb: " << tb
      << " ,abc_dtype: " << abc_dtype
      << " ,acc_dtype: " << acc_dtype;
    __half alpha_fp16 = __float2half(1.0f), beta_fp16 = __float2half(0.0f);
    float alpha_fp32 = 1.0f, beta_fp32 = 0.0f;
    void *alpha_ptr = &alpha_fp32;
    void *beta_ptr = &beta_fp32;
    cublasComputeType_t computeType = CUBLAS_COMPUTE_32F;
    cudaDataType_t scaleType = CUDA_R_32F;
    assert("fp16" == acc_dtype || "fp32" == acc_dtype);
    assert("fp16" == abc_dtype || "fp32" == abc_dtype);
    if ("fp16" == acc_dtype) {
      alpha_ptr = &alpha_fp16;
      beta_ptr = &beta_fp16;
      computeType = CUBLAS_COMPUTE_16F;
      scaleType = CUDA_R_16F;
    }
    cudaDataType_t Atype = CUDA_R_16F;
    cudaDataType_t Btype = CUDA_R_16F;
    cudaDataType_t Ctype = CUDA_R_16F;
    if ("fp32" == abc_dtype) {
      Atype = CUDA_R_32F;
      Btype = CUDA_R_32F;
      Ctype = CUDA_R_32F;
    }
    cublasLtMatmulDesc_t operationDesc;
    cublasLtMatrixLayout_t cub_layoutA, cub_layoutB, cub_layoutC;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&operationDesc, computeType, scaleType));
    uint64_t cub_a_rows = N;
    uint64_t cub_a_cols = K;
    int64_t cub_lda = N;
    cublasOperation_t cub_opA = CUBLAS_OP_N;
    if (tb) {
      cub_a_rows = K;
      cub_a_cols = N;
      cub_lda = K;
      cub_opA = CUBLAS_OP_T;
    }


    uint64_t cub_b_rows = K;
    uint64_t cub_b_cols = M;
    int64_t cub_ldb = K;
    cublasOperation_t cub_opB = CUBLAS_OP_N;
    if (ta) {
      cub_b_rows = M;
      cub_b_cols = K;
      cub_ldb = M;
      cub_opB = CUBLAS_OP_T;
    }

    uint64_t cub_c_rows = N;
    uint64_t cub_c_cols = M;
    int64_t cub_ldc = N;

    CUBLAS_CHECK(cublasLtMatmulDescCreate(&operationDesc, computeType, scaleType));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&cub_layoutA, Atype, cub_a_rows, cub_a_cols, cub_lda));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&cub_layoutB, Btype, cub_b_rows, cub_b_cols, cub_ldb));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&cub_layoutC, Ctype, cub_c_rows, cub_c_cols, cub_ldc));

    // Set transpose options (non-transposed)
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(operationDesc,
        CUBLASLT_MATMUL_DESC_TRANSA, &cub_opA, sizeof(cub_opA)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(operationDesc,
        CUBLASLT_MATMUL_DESC_TRANSB, &cub_opB, sizeof(cub_opB)));


    // Find best algorithm
    cublasLtMatmulPreference_t preference;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &workspaceSize, sizeof(workspaceSize)));

    cublasLtMatmulHeuristicResult_t heuristicResult = {};
    int returnedResults = 0;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
        ltHandle, operationDesc, cub_layoutA, cub_layoutB, cub_layoutC, cub_layoutC,
        preference, 1, &heuristicResult, &returnedResults));

    if (returnedResults == 0) {
        fprintf(stderr, "No suitable cuBLASLt algorithm found.\n");
        exit(EXIT_FAILURE);
    }
    void *cub_d_A = d_B;
    void *cub_d_B = d_A;
    for (int i = 0; i < 2; i++) {
      CUBLAS_CHECK(cublasLtMatmul(
        ltHandle,              //cublasLtHandle_t               lightHandle,
        operationDesc,         //cublasLtMatmulDesc_t           computeDesc,
        alpha_ptr,             //const void                    *alpha,
        cub_d_A,               //const void                    *A,
        cub_layoutA,           //cublasLtMatrixLayout_t         Adesc,
        cub_d_B,               //const void                    *B,
        cub_layoutB,           //cublasLtMatrixLayout_t         Bdesc,
        beta_ptr,              //const void                    *beta,
        d_C,                   //const void                    *C,
        cub_layoutC,           //cublasLtMatrixLayout_t         Cdesc,
        d_C,                   //void                          *D,
        cub_layoutC,           //cublasLtMatrixLayout_t         Ddesc,
        &heuristicResult.algo, //const cublasLtMatmulAlgo_t    *algo,
        dWorkspace,            //void                          *workspace,
        workspaceSize,         //size_t                         workspaceSizeInBytes,
        0));                   //cudaStream_t                   stream);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    // Benchmark
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < rounds; i++) {
      CUBLAS_CHECK(cublasLtMatmul(
        ltHandle,              //cublasLtHandle_t               lightHandle,
        operationDesc,         //cublasLtMatmulDesc_t           computeDesc,
        alpha_ptr,             //const void                    *alpha,
        cub_d_A,               //const void                    *A,
        cub_layoutA,           //cublasLtMatrixLayout_t         Adesc,
        cub_d_B,               //const void                    *B,
        cub_layoutB,           //cublasLtMatrixLayout_t         Bdesc,
        beta_ptr,              //const void                    *beta,
        d_C,                   //const void                    *C,
        cub_layoutC,           //cublasLtMatrixLayout_t         Cdesc,
        d_C,                   //void                          *D,
        cub_layoutC,           //cublasLtMatrixLayout_t         Ddesc,
        &heuristicResult.algo, //const cublasLtMatmulAlgo_t    *algo,
        dWorkspace,            //void                          *workspace,
        workspaceSize,         //size_t                         workspaceSizeInBytes,
        0));                   //cudaStream_t                   stream);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));

    float avg_ms = total_ms / rounds;
    double flops = 2.0 * M * N * K;
    double tflops = flops / (avg_ms / 1000.0) / 1e12;
    MLOG_INFO << "bench result M: " << M
      << " ,N: " << N
      << " ,K: " << K
      << " ,ta: " << ta
      << " ,tb: " << tb
      << " ,abc_dtype: " << abc_dtype
      << " ,acc_dtype: " << acc_dtype
      << " ,tflops: " << tflops;


    // Cleanup
    CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(preference));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(cub_layoutA));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(cub_layoutB));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(cub_layoutC));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(operationDesc));
}
int main(int argc, char **argv) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    MLOG_INFO <<
      "maxGridSize:(" << prop.maxGridSize[0]
      << "," << prop.maxGridSize[1]
      << "," << prop.maxGridSize[2] << ")"
      << ",maxThreadsPerBlock:" << prop.maxThreadsPerBlock
      << ", maxThreadsDim:(" << prop.maxThreadsDim[0]
      << "," << prop.maxThreadsDim[1]
      << "," << prop.maxThreadsDim[2] << ")";

    // I don't want alloc memory every bench, so allocate max size for all bench
    uint64_t max_M = 1024;
    uint64_t max_N = 2048;
    uint64_t max_K = 4096;

    int argidx = ParseArg(argc, argv, "max_m");
    if (argidx >= 0) {
      max_M = atol(argv[argidx + 1]);
    }

    argidx = ParseArg(argc, argv, "max_n");
    if (argidx >= 0) {
      max_N = atol(argv[argidx + 1]);
    }

    argidx = ParseArg(argc, argv, "max_k");
    if (argidx >= 0) {
      max_K = atol(argv[argidx + 1]);
    }

    std::string bench_txt = "bench.txt";
    argidx = ParseArg(argc, argv, "bench_txt");
    if (argidx >= 0) {
      bench_txt = argv[argidx + 1];
    }


    int rounds = 10;
    argidx = ParseArg(argc, argv, "rounds");
    if (argidx >= 0) {
      rounds = atol(argv[argidx + 1]);
    }

    MLOG_INFO << "benchmark all size gemm max_M:" << max_M << ",max_N:" << max_N << ",max_K:" << max_K
      << ",bench_txt:" << bench_txt << ",rounds:" << rounds;

    std::ifstream file(bench_txt);
    
    if (!file.is_open()) {
        std::cerr << "Error: cannot open file " << bench_txt << std::endl;
        return 1;
    }

    std::string line;

    // Skip the header line
    if (!std::getline(file, line)) {
        std::cerr << "Error: file is empty or missing header" << std::endl;
        return 1;
    }

    std::vector<GemmRecord> fp32_records;
    std::vector<GemmRecord> fp16_records;

    // Read and parse each remaining line
    while (std::getline(file, line)) {
        if (line.empty()) continue;  // skip empty lines

        std::istringstream iss(line);
        GemmRecord rec;

        if (!(iss >> rec.M >> rec.N >> rec.K >> rec.ta >> rec.tb
                  >> rec.abc_dtype >> rec.acc_dtype)) {
            std::cerr << "Warning: failed to parse line: " << line << std::endl;
            continue;
        }
        assert("fp32" == rec.abc_dtype || "fp16" == rec.abc_dtype);
        std::cout << "M=" << rec.M
                  << " N=" << rec.N
                  << " K=" << rec.K
                  << " ta=" << rec.ta
                  << " tb=" << rec.tb
                  << " abc_dtype=" << rec.abc_dtype
                  << " acc_dtype=" << rec.acc_dtype << '\n';

        if ("fp32" == rec.abc_dtype) {
          fp32_records.push_back(rec);
        } else if ("fp16" == rec.abc_dtype) {
          fp16_records.push_back(rec);
        }
    }

    file.close();

    // Print all parsed records
    std::cout << "Parsed " << fp32_records.size() << " fp32 records:\n";
    std::cout << "Parsed " << fp16_records.size() << " fp16 records:\n";

    size_t bytesA = max_M * max_K * sizeof(float);
    size_t bytesB = max_K * max_N * sizeof(float);
    size_t bytesC = max_M * max_N * sizeof(float);
    MLOG_INFO << "bytesA: " << bytesA << " ,bytesB: " << bytesB << " ,bytesA / sizeof(__half): " << bytesA / sizeof(__half);

    // Allocate host and device buffers
    void *d_A, *d_B;
    void *d_C;
    CUDA_CHECK(cudaMalloc((void**)&d_A, bytesA));
    CUDA_CHECK(cudaMalloc((void**)&d_B, bytesB));
    CUDA_CHECK(cudaMalloc((void**)&d_C, bytesC));
    CUDA_CHECK(cudaMemset(d_C, 0, bytesC));

    // common data
    cublasLtHandle_t ltHandle;
    CUBLAS_CHECK(cublasLtCreate(&ltHandle));
    size_t workspaceSize = 1 << 26; // 64 MB workspace
    void *dWorkspace;
    CUDA_CHECK(cudaMalloc(&dWorkspace, workspaceSize));
    std::cout << "dWorkspace addr: 0x" <<  dWorkspace << "\n";
    // end common data

    // init for fp16
    init_wrap(d_A, bytesA / sizeof(__half), "fp16");
    init_wrap(d_B, bytesB / sizeof(__half), "fp16");
    for (const GemmRecord &rec : fp16_records) {
      do_one_bench(ltHandle, dWorkspace, workspaceSize, rounds,
          d_A, d_B, d_C,
          rec.M, rec.N, rec.K, rec.ta, rec.tb, rec.abc_dtype, rec.acc_dtype);
    }


    // init for fp32
    init_wrap(d_A, bytesA / sizeof(float), "fp32");
    init_wrap(d_B, bytesB / sizeof(float), "fp32");
    for (const GemmRecord &rec : fp32_records) {
      do_one_bench(ltHandle, dWorkspace, workspaceSize, rounds,
          d_A, d_B, d_C,
          rec.M, rec.N, rec.K, rec.ta, rec.tb, rec.abc_dtype, rec.acc_dtype);
    }

    // clean common
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(dWorkspace));
    CUBLAS_CHECK(cublasLtDestroy(ltHandle));
    return 0;
}

