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
template
<typename T>
void validate_data(T *h_C_ref, T *h_C_actual, float eps, size_t len) {
  float min_diff = FLT_MAX;
  float max_diff = FLT_MIN;
  for (size_t i = 0; i < len; i++) {
    float ref = static_cast<float>(h_C_ref[i]);
    float act = static_cast<float>(h_C_actual[i]);
    if (std::isinf(act)) {
      MLOG_ERROR << "isinf i:" << i;
    }
    if (std::isnan(act)) {
      MLOG_ERROR << "isnan i:" << i;
    }
    float diff = ref - act;
    min_diff = std::min(diff, min_diff);
    max_diff = std::max(diff, max_diff);
    if (diff > eps) {
      MLOG_ERROR << "idx: " << i << " has diff, ref:" << ref << ", actual:" << act << ", diff:" << diff;
    }
  }
  MLOG_INFO << "min_diff:" << min_diff << ",max_diff:" << max_diff;
}
int main(int argc, char **argv) {
    int M = 1024;
    int N = 2048;
    int K = 4096;

    int argidx = ParseArg(argc, argv, "m");
    if (argidx >= 0) {
      M = atoi(argv[argidx + 1]);
    }

    argidx = ParseArg(argc, argv, "n");
    if (argidx >= 0) {
      N = atoi(argv[argidx + 1]);
    }

    argidx = ParseArg(argc, argv, "k");
    if (argidx >= 0) {
      K = atoi(argv[argidx + 1]);
    }
    int ta = 0;
    argidx = ParseArg(argc, argv, "ta");
    if (argidx >= 0) {
      ta = atoi(argv[argidx + 1]);
    }

    int tb = 0;
    argidx = ParseArg(argc, argv, "tb");
    if (argidx >= 0) {
      tb = atoi(argv[argidx + 1]);
    }

    std::string abc_dtype = "fp16";
    argidx = ParseArg(argc, argv, "abc_dtype");
    if (argidx >= 0) {
      abc_dtype = argv[argidx + 1];
    }

    std::string acc_dtype = "fp16";
    argidx = ParseArg(argc, argv, "acc_dtype");
    if (argidx >= 0) {
      acc_dtype = argv[argidx + 1];
    }


    std::string a_file = "a.npy";
    argidx = ParseArg(argc, argv, "a_file");
    if (argidx >= 0) {
      a_file = argv[argidx + 1];
    }

    std::string b_file = "a.npy";
    argidx = ParseArg(argc, argv, "b_file");
    if (argidx >= 0) {
      b_file = argv[argidx + 1];
    }

    std::string c_file = "a.npy";
    argidx = ParseArg(argc, argv, "c_file");
    if (argidx >= 0) {
      c_file = argv[argidx + 1];
    }

    float validate_eps = 0.001;
    argidx = ParseArg(argc, argv, "validate_eps");
    if (argidx >= 0) {
      validate_eps = atof(argv[argidx + 1]);
    }
    MLOG_INFO << "validate gemm M:" << M << ",N:" << N << ",K:" << K << ",ta:" << ta << ",tb:" << tb << ",abc_dtype:" << abc_dtype << ",acc_dtype:" << acc_dtype << ",validate_eps:" << validate_eps;


    std::ifstream a_fstream(a_file, std::ios::binary);
    a_fstream.seekg(0, a_fstream.end);
    size_t bytesA = a_fstream.tellg();
    a_fstream.seekg(0, a_fstream.beg);
    std::string h_A(bytesA, '0');
    a_fstream.read(h_A.data(), bytesA);
    a_fstream.close();

    std::ifstream b_fstream(b_file, std::ios::binary);
    b_fstream.seekg(0, b_fstream.end);
    size_t bytesB = b_fstream.tellg();
    b_fstream.seekg(0, b_fstream.beg);
    std::string h_B(bytesB, '0');
    b_fstream.read(h_B.data(), bytesB);
    b_fstream.close();

    std::ifstream c_fstream(c_file, std::ios::binary);
    c_fstream.seekg(0, c_fstream.end);
    size_t bytesC = c_fstream.tellg();
    c_fstream.seekg(0, c_fstream.beg);
    std::string h_C_ref(bytesC, '0');
    c_fstream.read(h_C_ref.data(), bytesC);
    c_fstream.close();

    std::string h_C_actual(bytesC, '0');



    // Allocate host and device buffers

    void *d_A, *d_B;
    void *d_C;
    CUDA_CHECK(cudaMalloc((void**)&d_A, bytesA));
    CUDA_CHECK(cudaMalloc((void**)&d_B, bytesB));
    CUDA_CHECK(cudaMalloc((void**)&d_C, bytesC));


    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytesB, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_C, 0, bytesC));

    // cuBLASLt setup
    cublasLtHandle_t ltHandle;
    CUBLAS_CHECK(cublasLtCreate(&ltHandle));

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
    size_t workspaceSize = 1 << 26; // 64 MB workspace
    void *dWorkspace;
    CUDA_CHECK(cudaMalloc(&dWorkspace, workspaceSize));
    std::cout << "dWorkspace addr: 0x" <<  dWorkspace << "\n";
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &workspaceSize, sizeof(workspaceSize)));

    cublasLtMatmulHeuristicResult_t heuristicResult = {};
    int returnedResults = 0;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
        ltHandle, operationDesc, cub_layoutA, cub_layoutB, cub_layoutC, cub_layoutC,
        preference, 1, &heuristicResult, &returnedResults));
    MLOG_INFO << "returnedResults:" << returnedResults;

    if (returnedResults == 0) {
        fprintf(stderr, "No suitable cuBLASLt algorithm found.\n");
        exit(EXIT_FAILURE);
    }
/*
cublasStatus_t cublasLtMatmul(
      cublasLtHandle_t               lightHandle,
      cublasLtMatmulDesc_t           computeDesc,
      const void                    *alpha,
      const void                    *A,
      cublasLtMatrixLayout_t         Adesc,
      const void                    *B,
      cublasLtMatrixLayout_t         Bdesc,
      const void                    *beta,
      const void                    *C,
      cublasLtMatrixLayout_t         Cdesc,
      void                          *D,
      cublasLtMatrixLayout_t         Ddesc,
      const cublasLtMatmulAlgo_t    *algo,
      void                          *workspace,
      size_t                         workspaceSizeInBytes,
      cudaStream_t                   stream);
 */
    void *cub_d_A = d_B;
    void *cub_d_B = d_A;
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


    CUDA_CHECK(cudaMemcpy(h_C_actual.data(), d_C, bytesC, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaDeviceSynchronize());
    if ("fp16" == abc_dtype) {
      validate_data(reinterpret_cast<__half*>(h_C_ref.data()), reinterpret_cast<__half *>(h_C_actual.data()), validate_eps, M * N);
    }  else {
      validate_data(reinterpret_cast<float*>(h_C_ref.data()), reinterpret_cast<float *>(h_C_actual.data()), validate_eps, M * N);
    }

    // Benchmark

    // Cleanup
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(dWorkspace));

    CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(preference));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(cub_layoutA));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(cub_layoutB));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(cub_layoutC));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(operationDesc));
    CUBLAS_CHECK(cublasLtDestroy(ltHandle));

    return 0;
}

