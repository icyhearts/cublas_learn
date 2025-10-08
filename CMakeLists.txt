cmake_minimum_required(VERSION 3.18)
project(gemm_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

find_package(CUDAToolkit REQUIRED)
set(CMAKE_CUDA_ARCHITECTURES 90)

add_executable(gemm_benchmark gemm_benchmark.cu)
target_link_libraries(gemm_benchmark PRIVATE CUDA::cublas CUDA::cublasLt)
target_compile_options(gemm_benchmark PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -use_fast_math>)


add_executable(gemm_validate gemm_validate.cu)
target_link_libraries(gemm_validate PRIVATE CUDA::cublas CUDA::cublasLt)
target_compile_options(gemm_validate PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -use_fast_math>)


add_executable(gemm_benchmark_all_size gemm_benchmark_all_size.cu)
target_link_libraries(gemm_benchmark_all_size PRIVATE CUDA::cublas CUDA::cublasLt)
target_compile_options(gemm_benchmark_all_size PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -use_fast_math>)
