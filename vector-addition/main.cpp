#include "kernel.h"
#include <iostream>
#include <ranges>
#include <vector>

#include <cuda_runtime.h>

#define CHECK_CUDA_ERROR(val) check((val), #val, __FILE__, __LINE__)
void check(cudaError_t err, char const *func, char const *file, int line) {
  if (err != cudaSuccess) {
    std::cerr << "CUDA Runtime Error at: " << file << ":" << line << std::endl;
    std::cerr << cudaGetErrorString(err) << " " << func << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

#define CHECK_LAST_CUDA_ERROR() check_last(__FILE__, __LINE__)
void check_last(char const *file, int line) {
  cudaError_t const err{cudaGetLastError()};
  if (err != cudaSuccess) {
    std::cerr << "CUDA Runtime Error at: " << file << ":" << line << std::endl;
    std::cerr << cudaGetErrorString(err) << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

void verifyResult(const std::vector<float> &a, const std::vector<float> &b,
                  const std::vector<float> &c) {
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::abs(c[i] - (a[i] + b[i])) > 1e-5) {
      std::cerr << "Verification FAILED at index " << i << "! (" << c[i]
                << " != " << a[i] + b[i] << ")" << std::endl;
      return;
    }
  }
}

int main() {
  int n = 1 << 20;
  size_t size = n * sizeof(float);
  std::cout << "Vector size: " << n << "\n";

  std::vector<float> h_A(n);
  std::vector<float> h_B(n);
  std::vector<float> h_C(n);

  for (int i : std::views::iota(0, n)) {
    h_A[i] = static_cast<float>(i);
    h_B[i] = static_cast<float>(i * 2);
  }

  float *d_A = nullptr;
  float *d_B = nullptr;
  float *d_C = nullptr;

  CHECK_CUDA_ERROR(cudaMalloc((void **)&d_A, size));
  CHECK_CUDA_ERROR(cudaMalloc((void **)&d_B, size));
  CHECK_CUDA_ERROR(cudaMalloc((void **)&d_C, size));

  CHECK_CUDA_ERROR(cudaMemcpy(d_A, h_A.data(), size, cudaMemcpyHostToDevice));
  CHECK_CUDA_ERROR(cudaMemcpy(d_B, h_B.data(), size, cudaMemcpyHostToDevice));

  addVectors(n, d_A, d_B, d_C);
  CHECK_CUDA_ERROR(cudaGetLastError());

  CHECK_CUDA_ERROR(cudaMemcpy(h_C.data(), d_C, size, cudaMemcpyDeviceToHost));

  verifyResult(h_A, h_B, h_C);

  CHECK_CUDA_ERROR(cudaFree(d_A));
  CHECK_CUDA_ERROR(cudaFree(d_B));
  CHECK_CUDA_ERROR(cudaFree(d_C));

  return 0;
}
