#include "kernel.h"

__global__ void addKernel(size_t n, const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C) {
  int idx = threadIdx.x + blockDim.x * blockIdx.x;

  if (idx < n) {
    C[idx] = A[idx] + B[idx];
  }
}

void addVectors(size_t n, const float *A, const float *B, float *C) {
  dim3 const blockDim(512U, 1U, 1U);
  dim3 const gridDim((static_cast<unsigned int>(n) + blockDim.x - 1U) / blockDim.x, 1U, 1U);
  addKernel<<<gridDim, blockDim>>>(n, A, B, C);
}
