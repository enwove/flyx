// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>

enum cudaError_t { cudaSuccess, cudaErrorUnknown };
enum { cudaHostAllocDefault, cudaStreamNonBlocking, cudaMemcpyHostToDevice };
using cudaStream_t = void*;
using cudaEvent_t = void*;
struct cudaDeviceProp {
  struct {
    char bytes[16];
  } uuid;
};

cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int device);
cudaError_t cudaDeviceGetPCIBusId(char*, int capacity, int device);
cudaError_t cudaDriverGetVersion(int*);
cudaError_t cudaGetDevice(int*);
cudaError_t cudaSetDevice(int);
cudaError_t cudaGetLastError();
cudaError_t cudaHostAlloc(void**, size_t, unsigned);
cudaError_t cudaMalloc(void**, size_t);
cudaError_t cudaHostRegister(void*, size_t, unsigned);  // declared for cuda_alloc.h; host_link.cpp makes none
cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned);
cudaError_t cudaEventCreate(cudaEvent_t*);
cudaError_t cudaMemcpyAsync(void*, const void*, size_t, int, cudaStream_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t);
cudaError_t cudaEventSynchronize(cudaEvent_t);
cudaError_t cudaEventElapsedTime(float*, cudaEvent_t, cudaEvent_t);
cudaError_t cudaEventDestroy(cudaEvent_t);
cudaError_t cudaStreamDestroy(cudaStream_t);
cudaError_t cudaFree(void*);
cudaError_t cudaFreeHost(void*);
