// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// A tiny HIP kernel helper for tests/npu_userptr_bo_test.cpp (npu-kernels#142).
//
// It is built as a shared object by hipcc and loaded with dlopen, so the engine's own CMake build
// stays a plain host C++ build: the test can register the very pages an ext::bo pinned with
// hipHostRegister(..., hipHostRegisterMapped), obtain the GPU view with hipHostGetDevicePointer,
// and run a real HIP kernel on that one physical buffer in both directions:
//   * xor_words reads what the NPU wrote and writes the transformed values back in place;
//   * fill_bytes writes bytes the NPU kernel then reads through its own argument.
// Only the C ABI below crosses the dlopen boundary.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

__global__ void xor_words_kernel(uint32_t* p, size_t n, uint32_t mask) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) p[i] ^= mask;
}

__global__ void fill_bytes_kernel(uint8_t* p, size_t n, uint32_t seed) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) p[i] = uint8_t((i * 7u + seed) & 0xffu);
}

hipError_t prepare() {
    int count = 0;
    hipError_t e = hipGetDeviceCount(&count);
    if (e != hipSuccess) return e;
    if (count <= 0) return hipErrorNoDevice;
    return hipSetDevice(0);
}

unsigned blocks_for(size_t n, unsigned threads) {
    const size_t b = (n + threads - 1) / threads;
    return unsigned(b ? b : 1);
}

}  // namespace

extern "C" {

const char* npu_userptr_hip_strerror(int code) {
    return hipGetErrorString(static_cast<hipError_t>(code));
}

int npu_userptr_hip_register(void* ptr, size_t bytes) {
    const hipError_t e = prepare();
    if (e != hipSuccess) return int(e);
    if (!ptr || !bytes) return int(hipErrorInvalidValue);
    return int(hipHostRegister(ptr, bytes, hipHostRegisterMapped));
}

int npu_userptr_hip_unregister(void* ptr) {
    if (!ptr) return int(hipErrorInvalidValue);
    return int(hipHostUnregister(ptr));
}

int npu_userptr_hip_get_device_pointer(void* host, void** dev_out) {
    if (!host || !dev_out) return int(hipErrorInvalidValue);
    *dev_out = nullptr;
    return int(hipHostGetDevicePointer(dev_out, host, 0));
}

int npu_userptr_hip_xor_words(void* host, size_t bytes, uint32_t mask) {
    const hipError_t pre = prepare();
    if (pre != hipSuccess) return int(pre);
    if (!host || bytes % sizeof(uint32_t) != 0) return int(hipErrorInvalidValue);
    void* dev = nullptr;
    hipError_t e = hipHostGetDevicePointer(&dev, host, 0);
    if (e != hipSuccess) return int(e);
    const size_t n = bytes / sizeof(uint32_t);
    xor_words_kernel<<<blocks_for(n, 256), 256, 0, 0>>>(static_cast<uint32_t*>(dev), n, mask);
    e = hipGetLastError();
    if (e != hipSuccess) return int(e);
    return int(hipDeviceSynchronize());
}

int npu_userptr_hip_fill_bytes(void* host, size_t bytes, uint32_t seed) {
    const hipError_t pre = prepare();
    if (pre != hipSuccess) return int(pre);
    if (!host || !bytes) return int(hipErrorInvalidValue);
    void* dev = nullptr;
    hipError_t e = hipHostGetDevicePointer(&dev, host, 0);
    if (e != hipSuccess) return int(e);
    fill_bytes_kernel<<<blocks_for(bytes, 256), 256, 0, 0>>>(static_cast<uint8_t*>(dev), bytes, seed);
    e = hipGetLastError();
    if (e != hipSuccess) return int(e);
    return int(hipDeviceSynchronize());
}

}  // extern "C"
