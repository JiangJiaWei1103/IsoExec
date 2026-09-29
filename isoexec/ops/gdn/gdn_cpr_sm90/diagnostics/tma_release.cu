// SPDX-License-Identifier: Apache-2.0
// Standalone diagnostic, not a production kernel. See README.md for three builds.
#include <cstdio>
#include <cstdlib>

#include "../csrc/tile.cuh"

#ifndef ALL_READERS
#define ALL_READERS 0
#endif
#ifndef INJECT_RACE
#define INJECT_RACE 0
#endif
static_assert(!INJECT_RACE || ALL_READERS, "inject the control race into the direct-release variant");

using namespace gdn_cpr;

struct Shared {
  float values[2][128];
  uint64_t full[2], empty[2];
};

__global__ void release_probe(const float *in, float *out) {
  __shared__ Shared sm;
  const int tid = threadIdx.x;
  for (int role = 0; role < 3; ++role) {
    if (tid == 0) {
      for (int b = 0; b < 2; ++b) {
        mbar_init(&sm.full[b], 1);
        mbar_init(&sm.empty[b], ALL_READERS ? 128 : 4);
      }
      fence_async_smem();
    }
    __syncthreads();
    if (tid == 128) {
      for (int i = 0; i < 8; ++i) {
        const int b = i & 1;
        if (i >= 2) mbar_wait(&sm.empty[b], ((i - 2) >> 1) & 1);
        mbar_expect(&sm.full[b], 128 * sizeof(float));
        bulk_load(sm.values[b], in + i * 128, 128 * sizeof(float), &sm.full[b]);
      }
    } else if (tid < 128) {
      for (int i = 0; i < 8; ++i) {
        const int b = i & 1;
        mbar_wait(&sm.full[b], (i >> 1) & 1);
        out[role * 1024 + i * 128 + tid] = sm.values[b][tid];
#if INJECT_RACE
        sm.values[b][0] = float(tid);  // Deliberate conflicting stores: positive checker control.
#endif
        __syncwarp();
#if ALL_READERS
        mbar_arrive(&sm.empty[b]);
#else
        if ((tid & 31) == 0) mbar_arrive(&sm.empty[b]);
#endif
      }
    }
    fence_async_smem();
    __syncthreads();
    if (tid == 0) {
      for (int b = 0; b < 2; ++b) {
        mbar_inval(&sm.full[b]);
        mbar_inval(&sm.empty[b]);
      }
    }
    __syncthreads();
  }
}

static void check(cudaError_t error) {
  if (error != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
    std::exit(1);
  }
}

int main() {
  float *in = nullptr, *out = nullptr;
  check(cudaMalloc(&in, 1024 * sizeof(float)));
  check(cudaMalloc(&out, 3072 * sizeof(float)));
  check(cudaMemset(in, 0, 1024 * sizeof(float)));
  release_probe<<<1, 160>>>(in, out);
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
  check(cudaFree(in));
  check(cudaFree(out));
  std::puts("diagnostic kernel completed");
}
