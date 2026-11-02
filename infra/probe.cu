// Machine probe: PCIe H2D/D2H (pinned), VRAM copy-kernel bandwidth, clocks. One JSON line on stdout.
// Every result file must carry the PCIe bandwidth of its host (CLAUDE.md), so setup_remote.sh runs this
// on each new machine.  nvcc -O2 -arch=sm_89 infra/probe.cu -o build/probe && build/probe [host_GiB=8]
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t ck_ = (x); if (ck_) { fprintf(stderr, "%s -> %s\n", #x, cudaGetErrorString(ck_)); exit(1); } } while (0)

__global__ void copyk(const float4* a, float4* b, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) b[i] = a[i];
}

static float elapsed(cudaEvent_t s, cudaEvent_t e) { float ms; CK(cudaEventSynchronize(e)); CK(cudaEventElapsedTime(&ms, s, e)); return ms; }

int main(int argc, char** argv) {
  const size_t GB = 1ull << 30, NH = argc > 1 ? atoi(argv[1]) : 8, HOST = NH * GB;
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  cudaEvent_t s, e; CK(cudaEventCreate(&s)); CK(cudaEventCreate(&e));

  // VRAM: read 1 GiB + write 1 GiB per launch, 10 launches after one warmup
  float4 *a, *b; CK(cudaMalloc(&a, GB)); CK(cudaMalloc(&b, GB));
  int grid = p.multiProcessorCount * 16;
  copyk<<<grid, 256>>>(a, b, GB / 16); CK(cudaDeviceSynchronize());
  CK(cudaEventRecord(s)); for (int r = 0; r < 10; r++) copyk<<<grid, 256>>>(a, b, GB / 16); CK(cudaEventRecord(e));
  double d2d = 2.0 * GB * 10 / elapsed(s, e) / 1e6;

  // PCIe: NH x 1 GiB from an NH GiB pinned buffer (no host-cache reuse), best of 3
  char* h; CK(cudaHostAlloc((void**)&h, HOST, cudaHostAllocDefault));
  for (size_t i = 0; i < HOST; i += 4096) h[i] = 1;  // fault pages in before timing
  char* d = (char*)a;
  double h2d = 0, d2h = 0;
  for (int r = 0; r < 3; r++) {
    CK(cudaEventRecord(s)); for (size_t k = 0; k < NH; k++) CK(cudaMemcpyAsync(d, h + k * GB, GB, cudaMemcpyHostToDevice)); CK(cudaEventRecord(e));
    double v = (double)NH * GB / elapsed(s, e) / 1e6; if (v > h2d) h2d = v;
    CK(cudaEventRecord(s)); for (size_t k = 0; k < NH; k++) CK(cudaMemcpyAsync(h + k * GB, d, GB, cudaMemcpyDeviceToHost)); CK(cudaEventRecord(e));
    v = (double)NH * GB / elapsed(s, e) / 1e6; if (v > d2h) d2h = v;
  }
  int clk, mclk, bus;
  CK(cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0));
  CK(cudaDeviceGetAttribute(&mclk, cudaDevAttrMemoryClockRate, 0));
  CK(cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, 0));
  printf("{\"gpu\": \"%s\", \"sm\": \"%d%d\", \"sms\": %d, \"h2d_gbps\": %.2f, \"d2h_gbps\": %.2f, \"vram_copy_gbps\": %.1f, "
         "\"max_sm_clk_mhz\": %d, \"mem_clk_mhz\": %d, \"bus_bits\": %d, \"host_gib\": %zu}\n",
         p.name, p.major, p.minor, p.multiProcessorCount, h2d, d2h, d2d, clk / 1000, mclk / 1000, bus, NH);
  return 0;
}
