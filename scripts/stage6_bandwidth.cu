#include <cstdio>
#include <cuda_runtime.h>

static void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        std::printf("ERROR %s: %s\n", what, cudaGetErrorString(e));
    }
}

int main() {
    const size_t sizes_mb[] = {1, 4, 16, 64, 256};
    const int reps = 20;
    std::printf("size_mb,direction,ms,gb_per_s\n");
    for (size_t s = 0; s < sizeof(sizes_mb) / sizeof(sizes_mb[0]); s++) {
        size_t bytes = sizes_mb[s] * 1024UL * 1024UL;
        void *h = nullptr, *d = nullptr;
        check(cudaMallocHost(&h, bytes), "malloc host");
        check(cudaMalloc(&d, bytes), "malloc device");
        check(cudaMemset(h, 1, bytes), "memset host");
        check(cudaMemset(d, 0, bytes), "memset device");
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        const char *dirs[] = {"h2d", "d2h", "d2d"};
        for (int k = 0; k < 3; k++) {
            cudaMemcpyKind kind = (k == 0) ? cudaMemcpyHostToDevice
                                : (k == 1) ? cudaMemcpyDeviceToHost
                                           : cudaMemcpyDeviceToDevice;
            void *dst = (k == 0) ? d : (k == 1) ? h : d;
            void *src = (k == 1) ? d : h;
            if (k == 2) { src = d; dst = d; }
            for (int i = 0; i < 3; i++) check(cudaMemcpy(dst, src, bytes, kind), "warmup");
            check(cudaDeviceSynchronize(), "sync");
            cudaEventRecord(a);
            for (int i = 0; i < reps; i++) check(cudaMemcpy(dst, src, bytes, kind), "copy");
            cudaEventRecord(b);
            check(cudaDeviceSynchronize(), "sync");
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, a, b);
            double gb = (double)bytes * reps / (ms * 1e6);
            std::printf("%zu,%s,%.4f,%.2f\n", sizes_mb[s], dirs[k], ms / reps, gb);
        }
        cudaFreeHost(h);
        cudaFree(d);
    }
    return 0;
}
