#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

static void check(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

int main() {
    const std::size_t sizes_mib[] = {1, 4, 16, 64, 256};
    const int warmup_repetitions = 3;
    const int repetitions = 20;
    // 保持原有列名。size_mb 以 MiB 计，gb_per_s 以十进制 GB/s 计。
    std::printf("size_mb,direction,ms,gb_per_s\n");

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "cudaEventCreate(start)");
    check(cudaEventCreate(&stop), "cudaEventCreate(stop)");

    for (std::size_t size_mib : sizes_mib) {
        const std::size_t bytes = size_mib * 1024 * 1024;
        void *host = nullptr;
        void *device = nullptr;
        void *device_destination = nullptr;
        check(cudaMallocHost(&host, bytes), "cudaMallocHost");
        check(cudaMalloc(&device, bytes), "cudaMalloc(device)");
        check(cudaMalloc(&device_destination, bytes), "cudaMalloc(device_destination)");
        std::memset(host, 1, bytes);

        struct Transfer {
            const char *direction;
            void *destination;
            const void *source;
            cudaMemcpyKind kind;
        };
        const Transfer transfers[] = {
            {"h2d", device, host, cudaMemcpyHostToDevice},
            {"d2h", host, device, cudaMemcpyDeviceToHost},
            {"d2d", device_destination, device, cudaMemcpyDeviceToDevice},
        };
        for (const Transfer &transfer : transfers) {
            for (int i = 0; i < warmup_repetitions; ++i) {
                check(cudaMemcpyAsync(transfer.destination, transfer.source, bytes, transfer.kind),
                      "cudaMemcpyAsync(warmup)");
            }
            check(cudaEventRecord(start), "cudaEventRecord(start)");
            for (int i = 0; i < repetitions; ++i) {
                check(cudaMemcpyAsync(transfer.destination, transfer.source, bytes, transfer.kind),
                      "cudaMemcpyAsync(measurement)");
            }
            check(cudaEventRecord(stop), "cudaEventRecord(stop)");
            check(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");
            float elapsed_ms = 0.0f;
            check(cudaEventElapsedTime(&elapsed_ms, start, stop), "cudaEventElapsedTime");
            if (!std::isfinite(elapsed_ms) || elapsed_ms <= 0.0f) {
                std::fprintf(stderr, "Invalid elapsed time for %zu MiB %s\n",
                             size_mib, transfer.direction);
                return EXIT_FAILURE;
            }
            const double gb_per_s = static_cast<double>(bytes) * repetitions / (elapsed_ms * 1e6);
            std::printf("%zu,%s,%.4f,%.2f\n", size_mib, transfer.direction,
                        elapsed_ms / repetitions, gb_per_s);
        }

        check(cudaFree(device_destination), "cudaFree(device_destination)");
        check(cudaFree(device), "cudaFree(device)");
        check(cudaFreeHost(host), "cudaFreeHost");
    }

    check(cudaEventDestroy(stop), "cudaEventDestroy(stop)");
    check(cudaEventDestroy(start), "cudaEventDestroy(start)");
    if (std::fflush(stdout) == EOF) {
        std::perror("write bandwidth CSV");
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
