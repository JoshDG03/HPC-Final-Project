// Host code uses the CUDA Runtime library-loading API (CUDA 12.6+).
#include <cuda_runtime_api.h>
#include <algorithm>
#include <new>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

struct DeviceBatch {
    int rows, columns, block;
    double intercept;
    double *z = nullptr, *weights = nullptr, *scores = nullptr;
    cudaLibrary_t library = nullptr;
    cudaKernel_t kernel = nullptr;
    cudaEvent_t start = nullptr, end = nullptr;
};

#define CHECK(call) do { const cudaError_t e = (call); if (e != cudaSuccess) return e; } while (0)

API const char *gpu_error(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}

// Publish a partially initialized handle so the caller can release it on ANY failure.
API int gpu_create(DeviceBatch **out, const char *ptx, int rows, int columns,
                   int block, const double *weights, double intercept) {
    if (rows < 0 || columns <= 0 || block <= 0) return cudaErrorInvalidValue;
    DeviceBatch *b = new (std::nothrow) DeviceBatch{};
    if (!b) return cudaErrorMemoryAllocation;
    *out = b;
    b->rows = rows;
    b->columns = columns;
    b->block = block;
    b->intercept = intercept;
    CHECK(cudaSetDevice(0));
    int max_threads;
    CHECK(cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerBlock, 0));
    if (block > max_threads) return cudaErrorInvalidConfiguration;
    CHECK(cudaLibraryLoadData(&b->library, ptx, nullptr, nullptr, 0, nullptr, nullptr, 0));
    CHECK(cudaLibraryGetKernel(&b->kernel, b->library, "logistic"));
    const size_t capacity = static_cast<size_t>(std::max(1, rows));
    CHECK(cudaMalloc(reinterpret_cast<void **>(&b->z), capacity * columns * sizeof(double)));
    CHECK(cudaMalloc(reinterpret_cast<void **>(&b->scores), capacity * sizeof(double)));
    CHECK(cudaMalloc(reinterpret_cast<void **>(&b->weights), columns * sizeof(double)));
    CHECK(cudaMemcpy(b->weights, weights, columns * sizeof(double), cudaMemcpyHostToDevice));
    CHECK(cudaEventCreate(&b->start));
    CHECK(cudaEventCreate(&b->end));
    return cudaSuccess;
}

API int gpu_score(DeviceBatch *b, const double *z, double *scores, float *kernel_ms) {
    *kernel_ms = 0;
    if (!b->rows) return cudaSuccess;
    const size_t rows = static_cast<size_t>(b->rows);
    CHECK(cudaMemcpy(b->z, z, rows * b->columns * sizeof(double), cudaMemcpyHostToDevice));
    void *args[] = {&b->z, &b->weights, &b->intercept, &b->rows, &b->columns, &b->scores};
    const dim3 grid(static_cast<unsigned int>((rows + b->block - 1) / b->block));
    CHECK(cudaEventRecord(b->start));
    CHECK(cudaLaunchKernel(b->kernel, grid, dim3(b->block), args, 0, nullptr));
    CHECK(cudaEventRecord(b->end));
    CHECK(cudaEventSynchronize(b->end));
    CHECK(cudaEventElapsedTime(kernel_ms, b->start, b->end));
    CHECK(cudaMemcpy(scores, b->scores, rows * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK(cudaDeviceSynchronize());
    return cudaSuccess;
}

API int gpu_destroy(DeviceBatch *b) {
    if (!b) return cudaSuccess;
    // Release every acquired resource, even if an earlier release failed.
    cudaError_t first = cudaSuccess;
    auto check_release = [&](cudaError_t e) {
        if (first == cudaSuccess) first = e;
    };
    if (b->end) check_release(cudaEventDestroy(b->end));
    if (b->start) check_release(cudaEventDestroy(b->start));
    if (b->scores) check_release(cudaFree(b->scores));
    if (b->z) check_release(cudaFree(b->z));
    if (b->weights) check_release(cudaFree(b->weights));
    if (b->library) check_release(cudaLibraryUnload(b->library));
    delete b;
    return first;
}
