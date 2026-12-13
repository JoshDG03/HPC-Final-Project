// Both paths use these same scalar row functions, precision and compiler flags.
#include <cmath>
#include <cstddef>
#include <omp.h>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

static inline void transform_row(const double *raw, const double *median,
                                 const double *mean, const double *scale,
                                 double *z, int columns) {
    for (int j = 0; j < columns; ++j) {
        const double x = std::isfinite(raw[j]) ? raw[j] : median[j];
        z[j] = (x - mean[j]) / scale[j];
    }
}

static inline double score_row(const double *z, const double *weights,
                               double intercept, int columns) {
    double sum = intercept;
    for (int j = 0; j < columns; ++j) sum += z[j] * weights[j];
    const double e = std::exp(-std::abs(sum));
    return sum >= 0 ? 1.0 / (1.0 + e) : e / (1.0 + e);
}

// Also used by CUDA, so the standardized host records are identical.
API double preprocess_seq(const double *raw, std::ptrdiff_t rows, int columns,
                          const double *median, const double *mean,
                          const double *scale, double *z) {
    const double start = omp_get_wtime();
    for (std::ptrdiff_t i = 0; i < rows; ++i)
        transform_row(raw + i * columns, median, mean, scale, z + i * columns, columns);
    return omp_get_wtime() - start;
}

API void cpu_pipeline(const double *raw, std::ptrdiff_t rows, int columns,
                      const double *median, const double *mean, const double *scale,
                      double *z, const double *weights, double intercept,
                      double *probability, int threads, int schedule, int chunk,
                      double *preprocess_seconds, double *score_seconds, int *team) {
    if (threads == 0) {
        *team = 1;
        *preprocess_seconds = preprocess_seq(raw, rows, columns, median, mean, scale, z);
        const double start = omp_get_wtime();
        for (std::ptrdiff_t i = 0; i < rows; ++i)
            probability[i] = score_row(z + i * columns, weights, intercept, columns);
        *score_seconds = omp_get_wtime() - start;
        return;
    }

    omp_set_dynamic(0);
    const omp_sched_t kinds[] = {omp_sched_static, omp_sched_dynamic, omp_sched_guided};
    omp_set_schedule(kinds[schedule], chunk);
    // The combined parallel-for includes team entry, scheduling and the implicit join.
    // Only the worker assigned row zero writes the team-size diagnostic.
    *team = 0;
    const double start = omp_get_wtime();
    #pragma omp parallel for num_threads(threads) schedule(runtime)
    for (std::ptrdiff_t i = 0; i < rows; ++i) {
        if (i == 0) *team = omp_get_num_threads();
        transform_row(raw + i * columns, median, mean, scale, z + i * columns, columns);
    }
    const double middle = omp_get_wtime();
    #pragma omp parallel for num_threads(threads) schedule(runtime)
    for (std::ptrdiff_t i = 0; i < rows; ++i)
        probability[i] = score_row(z + i * columns, weights, intercept, columns);
    *preprocess_seconds = middle - start;
    *score_seconds = omp_get_wtime() - middle;
}
