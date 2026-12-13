// Independent CUDA C++ translation unit. Each thread owns one output row.
extern "C" __global__ void logistic(const double *z, const double *weights,
                                    double intercept, int rows, int columns,
                                    double *probability) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= static_cast<unsigned int>(rows)) return;
    double sum = intercept;
    const double *row = z + static_cast<unsigned long long>(i) * columns;
    for (int j = 0; j < columns; ++j) sum += row[j] * weights[j];
    const double e = exp(-fabs(sum));
    probability[i] = sum >= 0 ? 1.0 / (1.0 + e) : e / (1.0 + e);
}
