#ifndef NOISE_CUH
#define NOISE_CUH

#include <cmath>
#include <random>
#include <cuda_runtime.h>

__constant__ double rf_fractional_noise;

class RFAmplitudeNoise {
public:
    RFAmplitudeNoise(double rms, double correlation_time, unsigned int seed)
        : rng(seed), normal(0.0, 1.0), rms(rms), tau(correlation_time) {
        value = rms * normal(rng);
    }

    double current() const {
        return value;
    }

    double advance(double dt) {
        const double decay = std::exp(-dt / tau);
        const double innovation = rms * std::sqrt(-std::expm1(-2.0 * dt / tau));
        value = decay * value + innovation * normal(rng);
        return value;
    }

private:
    std::mt19937_64 rng;
    std::normal_distribution<double> normal;
    double rms;
    double tau;
    double value;
};

void upload_rf_noise(double value) {
    cudaMemcpyToSymbol(rf_fractional_noise, &value, sizeof(value));
}

#endif // NOISE_CUH