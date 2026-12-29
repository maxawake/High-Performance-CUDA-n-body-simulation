// Run the production Verlet kernels on progressively larger SM partitions.
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include "inc/cuda/interaction.cuh"

static void check(CUresult status) {
    if (status == CUDA_SUCCESS) return;
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    fprintf(stderr, "CUDA driver error %d: %s\n", status, message ? message : "unknown");
    exit(EXIT_FAILURE);
}

__global__ void init_lattice(Particle p, int n, int side) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double center = (side - 1) * 0.5;
    p.x[i] = (i % side - center) * 5e-6;
    p.y[i] = (i / side % side - center) * 5e-6;
    p.z[i] = (i / (side * side) - center) * 5e-6;
    p.vx[i] = p.vy[i] = p.vz[i] = 0;
    p.m[i] = 40 * M0;
    p.q[i] = Q0;
}

template<int Tile = BLOCK_DIM>
static double measure(SimulationParameters params, int n, int steps, cudaStream_t stream, bool quick = false) {
    params.NUM_PARTICLES = n;
    int blocks = (n + Tile - 1) / Tile;
    Particle p, *device;
    ForceField forces;
    cudaAllocateParticle(&p, n);
    cudaAllocateForceField(&forces, n);
    CUDA_CHECK(cudaMalloc(&device, sizeof(p)));
    CUDA_CHECK(cudaMemcpyAsync(device, &p, sizeof(p), cudaMemcpyHostToDevice, stream));
    init_lattice<<<blocks, Tile, 0, stream>>>(p, n, ceil(cbrt(double(n))));
    CUDA_CHECK(cudaGetLastError());
    if (quick) {
        // Start at rest with a zero first kick. The timed step still evaluates
        // every pair, without a second O(N^2) evaluation during setup.
        for (auto f : {forces.fx, forces.fy, forces.fz})
            CUDA_CHECK(cudaMemsetAsync(f, 0, n * sizeof(double), stream));
    } else {
        compute_initial_force<Tile><<<blocks, Tile, 0, stream>>>(device, forces, params, 0);
    }
    CUDA_CHECK(cudaGetLastError());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    int step = 0;
    auto advance = [&]() {
        verlet_kick_drift<<<blocks, Tile, 0, stream>>>(device, forces, params);
        CUDA_CHECK(cudaGetLastError());
        verlet_force_kick<Tile><<<blocks, Tile, 0, stream>>>(
            device, forces, params, step, (step + 1) * params.DT, nullptr);
        CUDA_CHECK(cudaGetLastError());
        ++step;
    };
    if (!quick) {
        advance();
        advance();
    }
    std::array<float, 3> samples{};
    int repeats = quick && n > 10000 ? 1 : 3;
    for (int j = 0; j < repeats; ++j) {
        float& ms = samples[j];
        CUDA_CHECK(cudaEventRecord(start, stream));
        for (int i = 0; i < steps; ++i) advance();
        CUDA_CHECK(cudaEventRecord(stop, stream));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(device));
    cudaFreeParticle(&p);
    cudaFreeForceField(&forces);
    std::sort(samples.begin(), samples.begin() + repeats);
    return samples[repeats / 2] / (1000.0 * steps);
}

template<int Tile>
static void benchmark_block(SimulationParameters params, int n, int steps, bool range) {
    if (range) {
        measure<Tile>(params, 1024, 1, nullptr);
        for (int count : {100, 200, 500, 1000, 1500, 2000, 3000, 4000, 5000,
                          6000, 7500, 8192, 10000, 12500, 15000, 20000, 25000,
                          30000, 40000, 50000, 75000, 100000}) {
            if (count > n) break;
            double seconds = measure<Tile>(params, count, steps, nullptr, true);
            printf("RANGE %d %d %d %.12g\n", count, Tile, count > 10000 ? 1 : 3, seconds);
            fflush(stdout);
        }
        return;
    }
    double seconds = measure<Tile>(params, n, steps, nullptr);
    printf("BLOCK %d %.12g\n", Tile, seconds);
    fflush(stdout);
}

int main(int argc, char** argv) {
    bool sweep = argc == 4 && std::string(argv[3]) == "--blocks";
    bool range = (argc == 4 || argc == 5) && std::string(argv[3]) == "--block-range";
    bool compare = argc == 4 && std::string(argv[3]) == "--compare-scaling";
    if (argc != 3 && !sweep && !range && !compare) return EXIT_FAILURE;
    int particles = atoi(argv[1]), steps = atoi(argv[2]);
    if (particles < 1 || steps < 1) return EXIT_FAILURE;
    SimulationParameters params{};
    if (!load_parameters(params, "config/parameters.yaml", "config/traps/params_vera.yaml"))
        return EXIT_FAILURE;
    params.FIRE_ENABLED = false;
    params.PSEUDO_POTENTIAL = true;

    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (%d SMs)\n", prop.name, prop.multiProcessorCount);
    if (sweep || range) {
        using Trial = void (*)(SimulationParameters, int, int, bool);
        const Trial trials[] = {
            benchmark_block<32>, benchmark_block<64>, benchmark_block<96>,
            benchmark_block<128>, benchmark_block<160>, benchmark_block<192>,
            benchmark_block<224>, benchmark_block<256>, benchmark_block<384>,
            benchmark_block<512>, benchmark_block<576>, benchmark_block<640>,
            benchmark_block<704>, benchmark_block<768>, benchmark_block<832>,
            benchmark_block<896>, benchmark_block<960>, benchmark_block<1024>
        };
        // Reverse the order on the second pass to check for clock drift.
        // An optional first trial index allows a partial range sweep to resume.
        int first = argc == 5 ? atoi(argv[4]) : 0;
        if (first < 0 || first >= int(std::end(trials) - std::begin(trials))) return EXIT_FAILURE;
        for (auto it = std::begin(trials) + first; it != std::end(trials); ++it)
            (*it)(params, particles, steps, range);
        if (range) return EXIT_SUCCESS;
        for (auto it = std::rbegin(trials); it != std::rend(trials); ++it)
            (*it)(params, particles, steps, false);
        return EXIT_SUCCESS;
    }
    CUdevResource all;
    check(cuDeviceGetDevResource(0, &all, CU_DEV_RESOURCE_TYPE_SM));
    unsigned total = all.sm.smCount;
    unsigned previous = 0;
    for (unsigned divisor : {16u, 8u, 4u, 2u, 1u}) {
        CUgreenCtx green = nullptr;
        CUstream stream = nullptr;
        unsigned sms = total;
        if (divisor > 1) {
            CUdevResource group;
            unsigned count = 1;
            check(cuDevSmResourceSplitByCount(&group, &count, &all, nullptr, 0,
                                              (total + divisor - 1) / divisor));
            if (!count) continue;
            sms = group.sm.smCount;
            if (sms <= previous || sms == total) continue;
            CUdevResourceDesc desc;
            check(cuDevResourceGenerateDesc(&desc, &group, 1));
            check(cuGreenCtxCreate(&green, desc, 0, CU_GREEN_CTX_DEFAULT_STREAM));
            check(cuGreenCtxStreamCreate(&stream, green, CU_STREAM_NON_BLOCKING, 0));
        }
        // Keep N^2 / SM approximately constant for the all-pairs force.
        int weak = lround(particles * sqrt(double(sms) / total));
        auto run = [&](int tile, auto measure_tile) {
            double strong_s = measure_tile(params, particles, steps, stream, false);
            double weak_s = weak == particles ? strong_s : measure_tile(params, weak, steps, stream, false);
            printf("RESULT %d %u %d %.12g %d %.12g\n", tile, sms, particles, strong_s, weak, weak_s);
        };
        if (compare) {
            // Previous full-GPU winners for the sampled particle range plus the baseline.
            run(32, measure<32>);
            run(64, measure<64>);
            run(96, measure<96>);
            run(160, measure<160>);
            run(512, measure<512>);
        } else {
            run(BLOCK_DIM, measure<BLOCK_DIM>);
        }
        fflush(stdout);
        if (green) {
            check(cuStreamDestroy(stream));
            check(cuGreenCtxDestroy(green));
        }
        previous = sms;
    }
}
