#include <cmath> // For sqrtf
#include <ctime> // For time functions
#include <cstdlib> // For rand()
#include <cuda_runtime.h> // For CUDA functions
#include <cstdio> // For printf
#include <cstring>   // For `strcpy`
#include <getopt.h>  // For getopt_long
#include <sys/stat.h> // For checking directory existence
#include <sys/types.h> // For checking directory existence
#include <signal.h>  // For catching SIGINT (Ctrl+C)
#include <atomic>    // For safely checking running status
#include <cmath>  // Required for std::isnan()
#include <chrono> // For timing
#include <iostream> // c++ input/output
#include <string> // For std::string
#include <algorithm> // For std::min


// cuda includes
#include "inc/cuda/interaction.cuh"
#include "inc/cuda/vector_functions.cuh" 
#include "inc/cuda/constants.cuh"
#include "inc/cuda/parameters.cuh"
#include "inc/cuda/errors.cuh"
#include "inc/cuda/particle.cuh"
#include "inc/cuda/diagnostics.cuh"
#include "inc/cuda/noise.cuh"


// cpp includes
#include "hdf5_helper.h"
#include "sdl_camera.h"
#include "imgui_panel.h"

// Function to check if a directory exists
bool directory_exists(const std::string &path) {
    struct stat info;
    return (stat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode));
}

// Function to create a directory if it does not exist
bool create_directory(const std::string &path) {
    if (mkdir(path.c_str(), 0777) == 0) {
        std::cout << "Created directory: " << path << std::endl;
        return true;
    } else if (errno == EEXIST) {
        return true; // Directory already exists
    } else {
        std::cerr << "Error: Failed to create directory: " << path << std::endl;
        return false;
    }
}

int main(int argc, char *argv[]) {
    printf("\n === Coulomb Crystal CUDA Nbody Ion Simulation === \n\n");
    printf("  Author: Maximilian Maria Richter\n");
    printf("  Date:   2026-10-07\n");
    printf("  Version: 0.0.1\n");
    printf("  License: UNPUBLISHED / DISCLOSED\n");

    std::string config_path;
    std::string trap_path;
    std::string initial_condition_path;
    std::string output_path = "./output";
    bool headless = false;

    auto print_usage = [&]() {
        std::cout << "Usage: " << argv[0]
                  << " --config parameters.yaml --input initial_condition.h5 [--trap trap.yaml] [--output output_dir] [-g]\n"
                  << "  -c, --config PATH   Simulation parameter YAML file (required)\n"
                  << "  -t, --trap PATH     Trap parameter YAML file (required unless config contains Trap)\n"
                  << "  -i, --input PATH    Initial condition or saved state HDF5 file (required)\n"
                  << "  -o, --output PATH   Output directory (default: ./output)\n"
                  << "  -g, --headless      Disable visualization\n"
                  << "  -h, --help          Show this help\n";
    };
    const option long_options[] = {
        {"config", required_argument, nullptr, 'c'},
        {"trap", required_argument, nullptr, 't'},
        {"input", required_argument, nullptr, 'i'},
        {"output", required_argument, nullptr, 'o'},
        {"headless", no_argument, nullptr, 'g'},
        {"help", no_argument, nullptr, 'h'},
        {nullptr, 0, nullptr, 0}
    };
    int opt;
    while ((opt = getopt_long(argc, argv, "c:t:i:o:gh", long_options, nullptr)) != -1) {
        switch (opt) {
            case 'c': config_path = optarg; break;
            case 't':
                if (optarg[0] == '\0') {
                    std::cerr << "Error: --trap path must be nonempty.\n";
                    return EXIT_FAILURE;
                }
                trap_path = optarg;
                break;
            case 'i': initial_condition_path = optarg; break;
            case 'o': output_path = optarg; break;
            case 'g': headless = true; break;
            case 'h': print_usage(); return EXIT_SUCCESS;
            default: print_usage(); return EXIT_FAILURE;
        }
    }
    if (config_path.empty() || initial_condition_path.empty() || output_path.empty() || optind < argc) {
        std::cerr << "Error: --config and --input are required; paths must be nonempty and positional arguments are not supported.\n";
        print_usage();
        return EXIT_FAILURE;
    }

    // Validate parameters before initializing CUDA or creating output files.
    SimulationParameters params;
    if (!load_parameters(params, config_path, trap_path)) return EXIT_FAILURE;
    if (!load_particle_count(initial_condition_path, params.NUM_PARTICLES)) {
        std::cerr << "Error: Could not read particle count from " << initial_condition_path << std::endl;
        return EXIT_FAILURE;
    }

    // Get the number of CUDA-capable devices
    printf("\n --- CUDA Device Information ---\n\n");
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        fprintf(stderr, "No CUDA devices found.\n");
        return EXIT_FAILURE;
    }
    printf("Device count: %d\n", deviceCount);

    // Choose a device (e.g., device 0)
    int deviceToUse = 0;
    CUDA_CHECK(cudaSetDevice(deviceToUse));

    // Get and print device properties for validation
    cudaDeviceProp deviceProp;
    CUDA_CHECK(cudaGetDeviceProperties(&deviceProp, deviceToUse));
    printf("  Using device %d: %s\n", deviceToUse, deviceProp.name);
    printf("  Compute Capability: %d.%d\n", deviceProp.major, deviceProp.minor);
    printf("  Total Global Memory: %zu bytes\n", deviceProp.totalGlobalMem);
    printf("  Number of SMs: %d\n", deviceProp.multiProcessorCount);
	printf("\n");
    
    if (!directory_exists(output_path)) {
        if (!create_directory(output_path)) return EXIT_FAILURE;
    }
    save_parameters_to_yaml(params, output_path + "/parameters.yaml");
    print_parameters(params);

    SDL_Window *window = nullptr;
    SDL_Renderer *renderer = nullptr;
    SDL_Texture *texture = nullptr;

    if (!headless) {
        if (!initialize_sdl(&window, &renderer, &texture, LOGICAL_WIDTH, LOGICAL_HEIGHT, WINDOW_WIDTH, WINDOW_HEIGHT)) {
            return -1;
        }

        // Initialize ImGui
        if (!imgui_init(window, renderer)) {
            std::cerr << "Failed to initialize ImGui" << std::endl;
            return -1;
        }
    }

    // Slider-controlled orthographic camera
    Camera camera;
    ColorMode colorMode = ColorMode::Uniform;


    // Simulation variables
    bool running = true;
    size_t GRID_DIM = ((params.NUM_PARTICLES + BLOCK_DIM - 1) / BLOCK_DIM);
    int step = 0;
    double temp = 0.0;
    double global_time = 0.0;
    static auto time_start = std::chrono::steady_clock::now();
    auto time_now = std::chrono::steady_clock::now();
    float time_elapsed = 0.0f;
    float time_limit_seconds = 72000.0f;  // Stop after 20 hours

    // Initialize particle data (SoA)
    Particle h_particle;
    hostAllocateParticle(&h_particle, params.NUM_PARTICLES);

    // Device particle arrays (SoA)
    Particle d_particle;
    cudaAllocateParticle(&d_particle, params.NUM_PARTICLES);

    // Device copy of the struct (now a real device-side Particle*)
    Particle* d_particle_ptr;
    cudaMalloc(&d_particle_ptr, sizeof(Particle));
    cudaMemcpy(d_particle_ptr, &d_particle, sizeof(Particle), cudaMemcpyHostToDevice);

    // Device accumulator for the total kinetic energy used by computeTemperature
    double* d_kinetic_energy;
    cudaMalloc(&d_kinetic_energy, sizeof(double));

    // Persistent per-particle force, written once per step by verlet_force_kick
    // and reused as a_n by the next step's half-kick and by FIRE.
    ForceField forces;
    cudaAllocateForceField(&forces, params.NUM_PARTICLES);

    // Four reduction scalars produced as a by-product of the Verlet force evaluation
    double* d_metrics = nullptr;
    double fire_alpha = params.FIRE_ALPHA_START;
    int fire_positive_steps = 0;
    const bool need_metrics = params.FIRE_ENABLED || params.FORCE_CONVERGENCE_THRESHOLD > 0.0;
    if (need_metrics) {
        CUDA_CHECK(cudaMalloc(&d_metrics, 4 * sizeof(double)));
    }

    if (!load_sim_state(initial_condition_path, h_particle, step, global_time, params.NUM_PARTICLES)) {
        std::cerr << "Error: Could not load initial condition from " << initial_condition_path << std::endl;
        return EXIT_FAILURE;
    }

    // Time-based output scheduling
    double next_output_time = params.OUTPUT_START;
    while (next_output_time <= global_time) {
        next_output_time += params.OUTPUT_EVERY;
    }

    // save step
    int save_state_index = 0;
    auto save_state_snapshot = [&]() {
        char state_filename[32];
        snprintf(state_filename, sizeof(state_filename), "state_%05d.h5", save_state_index);
        save_sim_state(output_path + "/" + state_filename, h_particle, step, global_time, params.NUM_PARTICLES);
        ++save_state_index;
    };

    // Copy particle data to device
    CUDA_CHECK(cudaMemcpy(d_particle.x, h_particle.x, params.NUM_PARTICLES * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_particle.y, h_particle.y, params.NUM_PARTICLES * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_particle.z, h_particle.z, params.NUM_PARTICLES * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_particle.vx, h_particle.vx, params.NUM_PARTICLES * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_particle.vy, h_particle.vy, params.NUM_PARTICLES * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_particle.vz, h_particle.vz, params.NUM_PARTICLES * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_particle.q, h_particle.q, params.NUM_PARTICLES * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_particle.m, h_particle.m, params.NUM_PARTICLES * sizeof(double), cudaMemcpyHostToDevice));

    RFAmplitudeNoise noise(params.RF_NOISE_RMS, params.RF_NOISE_CORRELATION_TIME, params.RF_NOISE_SEED);
    upload_rf_noise(noise.current());

    // Velocity Verlet needs a_0 before its first half-kick
    compute_initial_force<<<GRID_DIM, BLOCK_DIM>>>(d_particle_ptr, forces, params, global_time);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // main loop
    printf("\n ---Starting simulation ---\n\n");
    while (global_time < params.TOTAL_TIME && running) {
        if (!headless) {
            imgui_new_frame();
            handleInput(running);
        }

        // FIRE may change params.DT after this step. Retain the actual Verlet
        // interval for time accounting and output scheduling.
        const double step_dt = params.DT;
        const double next_time = global_time + step_dt;

        if (d_metrics != nullptr) {
            CUDA_CHECK(cudaMemset(d_metrics, 0, 4 * sizeof(double)));
        }

        // Velocity Verlet step
        verlet_kick_drift<<<GRID_DIM, BLOCK_DIM>>>(d_particle_ptr, forces, params);
        CUDA_CHECK(cudaGetLastError());
        upload_rf_noise(noise.advance(step_dt));
        // Positions now belong to t + dt; evaluate the RF field at that same time.
        verlet_force_kick<<<GRID_DIM, BLOCK_DIM>>>(d_particle_ptr, forces, params, step, next_time, d_metrics);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        double force_sum = 0.0;
        double metrics[4] = {0.0, 0.0, 0.0, 0.0};
        if (d_metrics != nullptr) {
            CUDA_CHECK(cudaMemcpy(metrics, d_metrics, sizeof(metrics), cudaMemcpyDeviceToHost));
            force_sum = metrics[3];
        }

        if (params.FIRE_ENABLED) {
            const bool downhill = metrics[0] > 0.0;
            if (downhill) {
                ++fire_positive_steps;
                if (fire_positive_steps > params.FIRE_N_MIN) {
                    params.DT = fmin(params.DT * params.FIRE_F_INC, params.FIRE_DT_MAX);
                    fire_alpha *= params.FIRE_F_ALPHA;
                }
            } else {
                fire_positive_steps = 0;
                params.DT *= params.FIRE_F_DEC;
                fire_alpha = params.FIRE_ALPHA_START;
            }

            const double velocity_force_scale =
                (downhill && metrics[2] > 0.0) ? sqrt(metrics[1] / metrics[2]) : 0.0;
            // Only velocities change here
            fire_update_velocity<<<GRID_DIM, BLOCK_DIM>>>(
                d_particle_ptr, params.NUM_PARTICLES, forces,
                fire_alpha, velocity_force_scale, !downhill);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        if (params.FORCE_CONVERGENCE_THRESHOLD > 0.0) {
            printf("Step: %d, Force Sum: %.3e\n", step, force_sum);
            if (force_sum < params.FORCE_CONVERGENCE_THRESHOLD) {
                printf("\n --- Convergence reached at step %d (sum|F| = %.3e < threshold %.3e) --- \n\n",
                       step, force_sum, params.FORCE_CONVERGENCE_THRESHOLD);
                running = false;
            }
        }
        
        if (!headless && step % 1 == 0) { // Render every step
            // Pull current positions/charges to host for the CPU-side ion renderer
            CUDA_CHECK(cudaMemcpy(h_particle.x, d_particle.x, params.NUM_PARTICLES * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_particle.y, d_particle.y, params.NUM_PARTICLES * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_particle.z, d_particle.z, params.NUM_PARTICLES * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_particle.q, d_particle.q, params.NUM_PARTICLES * sizeof(double), cudaMemcpyDeviceToHost));

            int out_w, out_h;
            SDL_GetRendererOutputSize(renderer, &out_w, &out_h);
            SDL_SetRenderDrawColor(renderer, 0, 0, 0, 255);
            SDL_RenderClear(renderer);
            render_ions(renderer, h_particle, params.NUM_PARTICLES, camera, colorMode, out_w, out_h);

            // Render ImGui panels on top
            imgui_render_control_panel(params, step, time_elapsed, camera, colorMode, force_sum, temp);
            imgui_render(renderer);
            SDL_RenderPresent(renderer);
        }
        
        
        // Timestamp the completed state before writing a snapshot.
        ++step;
        global_time = next_time;

        if (params.OUTPUT_PARTICLES && params.OUTPUT_EVERY > 0.0 &&
            global_time + 0.5 * step_dt >= next_output_time) {
            next_output_time += params.OUTPUT_EVERY;
            if (std::isnan(temp)) {
                printf("[ERROR] Kinetic energy is NaN at step %d!\n", step);
            //     running = false;
            }

            // Copy current particle state to host and save it to HDF5
            CUDA_CHECK(cudaMemcpy(h_particle.x,  d_particle.x,  params.NUM_PARTICLES * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_particle.y,  d_particle.y,  params.NUM_PARTICLES * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_particle.z,  d_particle.z,  params.NUM_PARTICLES * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_particle.vx, d_particle.vx, params.NUM_PARTICLES * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_particle.vy, d_particle.vy, params.NUM_PARTICLES * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_particle.vz, d_particle.vz, params.NUM_PARTICLES * sizeof(double), cudaMemcpyDeviceToHost));

            save_state_snapshot();
        }

        time_now = std::chrono::steady_clock::now();
        time_elapsed = std::chrono::duration<float>(time_now - time_start).count();
        if (time_elapsed > time_limit_seconds) {
            printf("\n --- Simulation time limit reached! --- \n\n");
            running = false;
        }
        cudaMemset(d_kinetic_energy, 0, sizeof(double));
        computeTemperature<<<GRID_DIM, BLOCK_DIM>>>(d_particle_ptr, params.NUM_PARTICLES, d_kinetic_energy);
        cudaDeviceSynchronize();
        cudaMemcpy(&temp, d_kinetic_energy, sizeof(double), cudaMemcpyDeviceToHost);
        temp = (2.0 / 3.0) * (temp / params.NUM_PARTICLES) / KB;
        printf("Step: %d, Temperature: %.3e K, Simulation time: %.3e s, Real Time: %.3f s\n", step, temp, global_time, time_elapsed);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Save the final state of the simulation
    CUDA_CHECK(cudaMemcpy(h_particle.x, d_particle.x, params.NUM_PARTICLES * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_particle.y, d_particle.y, params.NUM_PARTICLES * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_particle.z, d_particle.z, params.NUM_PARTICLES * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_particle.vx, d_particle.vx, params.NUM_PARTICLES * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_particle.vy, d_particle.vy, params.NUM_PARTICLES * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_particle.vz, d_particle.vz, params.NUM_PARTICLES * sizeof(double), cudaMemcpyDeviceToHost));
    save_state_snapshot();

    if (!headless) {
        // Shutdown ImGui
        imgui_shutdown();

        // Free textures
        SDL_DestroyTexture(texture);
        SDL_DestroyRenderer(renderer);
        SDL_DestroyWindow(window);
        SDL_Quit();
    }

    // Free device memory
    cudaFreeParticle(&d_particle);
    cudaFree(d_particle_ptr);
    cudaFree(d_kinetic_energy);

    // Free device memory
    if (d_metrics != nullptr) {
        cudaFree(d_metrics);
    }
    cudaFreeForceField(&forces);

    // Free host memory
    hostFreeParticle(&h_particle);

    CHECK_LAST_CUDA_ERROR();

    time_now = std::chrono::steady_clock::now();
    time_elapsed = std::chrono::duration<float>(time_now - time_start).count();
    printf("Average Kernel time per loop: %.3f s\n", time_elapsed / params.STEPS);
    printf("Particle Updates per Second: %f MPUPS\n", ((params.STEPS * params.NUM_PARTICLES) / time_elapsed)/1e6f);
    printf("\n --- End of Simulation ---\n");
    return 0;
}
