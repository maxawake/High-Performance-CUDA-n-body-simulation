#ifndef PARAMETERS_CUH
#define PARAMETERS_CUH

#include <iostream>
#include <fstream>
#include <cmath>  // For sqrt and M_PI
#include <cstring>  // For strcpy
#include <cuda_runtime.h>
#include "constants.cuh"
#include "trap.cuh"
#include <yaml-cpp/yaml.h>

// Need a structure to hold all simulation parameters for CUDA kernels
struct SimulationParameters {
    // Output parameters
    bool OUTPUT_PARTICLES;
    double OUTPUT_EVERY; // seconds of simulation time between outputs (time-based, not step-based, so it stays correct with adaptive timesteps)
    double OUTPUT_START; // simulation time [s] at which output starts

    // Simulation parameters
    size_t NUM_PARTICLES; // Derived from the input HDF5 arrays, not YAML
    double TOTAL_TIME;
    double DT;
    int STEPS;
    double DAMPING;
    bool PSEUDO_POTENTIAL; // Use the pseudo-harmonic trap instead of the time-dependent RF trap
    // Sum of |F_i| = |q_i * E_i| over all particles, checked once per step;
    // the simulation stops early once it drops below this. <= 0 disables the check.
    double FORCE_CONVERGENCE_THRESHOLD;

    TrapParameters TRAP;

    // Shared fractional RF amplitude noise (Ornstein-Uhlenbeck process).
    double RF_NOISE_RMS; // Dimensionless; zero disables noise
    double RF_NOISE_CORRELATION_TIME; // Seconds
    unsigned int RF_NOISE_SEED;

    // Fast Inertial Relaxation Engine (FIRE). Velocity Verlet still advances x
    // and v; FIRE only adapts DT and projects the completed-step velocity
    // toward F, reusing the force the Verlet step already computed.
    bool FIRE_ENABLED;
    double FIRE_DT_MAX;
    double FIRE_ALPHA_START;
    int FIRE_N_MIN;
    double FIRE_F_INC;
    double FIRE_F_DEC;
    double FIRE_F_ALPHA;
};

inline bool load_parameters(SimulationParameters& params, const std::string &filename,
                            const std::string &trap_filename = "") {
    // Sane defaults so that a partial/failed parse never leaves params
    // holding uninitialized garbage (which previously caused crashes,
    // e.g. HDF5 chunk-size errors from a garbage NUM_PARTICLES).
    params.OUTPUT_PARTICLES = false;
    params.OUTPUT_EVERY = 1.0;
    params.OUTPUT_START = 0.0;
    params.NUM_PARTICLES = 0;
    params.TOTAL_TIME = 0.0;
    params.DT = 1e-6;
    params.STEPS = 0;
    params.DAMPING = 0.0;
    params.PSEUDO_POTENTIAL = false;
    params.FORCE_CONVERGENCE_THRESHOLD = 0.0;
    params.TRAP = {};
    params.RF_NOISE_RMS = 0.0;
    params.RF_NOISE_CORRELATION_TIME = 1e-7;
    params.RF_NOISE_SEED = 12345;
    params.FIRE_ENABLED = false;
    params.FIRE_DT_MAX = 0.0;
    params.FIRE_ALPHA_START = 0.1;
    params.FIRE_N_MIN = 5;
    params.FIRE_F_INC = 1.1;
    params.FIRE_F_DEC = 0.5;
    params.FIRE_F_ALPHA = 0.99;

    try {
        YAML::Node data = YAML::LoadFile(filename);

        // A separate trap file overrides an embedded Trap section, allowing
        // saved effective parameters to be loaded again without --trap.
        const YAML::Node trap_data = trap_filename.empty() ? data : YAML::LoadFile(trap_filename);
        const YAML::Node trap = trap_data["Trap"];
        if (!trap || !trap.IsMap()) {
            std::cerr << "Error: A Trap section is required; supply --trap PATH or include Trap in the simulation YAML." << std::endl;
            return false;
        }
        params.TRAP.f_RF = trap["f_RF"].as<double>();
        params.TRAP.VDC = trap["VDC"].as<double>();
        params.TRAP.VRF = trap["VRF"].as<double>();
        params.TRAP.rho = trap["rho"].as<double>();
        params.TRAP.d = trap["d"].as<double>();
        params.TRAP.alpha = trap["alpha"].as<double>();
        params.TRAP.kappa_x = trap["kappa_x"].as<double>();
        params.TRAP.kappa_y = trap["kappa_y"].as<double>();
        params.TRAP.kappa_z = trap["kappa_z"].as<double>();
        const double trap_values[] = {
            params.TRAP.f_RF, params.TRAP.VDC, params.TRAP.VRF,
            params.TRAP.rho, params.TRAP.d, params.TRAP.alpha,
            params.TRAP.kappa_x, params.TRAP.kappa_y, params.TRAP.kappa_z
        };
        for (double value : trap_values) {
            if (!std::isfinite(value)) {
                std::cerr << "Invalid Trap parameters: all values must be finite." << std::endl;
                return false;
            }
        }
        if (params.TRAP.f_RF <= 0.0 || params.TRAP.rho <= 0.0 || params.TRAP.d <= 0.0) {
            std::cerr << "Invalid Trap parameters: f_RF, rho and d must be > 0." << std::endl;
            return false;
        }

        // Output parameters
        params.OUTPUT_PARTICLES = data["Output"]["OUTPUT_PARTICLES"].as<bool>();
        params.OUTPUT_EVERY = data["Output"]["OUTPUT_EVERY"].as<double>();
        params.OUTPUT_START = data["Output"]["OUTPUT_START"].as<double>();

        // Simulation parameters
        params.TOTAL_TIME = data["Simulation"]["TOTAL_TIME"].as<double>();
        params.STEPS = data["Simulation"]["STEPS"].as<int>();
        params.DT = data["Simulation"]["DT"].as<double>();
        params.PSEUDO_POTENTIAL = data["Simulation"]["PSEUDO_POTENTIAL"] ? data["Simulation"]["PSEUDO_POTENTIAL"].as<bool>() : false;
        // Fallback to 0.0 (no damping) if missing, for backward compatibility with older parameter files.
        params.DAMPING = data["Simulation"]["DAMPING"] ? data["Simulation"]["DAMPING"].as<double>() : 0.0;
        // Fallback to 0.0 (disabled) if missing, for backward compatibility with older parameter files.
        params.FORCE_CONVERGENCE_THRESHOLD = data["Simulation"]["FORCE_CONVERGENCE_THRESHOLD"] ? data["Simulation"]["FORCE_CONVERGENCE_THRESHOLD"].as<double>() : 0.0;
        // Optional for compatibility with existing configurations.
        const YAML::Node noise = data["RFNoise"];
        if (noise) {
            params.RF_NOISE_RMS = noise["RMS"] ? noise["RMS"].as<double>() : params.RF_NOISE_RMS;
            params.RF_NOISE_CORRELATION_TIME = noise["CORRELATION_TIME"] ? noise["CORRELATION_TIME"].as<double>() : params.RF_NOISE_CORRELATION_TIME;
            params.RF_NOISE_SEED = noise["SEED"] ? noise["SEED"].as<unsigned int>() : params.RF_NOISE_SEED;
        }
        if (!std::isfinite(params.RF_NOISE_RMS) || params.RF_NOISE_RMS < 0.0 ||
            !std::isfinite(params.RF_NOISE_CORRELATION_TIME) || params.RF_NOISE_CORRELATION_TIME <= 0.0) {
            std::cerr << "Invalid RFNoise parameters: RMS must be finite and >= 0; CORRELATION_TIME must be finite and > 0 seconds." << std::endl;
            return false;
        }

        const YAML::Node fire = data["FIRE"];
        params.FIRE_ENABLED = fire && fire["ENABLED"] ? fire["ENABLED"].as<bool>() : false;
        params.FIRE_DT_MAX = fire && fire["DT_MAX"] ? fire["DT_MAX"].as<double>() : 10.0 * params.DT;
        params.FIRE_ALPHA_START = fire && fire["ALPHA_START"] ? fire["ALPHA_START"].as<double>() : 0.1;
        params.FIRE_N_MIN = fire && fire["N_MIN"] ? fire["N_MIN"].as<int>() : 5;
        params.FIRE_F_INC = fire && fire["F_INC"] ? fire["F_INC"].as<double>() : 1.1;
        params.FIRE_F_DEC = fire && fire["F_DEC"] ? fire["F_DEC"].as<double>() : 0.5;
        params.FIRE_F_ALPHA = fire && fire["F_ALPHA"] ? fire["F_ALPHA"].as<double>() : 0.99;

        if (params.FIRE_ENABLED &&
            (params.FIRE_DT_MAX <= 0.0 || params.FIRE_ALPHA_START < 0.0 || params.FIRE_ALPHA_START > 1.0 ||
             params.FIRE_N_MIN < 0 || params.FIRE_F_INC < 1.0 || params.FIRE_F_DEC <= 0.0 || params.FIRE_F_DEC >= 1.0 ||
             params.FIRE_F_ALPHA <= 0.0 || params.FIRE_F_ALPHA > 1.0)) {
            std::cerr << "Invalid FIRE parameters; disabling FIRE." << std::endl;
            params.FIRE_ENABLED = false;
        }

        std::cout << "Parameters loaded successfully!" << std::endl;
        return true;
    } catch (const YAML::Exception &e) {
        std::cerr << "Error: Could not load parameters from " << filename;
        if (!trap_filename.empty()) std::cerr << " (trap file: " << trap_filename << ")";
        std::cerr << ": " << e.what() << std::endl;
        return false;
    }
}

inline void save_parameters_to_yaml(const SimulationParameters &params, const std::string &filename) {
    YAML::Node data;

    // Output parameters
    data["Output"]["OUTPUT_PARTICLES"] = params.OUTPUT_PARTICLES;
    data["Output"]["OUTPUT_EVERY"] = params.OUTPUT_EVERY;
    data["Output"]["OUTPUT_START"] = params.OUTPUT_START;

    // Simulation parameters
    data["Simulation"]["TOTAL_TIME"] = params.TOTAL_TIME;
    data["Simulation"]["DT"] = params.DT;
    data["Simulation"]["STEPS"] = params.STEPS;
    data["Simulation"]["DAMPING"] = params.DAMPING;
    data["Simulation"]["PSEUDO_POTENTIAL"] = params.PSEUDO_POTENTIAL;
    data["Simulation"]["FORCE_CONVERGENCE_THRESHOLD"] = params.FORCE_CONVERGENCE_THRESHOLD;
    data["Trap"]["f_RF"] = params.TRAP.f_RF;
    data["Trap"]["VDC"] = params.TRAP.VDC;
    data["Trap"]["VRF"] = params.TRAP.VRF;
    data["Trap"]["rho"] = params.TRAP.rho;
    data["Trap"]["d"] = params.TRAP.d;
    data["Trap"]["alpha"] = params.TRAP.alpha;
    data["Trap"]["kappa_x"] = params.TRAP.kappa_x;
    data["Trap"]["kappa_y"] = params.TRAP.kappa_y;
    data["Trap"]["kappa_z"] = params.TRAP.kappa_z;
    data["RFNoise"]["RMS"] = params.RF_NOISE_RMS;
    data["RFNoise"]["CORRELATION_TIME"] = params.RF_NOISE_CORRELATION_TIME;
    data["RFNoise"]["SEED"] = params.RF_NOISE_SEED;
    data["FIRE"]["ENABLED"] = params.FIRE_ENABLED;
    data["FIRE"]["DT_MAX"] = params.FIRE_DT_MAX;
    data["FIRE"]["ALPHA_START"] = params.FIRE_ALPHA_START;
    data["FIRE"]["N_MIN"] = params.FIRE_N_MIN;
    data["FIRE"]["F_INC"] = params.FIRE_F_INC;
    data["FIRE"]["F_DEC"] = params.FIRE_F_DEC;
    data["FIRE"]["F_ALPHA"] = params.FIRE_F_ALPHA;

    // Save to file
    std::ofstream file(filename);
    if (file.is_open()) {
        file << data;
        file.close();
        std::cout << "Parameters saved to " << filename << " successfully!" << std::endl;
    } else {
        std::cerr << "Error: Could not open file for writing." << std::endl;
    }
}

inline void print_parameters(SimulationParameters params) {
    printf("\n --- Simulation parameters --- \n\n");
    printf("Output parameters:\n");
    printf("OUTPUT_PARTICLES: %d\n", params.OUTPUT_PARTICLES);
    printf("OUTPUT_EVERY: %.3e s\n", params.OUTPUT_EVERY);
    printf("OUTPUT_START: %.3e s\n", params.OUTPUT_START);
    printf("\n");

    printf("Simulation parameters:\n");
    printf("NUM_PARTICLES: %zu\n", params.NUM_PARTICLES);
    printf("TOTAL_TIME: %.3e\n", params.TOTAL_TIME);
    printf("DT: %.3e\n", params.DT);
    printf("STEPS: %d\n", params.STEPS);
    printf("PSEUDO_POTENTIAL: %s\n", params.PSEUDO_POTENTIAL ? "true" : "false");
    printf("DAMPING: %.3e [1/s]\n", params.DAMPING);
    printf("FORCE_CONVERGENCE_THRESHOLD: %.3e [N] (%s)\n", params.FORCE_CONVERGENCE_THRESHOLD, params.FORCE_CONVERGENCE_THRESHOLD > 0.0 ? "enabled" : "disabled");
    printf("Trap: f_RF=%.6e Hz, VDC=%.6g V, VRF=%.6g V\n",
           params.TRAP.f_RF, params.TRAP.VDC, params.TRAP.VRF);
    printf("      rho=%.6e m, d=%.6e m, alpha=%.6g, kappa=(%.6g, %.6g, %.6g)\n",
           params.TRAP.rho, params.TRAP.d, params.TRAP.alpha,
           params.TRAP.kappa_x, params.TRAP.kappa_y, params.TRAP.kappa_z);
    printf("RFNoise: RMS=%.3e (fractional), CORRELATION_TIME=%.3e s, SEED=%u\n",
           params.RF_NOISE_RMS, params.RF_NOISE_CORRELATION_TIME, params.RF_NOISE_SEED);
    printf("FIRE: %s (DT_MAX=%.3e, ALPHA_START=%.3f, N_MIN=%d)\n",
           params.FIRE_ENABLED ? "enabled" : "disabled", params.FIRE_DT_MAX,
           params.FIRE_ALPHA_START, params.FIRE_N_MIN);
    printf("\n");
}

#endif // PARAMETERS_CUH
