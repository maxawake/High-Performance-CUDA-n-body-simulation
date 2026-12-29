#ifndef INTERACTION_CUH
#define INTERACTION_CUH

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <curand_kernel.h>

#include "constants.cuh"
#include "parameters.cuh"
#include "vector_functions.cuh"
#include "particle.cuh"
#include "noise.cuh"

__device__ void particle_interaction(const double3 &point, const double3 &charge_position, const double3 &charge_velocity, const double &charge, double3 &B, double3 &E, const SimulationParameters& p) {
    double3 r_vec = vector_subtract(point, charge_position); // This way so E and B field are positive
    double r = vector_norm(r_vec);

    // Electric field of a charge
    double inv_r = rsqrt(vector_dot(r_vec, r_vec) + SMOOTHING * SMOOTHING);
    double E_factor =
        (charge * (1.0 / (4.0 * M_PI * EPS0)))
        * inv_r * inv_r * inv_r;

    // update electric field components
    E.x += r_vec.x * E_factor;
    E.y += r_vec.y * E_factor;
    E.z += r_vec.z * E_factor;
}

template<int Tile>
__device__ void compute_forces(Particle* particle, int global_id, const double3 &position, double mass, double charge, const SimulationParameters& params, double time, double3 &E, double3 &B) {
    __shared__ double3 shared_pos[Tile];
    __shared__ double3 shared_vel[Tile];
    __shared__ double shared_charge[Tile];

    int tid = threadIdx.x;

    E = make_double3(0.0, 0.0, 0.0);
    B = make_double3(0.0, 0.0, 0.0);

    if (params.PSEUDO_POTENTIAL) {
        pseudo_harmonic(position, mass, charge, E, params.TRAP);
    } else {
        paul_trap(position, mass, charge, E, params.TRAP, time, rf_fractional_noise);
    }

    /* --- MAIN INTERACTION LOOP --- */
    // Compute the interaction with all other particles using shared memory and tiling
    for (int tile = 0; tile < (params.NUM_PARTICLES + Tile - 1) / Tile; tile++) {
        int shared_idx = tile * Tile + tid;

        // Load particle data into shared memory
        if (shared_idx < params.NUM_PARTICLES) {
            shared_pos[tid] = make_double3(particle->x[shared_idx], particle->y[shared_idx], particle->z[shared_idx]);
            shared_vel[tid] = make_double3(particle->vx[shared_idx], particle->vy[shared_idx], particle->vz[shared_idx]);
            shared_charge[tid] = particle->q[shared_idx];
        }
        __syncthreads(); // Wait for all threads to finish loading

        // Compute interactions with particles in the shared memory tile
        for (int j = 0; j < Tile && (tile * Tile + j) < params.NUM_PARTICLES; j++) {
            if (global_id == tile * Tile + j) continue;
                particle_interaction(position, shared_pos[j], shared_vel[j], shared_charge[j], B, E, params);
        }
        __syncthreads(); // Wait for all threads to finish computing interactions
    }
    /* --- MAIN INTERACTION LOOP --- */
}


// Convenience accessor: the Lorentz force reduces to F = qE here (B is unused
// by the current field model), and a = F/m.
__device__ inline double3 electric_force(const double3 &E, double charge) {
    return vector_scale(E, charge);
}

// --- Velocity Verlet (kick-drift-kick leapfrog) ---
template<int Tile = BLOCK_DIM>
__global__ void compute_initial_force(Particle* particle, ForceField force, SimulationParameters params, double time) {
    int global_id = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = global_id < params.NUM_PARTICLES;

    double3 position = valid ? make_double3(particle->x[global_id], particle->y[global_id], particle->z[global_id]) : make_double3(0.0, 0.0, 0.0);
    double charge = valid ? particle->q[global_id] : 1.0;
    double mass = valid ? particle->m[global_id] : 1.0;

    double3 E, B;
    compute_forces<Tile>(particle, global_id, position, mass, charge, params, time, E, B);

    if (!valid) return;

    double3 F = electric_force(E, charge);
    force.fx[global_id] = F.x;
    force.fy[global_id] = F.y;
    force.fz[global_id] = F.z;
}

// First half-kick + drift. Uses the stored force from the end of the previous
// step, so this kernel performs no O(N^2) work at all.
__global__ void verlet_kick_drift(Particle* particle, ForceField force, SimulationParameters params) {
    int global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= params.NUM_PARTICLES) return;

    double mass = particle->m[global_id];
    double half_dt_over_m = 0.5 * params.DT / mass;

    double vx = particle->vx[global_id] + half_dt_over_m * force.fx[global_id];
    double vy = particle->vy[global_id] + half_dt_over_m * force.fy[global_id];
    double vz = particle->vz[global_id] + half_dt_over_m * force.fz[global_id];

    particle->vx[global_id] = vx;
    particle->vy[global_id] = vy;
    particle->vz[global_id] = vz;

    particle->x[global_id] += params.DT * vx;
    particle->y[global_id] += params.DT * vy;
    particle->z[global_id] += params.DT * vz;
}

// Force at the new positions + second half-kick
template<int Tile = BLOCK_DIM>
__global__ void verlet_force_kick(Particle* particle, ForceField force, SimulationParameters params, int step, double time, double* metrics) {
    int global_id = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = global_id < params.NUM_PARTICLES;

    double3 position = valid ? make_double3(particle->x[global_id], particle->y[global_id], particle->z[global_id]) : make_double3(0.0, 0.0, 0.0);
    double charge = valid ? particle->q[global_id] : 1.0;
    double mass = valid ? particle->m[global_id] : 1.0;

    // Every thread of the block must reach this call: it contains __syncthreads().
    double3 E, B;
    compute_forces<Tile>(particle, global_id, position, mass, charge, params, time, E, B);

    if (!valid) return;

    double3 F = electric_force(E, charge);
    force.fx[global_id] = F.x;
    force.fy[global_id] = F.y;
    force.fz[global_id] = F.z;

    // Second half-kick, completing the step.
    double half_dt_over_m = 0.5 * params.DT / mass;
    double3 velocity = make_double3(particle->vx[global_id] + half_dt_over_m * F.x,
                                    particle->vy[global_id] + half_dt_over_m * F.y,
                                    particle->vz[global_id] + half_dt_over_m * F.z);

    // Exact, unconditionally-stable damping applied once per full step, kept
    // out of the force so the Verlet dynamics stay conservative. FIRE does its
    // own (velocity-projecting) dissipation, so the two are mutually exclusive.
    if (!params.FIRE_ENABLED && params.DAMPING > 0.0) {
        velocity = vector_scale(velocity, exp(-params.DAMPING * params.DT));
    }

    // Check for speed of light and correct if necessary
    if (vector_norm(velocity) > 0.1 * LIGHT_SPEED) {
        printf("[WARNING] Particle %d exceeded speed of light at step %d!\n", global_id, step);
        velocity = vector_scale(velocity, 0.01 * LIGHT_SPEED / vector_norm(velocity));
    }

    if (isnan(position.x) || isnan(position.y) || isnan(position.z) ||
        isnan(velocity.x) || isnan(velocity.y) || isnan(velocity.z)) {
        printf("[ERROR] NaN detected for particle %d at step %d\n", global_id, step);
    }

    particle->vx[global_id] = velocity.x;
    particle->vy[global_id] = velocity.y;
    particle->vz[global_id] = velocity.z;

    if (metrics != nullptr) {
        atomicAdd(&metrics[0], velocity.x * F.x + velocity.y * F.y + velocity.z * F.z);
        atomicAdd(&metrics[1], velocity.x * velocity.x + velocity.y * velocity.y + velocity.z * velocity.z);
        double force2 = F.x * F.x + F.y * F.y + F.z * F.z;
        atomicAdd(&metrics[2], force2);
        atomicAdd(&metrics[3], sqrt(force2));
    }
}

// FIRE velocity mixing
__global__ void fire_update_velocity(Particle* particle, size_t num_particles, ForceField force,
                                     double alpha, double velocity_force_scale, bool reset) {
    int global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= num_particles) return;
    if (reset) {
        particle->vx[global_id] = 0.0;
        particle->vy[global_id] = 0.0;
        particle->vz[global_id] = 0.0;
        return;
    }
    const double keep = 1.0 - alpha;
    particle->vx[global_id] = keep * particle->vx[global_id] + alpha * velocity_force_scale * force.fx[global_id];
    particle->vy[global_id] = keep * particle->vy[global_id] + alpha * velocity_force_scale * force.fy[global_id];
    particle->vz[global_id] = keep * particle->vz[global_id] + alpha * velocity_force_scale * force.fz[global_id];
}


#endif // INTERACTION_CUH


