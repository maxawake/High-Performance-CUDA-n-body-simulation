#include "constants.cuh"
#include "particle.cuh"
#include "vector_functions.cuh"

// Computes the total kinetic energy across all particles
__global__ void computeTemperature(Particle* particle, int num_particles, double* kinetic_energy_out) {
    int global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= num_particles) return;

    double3 velocity = make_double3(particle->vx[global_id], particle->vy[global_id], particle->vz[global_id]);
    double kinetic_energy = 0.5 * particle->m[global_id] * vector_dot(velocity, velocity);

    atomicAdd(kinetic_energy_out, kinetic_energy);
}