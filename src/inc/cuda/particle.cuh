#ifndef PARTICLE_CUH
#define PARTICLE_CUH

#include "errors.cuh"

struct Particle {
    double *x, *y, *z;
    double *vx, *vy, *vz;
    double *q, *m;
};

inline void cudaAllocateParticle(Particle* particle, int num_particles) {
    CUDA_CHECK(cudaMalloc(&particle->x, num_particles * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&particle->y, num_particles * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&particle->z, num_particles * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&particle->vx, num_particles * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&particle->vy, num_particles * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&particle->vz, num_particles * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&particle->q, num_particles * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&particle->m, num_particles * sizeof(double)));
}

inline void hostAllocateParticle(Particle* particle, int num_particles) {
    CUDA_CHECK(cudaMallocHost(&particle->x, num_particles * sizeof(double)));
    CUDA_CHECK(cudaMallocHost(&particle->y, num_particles * sizeof(double)));
    CUDA_CHECK(cudaMallocHost(&particle->z, num_particles * sizeof(double)));
    CUDA_CHECK(cudaMallocHost(&particle->vx, num_particles * sizeof(double)));
    CUDA_CHECK(cudaMallocHost(&particle->vy, num_particles * sizeof(double)));
    CUDA_CHECK(cudaMallocHost(&particle->vz, num_particles * sizeof(double)));
    CUDA_CHECK(cudaMallocHost(&particle->q, num_particles * sizeof(double)));
    CUDA_CHECK(cudaMallocHost(&particle->m, num_particles * sizeof(double)));
}

inline void hostFreeParticle(Particle* particle) {
    CUDA_CHECK(cudaFreeHost(particle->x));
    CUDA_CHECK(cudaFreeHost(particle->y));
    CUDA_CHECK(cudaFreeHost(particle->z));
    CUDA_CHECK(cudaFreeHost(particle->vx));
    CUDA_CHECK(cudaFreeHost(particle->vy));
    CUDA_CHECK(cudaFreeHost(particle->vz));
    CUDA_CHECK(cudaFreeHost(particle->q));
    CUDA_CHECK(cudaFreeHost(particle->m));
}

inline void cudaFreeParticle(Particle* particle) {
    CUDA_CHECK(cudaFree(particle->x));
    CUDA_CHECK(cudaFree(particle->y));
    CUDA_CHECK(cudaFree(particle->z));
    CUDA_CHECK(cudaFree(particle->vx));
    CUDA_CHECK(cudaFree(particle->vy));
    CUDA_CHECK(cudaFree(particle->vz));
    CUDA_CHECK(cudaFree(particle->q));
    CUDA_CHECK(cudaFree(particle->m));
}

inline void copyParticles(Particle* d_particle, Particle* h_particle, int num_particles) {
    CUDA_CHECK(cudaMemcpy(d_particle->x, h_particle->x, num_particles * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_particle->y, h_particle->y, num_particles * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_particle->z, h_particle->z, num_particles * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_particle->vx, h_particle->vx, num_particles * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_particle->vy, h_particle->vy, num_particles * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_particle->vz, h_particle->vz, num_particles * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_particle->q, h_particle->q, num_particles * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_particle->m, h_particle->m, num_particles * sizeof(double), cudaMemcpyHostToDevice));
}

inline void copyParticlesAsyncH2D(Particle* d_particle, Particle* h_particle, int num_particles, cudaStream_t stream, int offset) {
    CUDA_CHECK(cudaMemcpyAsync(d_particle->x, &h_particle->x[offset], num_particles * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_particle->y, &h_particle->y[offset], num_particles * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_particle->z, &h_particle->z[offset], num_particles * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_particle->vx,&h_particle->vx[offset], num_particles * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_particle->vy,&h_particle->vy[offset], num_particles * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_particle->vz,&h_particle->vz[offset], num_particles * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_particle->q, &h_particle->q[offset], num_particles * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_particle->m, &h_particle->m[offset], num_particles * sizeof(double), cudaMemcpyHostToDevice, stream));
}

inline void copyParticlesAsyncD2H(Particle* h_particle, Particle* d_particle, int num_particles, cudaStream_t stream, int offset) {
    CUDA_CHECK(cudaMemcpyAsync(&h_particle->x[offset], d_particle->x, num_particles * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&h_particle->y[offset], d_particle->y, num_particles * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&h_particle->z[offset], d_particle->z, num_particles * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&h_particle->vx[offset], d_particle->vx, num_particles * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&h_particle->vy[offset], d_particle->vy, num_particles * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&h_particle->vz[offset], d_particle->vz, num_particles * sizeof(double), cudaMemcpyDeviceToHost, stream));
}

// Persistent per-particle force F_i = q_i * E_i evaluated at the particles'
// *current* positions. Velocity Verlet writes it exactly once per step (at the
// end-of-step positions) and it is then reused twice without recomputation:
//   1. as the acceleration a_n for the next step's opening half-kick, and
//   2. as the force FIRE inspects (P = v.F, |F|^2, sum|F|).
// That is what keeps the O(N^2) force evaluation down to one per timestep.
// Arrays are indexed by global particle id, sized NUM_PARTICLES, allocated
// once and reused every step.
struct ForceField {
    double *fx, *fy, *fz;
};

inline void cudaAllocateForceField(ForceField* force, int num_particles) {
    CUDA_CHECK(cudaMalloc(&force->fx, num_particles * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&force->fy, num_particles * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&force->fz, num_particles * sizeof(double)));
}

inline void cudaFreeForceField(ForceField* force) {
    CUDA_CHECK(cudaFree(force->fx));
    CUDA_CHECK(cudaFree(force->fy));
    CUDA_CHECK(cudaFree(force->fz));
}

#endif // PARTICLE_CUH