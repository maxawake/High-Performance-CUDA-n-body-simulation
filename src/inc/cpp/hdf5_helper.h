#ifndef HDF5_HELPER_H
#define HDF5_HELPER_H

#include <hdf5.h>
#include <string>
#include "../cuda/particle.cuh"

// Save the full particle state (position, velocity, charge, mass) plus the
// current step index and simulation time into a new, standalone HDF5 file.
bool save_sim_state(const std::string &filename, const Particle &h_particle, int step, double global_time, size_t num_particles);

// Validate particle array dimensions and read their count before allocation.
bool load_particle_count(const std::string &filename, size_t &num_particles);

// Load a simulation state (initial condition or checkpoint) previously
// written by save_sim_state, into buffers allocated for num_particles.
bool load_sim_state(const std::string &filename, Particle &h_particle, int &step, double &global_time, size_t num_particles);

#endif // HDF5_HELPER_H