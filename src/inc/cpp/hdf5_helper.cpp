#include "hdf5_helper.h"
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <climits>

namespace {
bool particle_count(hid_t file, size_t &count) {
    hsize_t expected = 0;
    for (const char *name : {"x", "y", "z", "vx", "vy", "vz", "q", "m"}) {
        hid_t dataset = H5Dopen(file, name, H5P_DEFAULT);
        if (dataset < 0) return false;
        hid_t space = H5Dget_space(dataset);
        hsize_t length = 0;
        bool valid = space >= 0 && H5Sget_simple_extent_ndims(space) == 1 &&
                     H5Sget_simple_extent_dims(space, &length, nullptr) >= 0;
        if (space >= 0) H5Sclose(space);
        H5Dclose(dataset);
        if (!valid || length == 0 || length > INT_MAX || (expected && length != expected)) {
            std::cerr << "Error: Particle dataset " << name
                      << " must be a nonempty 1D array with the same length as all other particle arrays (at most INT_MAX).\n";
            return false;
        }
        expected = length;
    }
    // Older files store the count implicitly in their array dimensions.
    htri_t exists = H5Lexists(file, "num_particles", H5P_DEFAULT);
    if (exists < 0) return false;
    if (exists > 0) {
        hid_t dataset = H5Dopen(file, "num_particles", H5P_DEFAULT);
        if (dataset < 0) return false;
        hid_t space = H5Dget_space(dataset);
        unsigned long long stored = 0;
        bool valid = space >= 0 && H5Sget_simple_extent_npoints(space) == 1 &&
                     H5Dread(dataset, H5T_NATIVE_ULLONG, H5S_ALL, H5S_ALL, H5P_DEFAULT, &stored) >= 0;
        if (space >= 0) H5Sclose(space);
        H5Dclose(dataset);
        if (!valid || stored != expected) {
            std::cerr << "Error: num_particles does not match the particle array lengths.\n";
            return false;
        }
    }
    count = static_cast<size_t>(expected);
    return true;
}
}

bool load_particle_count(const std::string &filename, size_t &num_particles) {
    hid_t file = H5Fopen(filename.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file < 0) return false;
    bool success = particle_count(file, num_particles);
    H5Fclose(file);
    return success;
}

bool save_sim_state(const std::string &filename, const Particle &h_particle, int step, double global_time, size_t num_particles) {
    hid_t file_id, dataspace_id, dataset_id, dcpl_id;

    // Create a new file (overwrite if exists)
    file_id = H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (file_id < 0) {
        std::cerr << "Error: Could not create HDF5 file " << filename << std::endl;
        return false;
    }

    // Persist the count alongside the array dimensions.
    unsigned long long count = num_particles;
    dataspace_id = H5Screate(H5S_SCALAR);
    dataset_id = H5Dcreate(file_id, "num_particles", H5T_STD_U64LE, dataspace_id, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    bool count_saved = dataset_id >= 0 && H5Dwrite(dataset_id, H5T_NATIVE_ULLONG, H5S_ALL, H5S_ALL, H5P_DEFAULT, &count) >= 0;
    if (dataset_id >= 0) H5Dclose(dataset_id);
    H5Sclose(dataspace_id);
    if (!count_saved) { H5Fclose(file_id); return false; }

    // Write scalar 'step'
    hsize_t scalar_dim = 1;
    dataspace_id = H5Screate_simple(1, &scalar_dim, NULL);
    dataset_id = H5Dcreate(file_id, "step", H5T_NATIVE_INT, dataspace_id, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    H5Dwrite(dataset_id, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &step);
    H5Dclose(dataset_id);
    H5Sclose(dataspace_id);

    // Write scalar 'global_time'
    dataspace_id = H5Screate_simple(1, &scalar_dim, NULL);
    dataset_id = H5Dcreate(file_id, "global_time", H5T_NATIVE_DOUBLE, dataspace_id, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    H5Dwrite(dataset_id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, &global_time);
    H5Dclose(dataset_id);
    H5Sclose(dataspace_id);

    // Create dataspace for particle arrays (1D array)
    hsize_t dims[1] = { static_cast<hsize_t>(num_particles) };
    dataspace_id = H5Screate_simple(1, dims, NULL);

    // Create a dataset creation property list with chunked layout and deflate compression (level 6)
    dcpl_id = H5Pcreate(H5P_DATASET_CREATE);
    // Chunk size must not exceed the dataset's fixed dimension (num_particles),
    // otherwise H5Dcreate fails with "chunk size must be <= maximum dimension size".
    hsize_t chunk_dims[1] = { std::max<hsize_t>(1, std::min<hsize_t>(num_particles, 1024)) };
    H5Pset_chunk(dcpl_id, 1, chunk_dims);
    H5Pset_deflate(dcpl_id, 6);

    // Helper lambda to write a dataset for a given particle property
    auto write_dataset = [&](const char* name, double* data) {
        dataset_id = H5Dcreate(file_id, name, H5T_NATIVE_DOUBLE, dataspace_id, H5P_DEFAULT, dcpl_id, H5P_DEFAULT);
        if (dataset_id < 0) {
            std::cerr << "Error creating dataset " << name << std::endl;
        }
        H5Dwrite(dataset_id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, data);
        H5Dclose(dataset_id);
    };

    write_dataset("x", h_particle.x);
    write_dataset("y", h_particle.y);
    write_dataset("z", h_particle.z);
    write_dataset("vx", h_particle.vx);
    write_dataset("vy", h_particle.vy);
    write_dataset("vz", h_particle.vz);
    write_dataset("q", h_particle.q);
    write_dataset("m", h_particle.m);

    // Cleanup
    H5Pclose(dcpl_id);
    H5Sclose(dataspace_id);
    H5Fclose(file_id);

    std::cout << "Saved simulation state to " << filename << std::endl;
    return true;
}

bool load_sim_state(const std::string &filename, Particle &h_particle, int &step, double &global_time, size_t num_particles) {
    hid_t file = H5Fopen(filename.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file < 0) return false;
    size_t count = 0;
    if (!particle_count(file, count) || count != num_particles) {
        std::cerr << "Error: HDF5 particle count does not match allocated buffers.\n";
        H5Fclose(file);
        return false;
    }
    auto read = [&](const char *name, hid_t type, void *data, hssize_t expected) {
        hid_t dataset = H5Dopen(file, name, H5P_DEFAULT);
        if (dataset < 0) return false;
        hid_t space = H5Dget_space(dataset);
        bool success = space >= 0 && H5Sget_simple_extent_npoints(space) == expected &&
                       H5Dread(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data) >= 0;
        if (space >= 0) H5Sclose(space);
        H5Dclose(dataset);
        return success;
    };
    bool success = read("step", H5T_NATIVE_INT, &step, 1) &&
                   read("global_time", H5T_NATIVE_DOUBLE, &global_time, 1);
    const char *names[] = {"x", "y", "z", "vx", "vy", "vz", "q", "m"};
    double *arrays[] = {h_particle.x, h_particle.y, h_particle.z, h_particle.vx,
                        h_particle.vy, h_particle.vz, h_particle.q, h_particle.m};
    for (int i = 0; i < 8 && success; ++i) {
        success = read(names[i], H5T_NATIVE_DOUBLE, arrays[i], num_particles);
    }
    H5Fclose(file);
    if (success) std::cout << "Loaded simulation state from " << filename << std::endl;
    else std::cerr << "Error: Could not read simulation state from " << filename << std::endl;
    return success;
}
