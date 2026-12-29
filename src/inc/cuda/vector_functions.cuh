#ifndef DEVICE_FUNCTIONS_CUH
#define DEVICE_FUNCTIONS_CUH

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math.h>

__device__ double sech(double x) {
    return 1.0 / cosh(x);
}

__device__ double3 vector_add(const double3 &a, const double3 &b) {
    return make_double3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ double3 vector_subtract(const double3 &a, const double3 &b) {
    return make_double3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ double3 vector_scale(const double3 &v, double scale) {
    return make_double3(v.x * scale, v.y * scale, v.z * scale);
}

__device__ double vector_dot(const double3 &a, const double3 &b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ double vector_norm(const double3 &v) {
    return sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

__device__ double3 vector_cross(const double3 &a, const double3 &b) {
    return make_double3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}


#endif // DEVICE_FUNCTIONS_CUH
