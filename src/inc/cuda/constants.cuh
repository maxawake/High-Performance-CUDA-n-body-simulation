#ifndef CONSTANTS_CUH
#define CONSTANTS_CUH

#include <math.h>

#define SEED 1234

// **SDL constants**
const int LOGICAL_WIDTH = 800;  // Logical resolution width
const int LOGICAL_HEIGHT = 600; // Logical resolution height
const int WINDOW_WIDTH = 2*1600;  // Actual window width
const int WINDOW_HEIGHT = 2*1200; // Actual window height

// **Natural constants in SI Units**
const double EPS0 = 8.8541878128e-12; // F/m (permittivity of free space)
const double MU0 = 4.0 * M_PI * 1e-7; // H/m (permeability of free space)
const double KB = 1.380649e-23; // J/K (Boltzmann constant)
const double Q0 = 1.602176634e-19; // C (fundamental charge)
const double M0 = 1.66053906660e-27; // kg (atomic mass)
const double LIGHT_SPEED = 299792458.0; // m/s (speed of light in vacuum)
const double CHARGE_MASS_RATIO = Q0 / M0; // Charge to mass ratio
const double SMOOTHING = 1e-10;

// **CUDA constants**
const int BLOCK_DIM = 512; // Number of threads per block

#endif // CONSTANTS_CUH


