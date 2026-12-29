#ifndef TRAP_CUH
#define TRAP_CUH

#include <cuda_runtime.h>
#include <cmath>

// Physical trap inputs in SI units, shared by the RF and pseudopotential models.
struct TrapParameters {
    double f_RF;
    double VDC;
    double VRF;
    double rho;
    double d;
    double alpha;
    double kappa_x;
    double kappa_y;
    double kappa_z;
};

struct MathieuParameters {
    double3 a;
    double3 q;
};

// Match ionpy.PaulTrap.matthieu_parameters, using each particle's q/m.
__host__ __device__ inline MathieuParameters mathieu_parameters(
    const TrapParameters& trap, double omega_rf, double mass, double charge
) {
    const double charge_mass_omega2 = charge / (mass * omega_rf * omega_rf);
    const double az = 8.0 * trap.alpha * trap.VDC * charge_mass_omega2 / (trap.d * trap.d);
    const double radial_q = 2.0 * trap.VRF * charge_mass_omega2 / (trap.rho * trap.rho);
    return {
        make_double3(-0.5 * az, -0.5 * az, az),
        make_double3(trap.kappa_x * radial_q, -trap.kappa_y * radial_q,
                     2.0 * trap.kappa_z * trap.VRF * charge_mass_omega2 / (trap.d * trap.d))
    };
}

__host__ __device__ inline void paul_trap(
    const double3& point, double mass, double charge, double3& E_out,
    const TrapParameters& trap, double time, double rf_fractional_noise
) {
    const double omega_rf = 2.0 * M_PI * trap.f_RF;
    const MathieuParameters coefficients = mathieu_parameters(trap, omega_rf, mass, charge);
    const double rf_cos = (1.0 + rf_fractional_noise) * cos(omega_rf * time);
    const double scale = -mass * omega_rf * omega_rf / (4.0 * charge);

    E_out.x += scale * (coefficients.a.x - 2.0 * coefficients.q.x * rf_cos) * point.x;
    E_out.y += scale * (coefficients.a.y - 2.0 * coefficients.q.y * rf_cos) * point.y;
    E_out.z += scale * (coefficients.a.z - 2.0 * coefficients.q.z * rf_cos) * point.z;
}

__host__ __device__ inline void pseudo_harmonic(
    const double3& point, double mass, double charge, double3& E_out,
    const TrapParameters& trap
) {
    const double omega_rf = 2.0 * M_PI * trap.f_RF;
    const MathieuParameters coefficients = mathieu_parameters(trap, omega_rf, mass, charge);
    const double scale = -mass * omega_rf * omega_rf / (4.0 * charge);

    // omega_secular^2 = Omega_RF^2 / 4 * (a + q^2 / 2).
    E_out.x += scale * (coefficients.a.x + 0.5 * coefficients.q.x * coefficients.q.x) * point.x;
    E_out.y += scale * (coefficients.a.y + 0.5 * coefficients.q.y * coefficients.q.y) * point.y;
    E_out.z += scale * (coefficients.a.z + 0.5 * coefficients.q.z * coefficients.q.z) * point.z;
}

#endif // TRAP_CUH
