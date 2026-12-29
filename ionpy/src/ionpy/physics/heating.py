import numpy as np

from ionpy.physics.constants import ION_CHARGE, ION_MASS, h


def voltage_noise_psd(f_alpha, Omega_RF, Q_res, L, S_P):
    omega_alpha = 2 * np.pi * f_alpha
    return Q_res * L * Omega_RF * S_P / (1 + 4 * Q_res**2 * (omega_alpha / Omega_RF) ** 2)


def rf_heating_rate(trap, r_0, beta_alpha, f_alpha, V0, Q_res=542, L=2.5e-6, S_P=1.5e-14):
    hbar = h / (2 * np.pi)
    omega_alpha = 2 * np.pi * f_alpha
    S_V = voltage_noise_psd(f_alpha, trap.Omega_RF, Q_res=Q_res, L=L, S_P=S_P)

    gradient = trap.grad_rf_field_squared(r_0)
    coupling = np.sum(gradient.T * beta_alpha)

    prefactor = ION_CHARGE**4 / (16 * ION_MASS**3 * trap.Omega_RF**4 * hbar * omega_alpha)
    return prefactor * np.abs(coupling) ** 2 * S_V / V0**2
