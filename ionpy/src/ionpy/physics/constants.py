import numpy as np

e = 1.60217663e-19  # C
u = 1.66053906892e-27  # kg
c = 299792458.0  # m/s
a0 = 5.29177210903e-11  # m, Bohr radius
k_B = 1.380649e-23  # Boltzmann constant in J/K
eps0 = 8.854187817e-12  # F/m, vacuum permittivity
h = 6.62607015e-34  # J·s, Planck constant
hbar = h / (2 * np.pi)
smoothing = 1e-10

ION_CHARGE = 1 * e  # single ion charge
ION_MASS = 171 * u  # Ytterbium
