from ionpy.container import Ions, PaulTrap
from ionpy.generators import RandomSphericalGenerator
from ionpy.physics.constants import e, u

BASE_PATH = "/home/max/Temp/ions"
NUM_PARTICLES = 100  # Example number of particles
SEED = 42  # Example seed
ION_MASS = 171.0 * u
ION_CHARGE = 1 * e
POSITION_STD = 1e-4

if __name__ == "__main__":
    ions = Ions()
    generator = RandomSphericalGenerator(
        position_std=POSITION_STD,
        mass=ION_MASS,
        charge=ION_CHARGE,
        num_particles=NUM_PARTICLES,
        seed=SEED,
    )
    ions.generate_particles(generator)
    ions.save(f"{BASE_PATH}/initial_conditions.h5")

    trap = PaulTrap("/home/max/Repos/nbody-simulation-cuda/config/traps/params_vera.yaml")  # Initialize the Paul trap
    trap.save(f"{BASE_PATH}/trap_parameters.h5")
