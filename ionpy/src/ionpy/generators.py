import numpy as np


class Generator:
    def __init__(self, num_particles: int, seed: int):
        self.num_particles = num_particles
        self.seed = seed

    def generate(self):
        raise NotImplementedError("This method should be implemented by subclasses.")


class RandomSphericalGenerator(Generator):
    def __init__(self, position_std, mass, charge, num_particles: int, seed: int):
        super().__init__(num_particles, seed)
        self.position_std = position_std
        self.mass = mass
        self.charge = charge

    def generate(self):
        rng = np.random.default_rng(self.seed)
        x = rng.normal(0.0, self.position_std, self.num_particles)
        y = rng.normal(0.0, self.position_std, self.num_particles)
        z = rng.normal(0.0, self.position_std, self.num_particles)
        vx = np.zeros(self.num_particles)
        vy = np.zeros(self.num_particles)
        vz = np.zeros(self.num_particles)
        q = np.full(self.num_particles, self.charge)
        m = np.full(self.num_particles, self.mass)
        return x, y, z, vx, vy, vz, q, m
