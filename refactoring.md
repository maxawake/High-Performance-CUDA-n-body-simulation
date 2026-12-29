I would turn your simulation into a **general-purpose, configurable CUDA N-body engine**, with independent modules for particle interactions, external potentials, integration algorithms and diagnostics.

Your existing implementation is already a good foundation for this. You have the GPU memory management, shared-memory tiling, HDF5 interface, YAML configuration and Python interface in place. I would preserve all of these.

My main design goal would be that **switching between physical systems requires editing a YAML file, while implementing new physics requires adding a small, isolated CUDA module.**

# 1. Overall architecture

I would separate the simulation into five independent components.

```mermaid
flowchart TD
    A[YAML Configuration] --> B[Simulation Manager]
    H[HDF5 Initial Conditions] --> B
    B --> C[Particle System]
    B --> D[Physics Model]
    B --> E[Integrator]
    B --> F[Diagnostics & Output]

    D --> G[Pair Interactions]
    D --> I[External Potentials]
    D --> J[Magnetic Fields]
    D --> K[Dissipative Forces]

    G --> G1[Coulomb]
    G --> G2[Gravity]
    G --> G3[Yukawa]
    G --> G4[Lennard-Jones]

    I --> I1[Paul Trap]
    I --> I2[Harmonic Trap]
    I --> I3[Optical Potential]
    I --> I4[Custom Potential]

    E --> E1[Velocity Verlet]
    E --> E2[Boris]
    E --> E3[Leapfrog]

    C --> L[CUDA Execution Engine]
    D --> L
    E --> L
    L --> F
```

The CUDA execution engine would handle parallelization, memory management, shared-memory tiling and kernel launches independently of the physical model.

# 2. Make forces the central abstraction

Currently, your simulation is fundamentally formulated around electric fields.

In [interaction.cuh](src/inc/cuda/interaction.cuh), you calculate the electric field and subsequently convert it into a force:

```cpp
double3 F = electric_force(E, charge);
```

This naturally ties the simulation to electromagnetism.

I would generalize the mathematical formulation to

\[
m_i\frac{d^2\mathbf r_i}{dt^2}
=
\underbrace{\sum_{j\ne i}\mathbf F_{ij}}_{\text{Pair interactions}}
+
\underbrace{\mathbf F_{\mathrm{ext}}}_{\text{External forces}}
+
\underbrace{\mathbf F_{\mathrm{vel}}}_{\text{Velocity-dependent forces}}
\]

Each physics module contributes to the total force or supplies the fields required by a specialized integrator.

This allows you to represent a large number of physical systems through the same architecture.

| Physics | Force | Complexity |
|---|---|---|
| Coulomb | \(k_e q_iq_j\mathbf r_{ij}/r_{ij}^3\) | \(O(N^2)\) |
| Gravity | \(-Gm_im_j\mathbf r_{ij}/r_{ij}^3\) | \(O(N^2)\) |
| Harmonic trap | \(-m_i\boldsymbol{\omega}^2\odot\mathbf r_i\) | \(O(N)\) |
| Electric field | \(q_i\mathbf E\) | \(O(N)\) |
| External magnetic field | \(q_i\mathbf v_i\times\mathbf B\) | \(O(N)\) |
| Linear damping | \(-m_i\gamma\mathbf v_i\) | \(O(N)\) |
| Arbitrary external potential | \(-\nabla U(\mathbf r_i,t)\) | \(O(N)\) for analytic potentials |

An important distinction is that ordinary velocity Verlet is suitable for position-dependent forces, while general velocity-dependent forces require additional treatment.

# 3. Proposed directory structure

I would reorganize your existing CUDA headers along these lines.

```text
src/
├── main.cu
│
├── core/
│   ├── particle.cuh
│   ├── particle_system.cuh
│   ├── simulation.cuh
│   ├── parameters.h
│   ├── constants.cuh
│   └── vector_math.cuh
│
├── physics/
│   ├── interactions/
│   │   ├── coulomb.cuh
│   │   ├── gravity.cuh
│   │   ├── yukawa.cuh
│   │   ├── lennard_jones.cuh
│   │   └── none.cuh
│   │
│   ├── potentials/
│   │   ├── harmonic.cuh
│   │   ├── paul_trap.cuh
│   │   ├── pseudopotential.cuh
│   │   ├── optical.cuh
│   │   └── tabulated.cuh
│   │
│   ├── fields/
│   │   ├── electric.cuh
│   │   └── magnetic.cuh
│   │
│   └── dissipation/
│       ├── damping.cuh
│       ├── laser_cooling.cuh
│       └── langevin.cuh
│
├── integrators/
│   ├── velocity_verlet.cuh
│   ├── leapfrog.cuh
│   └── boris.cuh
│
├── solvers/
│   └── fire.cuh
│
├── kernels/
│   ├── direct_sum.cuh
│   ├── reductions.cuh
│   └── initialization.cuh
│
├── diagnostics/
│   ├── energy.cuh
│   ├── temperature.cuh
│   ├── momentum.cuh
│   └── convergence.cuh
│
└── io/
    ├── hdf5_helper.cpp
    └── yaml_parser.cpp
```

I would keep FIRE separate from the physical time integrators because it is primarily an energy minimization algorithm.

This structure also makes it relatively straightforward to introduce alternative force computation algorithms later, such as a Barnes–Hut tree or fast multipole method.

# 4. Use C++ templates for the physics modules

This is probably the most important design decision for maintaining your CUDA performance.

I would use **compile-time polymorphism through C++ templates and lightweight function objects**, combined with runtime configuration on the CPU.

For example, a gravitational interaction could conceptually look like this:

```cpp
struct Gravity {
    double G;
    double softening_squared;

    __device__ __forceinline__
    double3 operator()(
        const double3& r,
        double mi,
        double mj
    ) const {
        double inv_r = rsqrt(
            dot(r, r) + softening_squared
        );

        double factor =
            -G * mi * mj * inv_r * inv_r * inv_r;

        return scale(r, factor);
    }
};
```

And a Coulomb interaction:

```cpp
struct Coulomb {
    double k;
    double softening_squared;

    __device__ __forceinline__
    double3 operator()(
        const double3& r,
        double qi,
        double qj
    ) const {
        double inv_r = rsqrt(
            dot(r, r) + softening_squared
        );

        double factor =
            k * qi * qj * inv_r * inv_r * inv_r;

        return scale(r, factor);
    }
};
```

The common CUDA kernel handles the shared-memory mechanism and particle iteration.

Conceptually:

```cpp
template<int BlockDim, typename Interaction>
__global__ void compute_pair_forces(
    ParticleSystem particles,
    ForceField forces,
    Interaction interaction
) {
    // Shared-memory tiling

    // Loop over particles

    // Evaluate interaction

    // Store accumulated force
}
```

The interaction module would specify which particle properties it requires. Coulomb loads charges, gravity loads masses, and more complicated interactions can request additional properties.

The compiler can inline the selected interaction directly into the kernel.

### Why I would choose this approach

| Approach | Flexibility | GPU performance | Complexity |
|---|---|---|---|
| Large collection of conditional statements | High | Variable | Low initially |
| Virtual C++ classes on GPU | High | Potential overhead | Medium |
| Device function pointers | High | Potential overhead | Medium |
| **Templates with CPU dispatch** | **High** | **Excellent potential** | **Medium** |
| Runtime CUDA compilation | Very high | Excellent potential | High |

You already use templates for your block-size configuration, so this would be a natural extension of your current implementation.

## Runtime selection

The CPU reads your YAML configuration once and selects an appropriate compiled kernel.

```cpp
switch (config.interaction) {

    case InteractionType::Coulomb:
        run_simulation<Coulomb>(config);
        break;

    case InteractionType::Gravity:
        run_simulation<Gravity>(config);
        break;
}
```

This avoids introducing a physics-selection branch inside every particle-particle interaction.

The user can change between supported physics models without recompiling.

# 5. Make external potentials additive

External potentials should be independently configurable and composable.

For example, you might want to simulate a Paul trap with gravitational sag, an additional optical potential and a stray electric field.

The total potential energy would be

\[
U_{\mathrm{ext}} =
U_{\mathrm{Paul}}
+
U_{\mathrm{optical}}
+
U_{\mathrm{gravity}}
+
U_{\mathrm{stray}}
\]

Each module would ideally provide two functions:

```cpp
double3 force(position, particle, time);

double potential_energy(position, particle, time);
```

A simple harmonic potential could look like:

```cpp
struct HarmonicPotential {

    double3 omega;
    double3 center;

    __device__
    double3 force(
        double3 position,
        double mass,
        double time
    ) const {
        double3 r = subtract(position, center);

        return make_double3(
            -mass * omega.x * omega.x * r.x,
            -mass * omega.y * omega.y * r.y,
            -mass * omega.z * omega.z * r.z
        );
    }
};
```

The potential energy function would primarily be used for diagnostics, so it would only need to be evaluated when requested.

### Avoid excessive template combinations

I would use a hybrid approach here.

- **Pair interactions:** compile-time specialization because they run \(O(N^2)\) times.
- **External potentials:** runtime-configurable lists because they run \(O(N)\) times.
- **Integrators:** runtime selection of compiled implementations.

Otherwise, compiling every possible combination of interactions, potentials, integrators and block dimensions would eventually produce enormous compilation times and binaries.

# 6. A convenient YAML configuration

This is where I think the biggest usability improvement would come from.

I would retain your existing YAML approach and introduce a dedicated physics section.

## Example A — Your current ion crystal

```yaml
Simulation:
  integrator: velocity_verlet
  dt: 2.0e-9
  total_time: 1.0e-3

Physics:
  interactions:
    - type: coulomb
      softening: 1.0e-10

  potentials:
    - type: paul_pseudopotential
      config: traps/params_vera.yaml

  dissipation:
    - type: linear_damping
      gamma: 10000.0

Solver:
  type: fire
  force_tolerance: 1.0e-23

CUDA:
  block_dim: auto
  precision: double

Output:
  interval: 1.0e-6
  diagnostics:
    - temperature
    - kinetic_energy
    - potential_energy
```

## Example B — Gravitational N-body simulation

```yaml
Simulation:
  integrator: velocity_verlet
  dt: 100.0
  total_time: 3.15576e7

Physics:
  interactions:
    - type: gravity
      softening: 1.0e3

  potentials: []

CUDA:
  block_dim: auto
  precision: double

Output:
  interval: 86400.0
  diagnostics:
    - total_energy
    - angular_momentum
    - linear_momentum
    - center_of_mass
```

No trap configuration would be required.

## Example C — Penning trap

```yaml
Simulation:
  integrator: boris
  dt: 1.0e-10
  total_time: 1.0e-4

Physics:
  interactions:
    - type: coulomb
      softening: 1.0e-10

  potentials:
    - type: quadrupole
      voltage: 10.0
      characteristic_length: 0.005

  fields:
    - type: uniform_magnetic
      B: [0.0, 0.0, 2.0]

Output:
  diagnostics:
    - temperature
    - kinetic_energy
    - potential_energy
```

## Example D — Mixed particle interactions

```yaml
Physics:
  interactions:
    - type: coulomb
      softening: 1.0e-10

    - type: gravity
      softening: 1.0e-10

  potentials:
    - type: harmonic
      frequencies_hz: [1.0e5, 1.0e5, 2.0e4]
      center: [0.0, 0.0, 0.0]

  fields:
    - type: uniform_electric
      E: [0.0, 0.0, 100.0]

    - type: uniform_magnetic
      B: [0.0, 0.0, 0.5]
```

These are illustrative configurations. Physical parameters and time steps would need to be selected appropriately for each system.

# 7. Magnetic fields require a different integrator

This is one area where I would be particularly careful with the architecture.

Your existing velocity Verlet algorithm works very well for position-dependent forces. However, the Lorentz force is velocity-dependent:

\[
\mathbf F =
q(\mathbf E+\mathbf v\times\mathbf B)
\]

Simply adding the magnetic contribution to your existing force kernel would generally compromise the integration scheme.

I would implement a **Boris integrator** alongside velocity Verlet.

The Boris algorithm splits the velocity update into:

1. Half acceleration due to electric and other nonmagnetic forces.
2. Rotation due to the magnetic field.
3. Second half acceleration.
4. Position advancement, with the appropriate staggering of positions and velocities.

The magnetic rotation preserves the velocity magnitude in a purely magnetic field, up to numerical rounding.

| Integrator | Application |
|---|---|
| Velocity Verlet | Coulomb crystals, gravity, harmonic potentials |
| Leapfrog | Gravitational dynamics, plasma simulations |
| Boris | Charged particles in electromagnetic fields |
| Langevin splitting | Stochastic dynamics and thermal baths |
| FIRE | Equilibrium structure minimization |

I would initially support externally prescribed magnetic fields. Self-consistent magnetic fields generated by moving particles introduce additional physical and numerical considerations and deserve their own implementation.

The configuration parser should also detect incompatible combinations before launching a simulation.

For example:

```text
Configuration error:
A magnetic field is enabled with velocity_verlet.
Select the boris integrator.
```

# 8. Generalize the particle system

Interestingly, your existing particle structure is already quite general.

You store individual particle properties:

```cpp
struct Particle {
    double *x, *y, *z;
    double *vx, *vy, *vz;
    double *q, *m;
};
```

Your main Coulomb implementation consequently already supports different charge magnitudes and signs in principle.

Your trap implementation also calculates the Mathieu parameters using each particle's individual charge-to-mass ratio.

The main limitations are the surrounding initialization and physics assumptions. For example, your current trap functions divide by the particle charge, which would need to be addressed for neutral particles.

I would preserve the structure-of-arrays layout and optionally add a species identifier.

```cpp
struct ParticleSystem {
    double *x, *y, *z;
    double *vx, *vy, *vz;

    double *mass;
    double *charge;

    uint32_t *species;

    size_t count;
};
```

This enables:

- Multiply charged ions.
- Mixed-species Coulomb crystals.
- Electrons and ions.
- Neutral atoms.
- Gravitational particles.
- Species-dependent cooling and trapping forces.

## Species definitions

You could additionally introduce a species database in YAML.

```yaml
Species:
  Ca40:
    mass_amu: 39.96259
    charge_e: 1

  Yb174:
    mass_amu: 173.93887
    charge_e: 1

  Be9:
    mass_amu: 9.01218
    charge_e: 2

  Electron:
    mass_kg: 9.1093837e-31
    charge_e: -1
```

Your Python package could use these definitions when generating initial conditions, with the simulation continuing to read physical masses and charges directly from HDF5.

I would retain SI units internally and perform any unit conversion during configuration loading.

# 9. Support arbitrary external potentials through Python

Given that you already have `ionpy`, I think this would be particularly useful for your research.

I would support three different ways of defining external potentials.

| Method | Use case |
|---|---|
| Analytic CUDA implementation | Frequently used potentials requiring maximum performance |
| Polynomial expansion | Multipole fields, trap imperfections, anharmonic corrections |
| Tabulated HDF5 fields | Arbitrary electrode geometries, FEM simulations, experimentally reconstructed fields |

For instance, you could calculate an electrostatic potential using Python, COMSOL or another finite element solver, and export it as an HDF5 file.

```text
electric_field.h5
├── grid/
│   ├── x
│   ├── y
│   └── z
├── potential
└── field/
    ├── Ex
    ├── Ey
    └── Ez
```

Then activate it through:

```yaml
Physics:
  fields:
    - type: tabulated_electric
      file: fields/electrode_1.h5
      interpolation: trilinear
      amplitude: 100.0

    - type: tabulated_electric
      file: fields/rf_electrode.h5
      interpolation: trilinear
      amplitude: 900.0

      modulation:
        type: sinusoidal
        frequency: 28.0e6
        phase: 0.0
```

This would allow you to simulate realistic electrode geometries without writing additional CUDA code for every trap.

For conservative dynamics, I would also support computing the electric field as the gradient of an interpolated scalar potential to maintain consistency between forces and potential energy.

# 10. Separate the physics from the computational algorithm

Another architectural decision I would make early is to separate **what interaction is being calculated** from **how it is being calculated**.

For example:

```yaml
Physics:
  interactions:
    - type: gravity
      softening: 1.0e3

Computation:
  algorithm: direct_sum
```

In the future, this could become:

```yaml
Computation:
  algorithm: barnes_hut
  opening_angle: 0.5
```

Or:

```yaml
Computation:
  algorithm: fast_multipole
  expansion_order: 8
```

| Algorithm | Typical complexity |
|---|---|
| Direct summation | \(O(N^2)\) |
| Barnes–Hut | \(O(N\log N)\) |
| Fast multipole method | \(O(N)\) under suitable assumptions |
| Particle mesh | \(O(N+M\log M)\) for \(M\) grid points |
| Neighbor lists | Approximately \(O(N)\) for short-range interactions at fixed density |

These algorithms have different accuracy characteristics and compatibility requirements. Your existing direct summation kernel should remain the reference implementation.

# 11. What your main program could look like

Ideally, your `main.cu` would eventually become very simple.

```cpp
int main(int argc, char** argv) {

    auto config = load_configuration(argc, argv);

    config.validate();

    auto particles = load_particles(config.input);

    auto physics = create_physics(config);

    auto integrator = create_integrator(config);

    auto diagnostics = create_diagnostics(config);

    Simulation simulation(
        particles,
        physics,
        integrator,
        diagnostics
    );

    simulation.initialize();

    simulation.run();

    simulation.save();
}
```

All decisions about the specific physical system would be encapsulated in the corresponding modules.

The main simulation loop should have no knowledge of Coulomb interactions, gravitational constants, trap geometries or magnetic fields.

# 12. How I would implement this incrementally

I would avoid a complete rewrite. Your existing simulation is already working and now has useful performance benchmarks that can serve as regression tests.

| Phase | Changes | Difficulty |
|---|---|---|
| 1 | Extract Coulomb interaction into a templated module | Low |
| 2 | Generalize force accumulation and add gravity | Low |
| 3 | Separate external potentials from pair interactions | Low–medium |
| 4 | Introduce modular YAML configuration | Medium |
| 5 | Separate velocity Verlet and FIRE | Medium |
| 6 | Add magnetic fields and Boris integration | Medium |
| 7 | Add species-dependent physics | Medium |
| 8 | Add tabulated external fields | Medium–high |
| 9 | Introduce alternative N-body algorithms | High |

Throughout this process, I would preserve backward compatibility with your existing YAML and HDF5 files.

I would also introduce small physics regression tests for each module:

- Two-body gravitational orbit.
- Coulomb repulsion of two charged particles.
- Harmonic oscillator.
- Cyclotron motion in a uniform magnetic field.
- Energy and momentum conservation for appropriate closed systems.
- Equilibrium positions of your existing Coulomb crystals.

---

## My overall recommendation

For your particular project, I would choose the following architecture:

| Component | Implementation |
|---|---|
| Programming language | C++17/20 and CUDA |
| Configuration | YAML |
| Particle storage | Existing structure of arrays |
| Particle interactions | Templated CUDA function objects |
| External potentials | Composable, runtime-configurable modules |
| Integration | Independently selectable integrators |
| Initial conditions | Python / `ionpy` |
| Data storage | HDF5 |
| Arbitrary external fields | Interpolated HDF5 grids |
| GPU optimization | Precompiled kernel specializations |
| Validation | Analytical physics regression tests |

**The biggest architectural improvement would be extracting the physics from your shared-memory CUDA kernel.** Once you have done that, your optimized N-body implementation becomes reusable across a wide range of physical systems, while maintaining the performance characteristics you have worked to achieve.

I would keep the framework relatively lightweight and avoid a complicated plugin or inheritance system. A handful of well-defined interfaces, CUDA templates and YAML configuration should be sufficient for most of the physics you are likely to encounter in your research.