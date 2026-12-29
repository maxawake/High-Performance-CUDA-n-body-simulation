# SLICC - Superradiant Lasing with Ion Coulomb Crystal

## Requirements

- CUDA 12
- SDL3
- HDF5
- ImGUI

## Build

First compile with

```bash
make clean && make -j8
```

Generate an initial-condition HDF5 file for an example (e.g. "uniform"):

```bash
python3 examples/uniform/init.py /path/to/output/uniform/state_00000.h5
```

Then run the program, passing `-c` for the simulation parameter YAML, `-t` for the trap YAML,
and `-i` for a sim-state HDF5 file (the
generated initial condition, or a previously saved `state_NNNNN.h5` to resume)

```bash
./bin/nbody -c config/parameters.yaml -t config/traps/params_vera.yaml -i /path/to/output/uniform/state_00000.h5 -o /path/to/output
```

Or for real-time rendering using SDL

```bash
./bin/sdl -c config/parameters.yaml -t config/traps/params_vera.yaml -i /path/to/output/uniform/state_00000.h5 -o /path/to/output
```

Pass `-g` to run headless, without creating a window or any visualization

```bash
./bin/nbody -c config/parameters.yaml -t config/traps/params_vera.yaml -i /path/to/output/uniform/state_00000.h5 -o /path/to/output -g
```

The equivalent long options are `--config`, `--trap`, `--input`, and `--output`.
Both config and input are required. Relative paths resolve from the working
directory. Output defaults to `./output`; files are written directly into that
directory, without appending an example name. The effective parameters are saved
as `parameters.yaml` in the output directory. Use `--help` for all options.

The trap YAML's `Trap` section requires `f_RF` (Hz), `VDC` and `VRF` (V), `rho` and `d`
(m), and the dimensionless geometry factors `alpha`, `kappa_x`, `kappa_y`, and `kappa_z`.
Both trap models derive Mathieu coefficients from these inputs and each particle's mass
and charge, matching `ionpy.PaulTrap` for the same ion species. Legacy `ax`, `ay`, `az`,
`qx`, `qy`, and `qz` entries are ignored. RF amplitude noise still applies only to the
time-dependent Paul trap.

The effective output YAML includes the complete `Trap` section, so resuming with that
file does not require `--trap`. You can also embed `Trap` in a simulation configuration;
an explicit `--trap` file overrides it. Configurations without an embedded `Trap` section
require `--trap`.

Older commands must be updated: `-c` now selects the YAML configuration, and
`-i` now selects the HDF5 input rather than an example name.

Particle count is derived from the input HDF5 particle arrays, before allocation.
`Simulation.NUM_PARTICLES` in YAML is no longer used or saved. New initial
conditions and snapshots also store a scalar `num_particles` dataset; older
files without it remain supported. All eight particle arrays must have the same
nonzero length.
