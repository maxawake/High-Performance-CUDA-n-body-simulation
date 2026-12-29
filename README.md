# SLICC - Superradiant Lasing with Ion Coulomb Crystal

## Description

This repository contains a high performance n-body simulation written in C++/CUDA that effciently computes the full partilce-particle interactions of the Newtonian dynamics for charged particles using the symplectic Verlet algorithm. It was initially developed as part of a research project in computational plasma physics but is now further developed to study trapped ions in RF Paul traps as part of my PhD. 

The heart of the CUDA implementation is `compute_forces` in `src/inc/cuda/interaction.cuh`, which uses shared memory and tiling to achieve maximum throughput by utilizing parallel fetch of Struct of Array (SoA) particle objects. There is probably room for further optimization (e.g. CUDA streaming), but for my purpose its already enough. The kernel `particle_interaction` currently only considers electro-static forces since at our temperatures we are well in the non-relativistic regime. This can be adapted according to the users needs (e.g. include magnetic fields or gravity).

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

### Block size sweep

Run `python3 scripts/benchmark.py --blocks` to compare 18 compile-time tile
widths from 32 to 1,024 threads on the full GPU. Each launch uses the same
thread count as its force tile width. Use `--particles` for your typical
workload and `--steps` for the number of steps per timed batch.
The default timeout for this mode is 45 seconds. Override with `--timeout`.

The sweep runs in ascending and descending order. Each bar shows the mean
of the two pass medians, converted to throughput for the second plot.
Whiskers span the two passes. The script prints the fastest tested size
and saves `blocks.csv` and `blocks.png` alongside the scaling results.
It leaves the simulation default unchanged. To use a measured size, set
`BLOCK_DIM` in `src/inc/cuda/constants.cuh` and rebuild with `make`.

### Block size versus particle count

Run `python3 scripts/benchmark.py --block-range` for 22 particle counts from
100 through 100,000 and 18 block sizes per count. The default timeout for
this sweep is 360 seconds. Use `--particles 10000` to stop at 10,000 for
a shorter run. The upper limit selects a subset of the fixed sample counts.

Each block size gets a 1,024-particle warm-up. To avoid a second all-pairs
evaluation during setup, each timed case starts from rest with zero stored
force. Both Verlet kernels run and the new force uses all particle pairs.
These are performance tests only. The reported step time is the median of
three batches through 10,000 particles and one batch above that size.
Each batch takes one step unless overridden with `--steps`.

In `output/benchmark/block_range.png`, each row shows throughput relative
to the fastest tested block size for that particle count. Close results can
swap order between runs. See `block_range.csv` for absolute step times,
updates per second and speedup relative to 512 threads.

The sweep includes 32 through 256 in increments of 32, then 384, 512
and 576 through 1,024 in increments of 64. The GPU and compiled kernels
must support 1,024 threads per block. The white divider in the heatmap
separates the two groups. In `large_blocks.png`, values above 100% mean
the fastest size above 512 beat the fastest size at or below 512.
The two block sizes are listed in that order from smaller to larger
next to each particle count.

### Compare scaling across block sizes

Run `python3 scripts/benchmark.py --compare-scaling` to compare 32, 64, 96,
160 and 512 threads on the same GPU partitions. The default sweep timeout
is 60 seconds. Results go to `output/benchmark/scaling_comparison.csv`
and `output/benchmark/scaling_comparison.png`.

Each curve holds block size constant and uses its smallest SM partition as
the baseline. Strong scaling fixes N at `--particles` (default 8,192).
Weak scaling grows N with the square root of the SM count, ending at the
same full-GPU measurement. The CSV also records the fastest tested block
size per partition and workload. CUDA events time both Verlet kernels after
two warm-up steps. Each result is the median of three timed batches.
