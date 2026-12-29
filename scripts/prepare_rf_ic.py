"""Convert a cooled pseudopotential crystal to an approximate RF initial state.

For the convention r'' + Omega**2/4 * (a - 2*q*cos(Omega*t))*r = F_C/m,
the leading micromotion is r = R * (1 - q/2*cos(Omega*t)). At t=0 the
micromotion velocity vanishes. This removes the leading startup excitation;
it is not an exact periodic many-ion solution and may still need RF cooling.

Use only on pseudopotential states, not on snapshots already containing RF
micromotion. PaulTrap's parameters must match those in interaction.cuh.
"""

import argparse
from pathlib import Path

from ionpy.container import Ions, PaulTrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Cooled pseudopotential HDF5 state")
    parser.add_argument("output", type=Path, help="New RF HDF5 state (must not exist)")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    ions = Ions(args.input)
    factors = 1.0 - PaulTrap().q / 2.0
    for coordinate, velocity, factor in zip(("x", "y", "z"), ("vx", "vy", "vz"), factors):
        setattr(ions, coordinate, getattr(ions, coordinate) * factor)
        setattr(ions, velocity, getattr(ions, velocity) * factor)

    ions.t = 0.0

    # Ions.save starts a new run with step=0 and global_time=0, matching cos=1.
    ions.save(str(args.output.resolve()))


if __name__ == "__main__":
    main()
