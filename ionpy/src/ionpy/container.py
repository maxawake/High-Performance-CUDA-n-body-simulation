import os
from zipfile import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import yaml

from ionpy.physics.constants import ION_CHARGE, ION_MASS, e, k_B


class PaulTrap:
    def __init__(self, config):
        if config is None:
            raise ValueError("A configuration file must be provided.")
        with open(config, "r") as f:
            params = yaml.safe_load(f)

        self.f_RF = float(params["Trap"]["f_RF"])
        self.Omega_RF = 2 * np.pi * self.f_RF

        self.VDC = float(params["Trap"]["VDC"])
        self.VRF = float(params["Trap"]["VRF"])

        self.rho = float(params["Trap"]["rho"])
        self.d = float(params["Trap"]["d"])

        self.alpha = float(params["Trap"]["alpha"])
        self.kappa_x = float(params["Trap"]["kappa_x"])
        self.kappa_y = float(params["Trap"]["kappa_y"])
        self.kappa_z = float(params["Trap"]["kappa_z"])

        self.matthieu_parameters(self.VDC, self.VRF)
        # # # --- Parameters Laaibah ---
        # self.f_RF = 28e6
        # self.Omega_RF = 2 * np.pi * self.f_RF

        # self.ax = -9.080e-4
        # self.ay = -9.080e-4
        # self.az = 1.816e-3
        # self.qx = 1.282e-1
        # self.qy = -1.285e-1
        # self.qz = 2.593e-3

        # self.alpha = 0.207  # geometric factor for the trap
        # self.kappa_x = 0.972  # geometric factor for the i direction
        # self.kappa_y = 0.974  # geometric factor for the y direction
        # self.kappa_z = 0.104  # geometric factor for the z direction

        # self.rho = 0.5e-3  # characteristic distance in the radial direction
        # self.d = 1.15e-3  # characteristic distance in the axial direction

        # self.VDC = 79.6
        # self.VRF = 905.0

        # --- Parameters from the paper ---
        # self.f_RF = 24.4e6
        # self.Omega_RF = 2 * np.pi * self.f_RF

        # self.alpha = 0.18
        # self.kappa_x = 0.39
        # self.kappa_y = 0.39
        # self.kappa_z = 0.0

        # self.rho = 0.5e-3
        # self.d = 1.15e-3

        # self.VDC = 10.0
        # self.VRF = 1000.0

        # self.ax, self.ay, self.az, self.qx, self.qy, self.qz = self.paper_params_and_omegas(self.VDC, self.VRF)

    def matthieu_parameters(self, VDC, VRF):
        self.az = (8 * self.alpha * e * VDC) / (ION_MASS * self.d**2 * self.Omega_RF**2)
        self.ax = -self.az / 2
        self.ay = -self.az / 2

        self.qx = (2 * e * self.kappa_x * VRF) / (ION_MASS * self.rho**2 * self.Omega_RF**2)
        self.qy = -(2 * e * self.kappa_y * VRF) / (ION_MASS * self.rho**2 * self.Omega_RF**2)
        self.qz = (2 * e * self.kappa_z * VRF) / (ION_MASS * self.d**2 * self.Omega_RF**2)

        self.VDC = VDC
        self.VRF = VRF

        return self.ax, self.ay, self.az, self.qx, self.qy, self.qz

    @property
    def a(self):
        return np.array([self.ax, self.ay, self.az])

    @property
    def q(self):
        return np.array([self.qx, self.qy, self.qz])

    @property
    def secular_frequencies(self):
        omega_x = np.sqrt(self.ax + self.qx**2 / 2)
        omega_y = np.sqrt(self.ay + self.qy**2 / 2)
        omega_z = np.sqrt(self.az + self.qz**2 / 2)
        return np.array([0.5 * self.Omega_RF * omega_x, 0.5 * self.Omega_RF * omega_y, 0.5 * self.Omega_RF * omega_z])

    def pseudo_potential(self, point):
        beta_squared = self.a + 0.5 * self.q**2
        scale = -ION_MASS * self.Omega_RF**2 / (4.0 * ION_CHARGE)
        return scale * beta_squared * point

    def rf_potential(self, point, time):
        rf_cos = np.cos(self.Omega_RF * time)
        scale = -ION_MASS * self.Omega_RF**2 / (4.0 * ION_CHARGE)
        return scale * (self.a - 2.0 * self.q * rf_cos) * point

    def grad_rf_field_squared(self, positions):
        scale = ION_MASS * self.Omega_RF**2 / (2 * ION_CHARGE)
        return 2 * scale**2 * (self.q**2)[:, None] * positions

    def save(self, filename):
        import yaml

        with open(filename, "w") as file:
            yaml.dump(
                {
                    "Trap": {
                        "f_RF": float(self.f_RF),
                        "VDC": float(self.VDC),
                        "VRF": float(self.VRF),
                        "alpha": float(self.alpha),
                        "kappa_x": float(self.kappa_x),
                        "kappa_y": float(self.kappa_y),
                        "kappa_z": float(self.kappa_z),
                        "rho": float(self.rho),
                        "d": float(self.d),
                    }
                },
                file,
                default_flow_style=False,
            )
        print(f"Saved trap parameters to {filename}")

    def load(self, filename):
        import yaml

        with open(filename, "r") as f:
            data = yaml.safe_load(f)
            trap = data["Trap"]
            self.f_RF = trap["f_RF"]
            self.VDC = trap["VDC"]
            self.VRF = trap["VRF"]
            self.alpha = trap["alpha"]
            self.kappa_x = trap["kappa_x"]
            self.kappa_y = trap["kappa_y"]
            self.kappa_z = trap["kappa_z"]
            self.rho = trap["rho"]
            self.d = trap["d"]
            self.matthieu_parameters(self.VDC, self.VRF)
            self.Omega_RF = 2 * np.pi * self.f_RF
        print(f"Loaded trap parameters from {filename}")


class Ions:
    def __init__(self, filename=None):
        self.x = None
        self.y = None
        self.z = None
        self.vx = None
        self.vy = None
        self.vz = None
        self.q = None
        self.m = None
        self.t = None
        if filename is not None:
            self.load_snapshot(filename)

    def load_snapshot(self, filename):
        with h5py.File(filename, "r") as f:
            self.x = np.array(f["x"][:])
            self.y = np.array(f["y"][:])
            self.z = np.array(f["z"][:])
            self.vx = np.array(f["vx"][:])
            self.vy = np.array(f["vy"][:])
            self.vz = np.array(f["vz"][:])
            self.q = np.array(f["q"][:])
            self.m = np.array(f["m"][:])
            self.t = float(f["global_time"][:][0])
        return self

    def generate_particles(self, generator: callable):
        self.x, self.y, self.z, self.vx, self.vy, self.vz, self.q, self.m = generator.generate()
        self.t = 0.0

    def plot_positions(self, axis="x", ax=None):
        if ax is None:
            fig, ax = plt.subplots()
        if axis == "x":
            ax.scatter(self.y, self.z, s=1)
            ax.set_xlabel("Y Position [m]")
            ax.set_ylabel("Z Position [m]")
        elif axis == "y":
            ax.scatter(self.x, self.z, s=1)
            ax.set_xlabel("X Position [m]")
            ax.set_ylabel("Z Position [m]")
        elif axis == "z":
            ax.scatter(self.x, self.y, s=1)
            ax.set_xlabel("X Position [m]")
            ax.set_ylabel("Y Position [m]")
        ax.set_title("Particle Positions")
        ax.set_aspect("equal")
        plt.show()

    def plot_3d(self, size=2, *, values=None, show=True, value_name=None):
        """Plot ions with z horizontal.

        Numeric ``color`` values use Viridis and show a colorbar unless
        ``colorbar=False``. With no values, use ellipsoid-distance RGB colors.
        A fixed color string is also supported, without a colorbar.
        """
        import plotly.graph_objects as go
        from matplotlib.colors import hsv_to_rgb

        # Match the viewer's origin-centred, axis-aligned RMS ellipsoid.
        # Only colors use transformed coordinates; plot the actual positions.
        positions = self.positions
        axis_scale = np.maximum(np.sqrt(np.mean(positions**2, axis=1)), 1e-12) if self.n_particles else np.ones(3)
        radii = np.linalg.norm(positions / axis_scale[:, None], axis=0)
        max_radius = radii.max(initial=0.0)
        fraction = radii / max_radius if max_radius > 0.0 else np.zeros_like(radii)
        hsv = np.column_stack(
            ((2.0 / 3.0) * (1.0 - fraction), np.full_like(fraction, 0.85), np.full_like(fraction, 0.95))
        )
        rgb = (255.0 * hsv_to_rgb(hsv)).astype(np.uint8)
        colors = [f"rgb({r},{g},{b})" for r, g, b in rgb]

        fig = go.Figure(
            data=[
                go.Scatter3d(
                    x=self.x,
                    y=self.y,
                    z=self.z,
                    mode="markers",
                    marker=dict(
                        size=size,
                        color=values if values is not None else colors,
                        coloraxis="coloraxis" if values is not None and not isinstance(values, str) else None,
                        opacity=1.0,
                    ),
                )
            ]
        )
        fig.update_layout(
            scene=dict(
                aspectmode="data",
                xaxis_title="X Position [m]",
                yaxis_title="Y Position [m]",
                zaxis_title="Z Position [m]",
                # Looking from negative x with y up puts positive z to the right.
                camera=dict(eye=dict(x=-1.6, y=1.1, z=0), up=dict(x=0, y=1, z=0)),
            )
        )
        fig.update_layout(
            coloraxis=dict(
                colorscale="Viridis",
                showscale=values is not None and not isinstance(values, str),
                colorbar=dict(title=value_name),
            )
        )
        if show:
            fig.show()
        return fig

    @property
    def positions(self):
        return np.array([self.x, self.y, self.z])

    @property
    def velocities(self):
        return np.array([self.vx, self.vy, self.vz])

    @property
    def charges(self):
        return self.q

    @property
    def masses(self):
        return self.m

    @property
    def time(self):
        return self.t

    @property
    def kinetic_energy(self):
        return 0.5 * np.sum(self.m * (self.vx**2 + self.vy**2 + self.vz**2))

    @property
    def temperature(self):
        # Kinetic temperature equivalent; includes any coherent motion.
        return (2.0 / 3.0) * self.kinetic_energy / (self.n_particles * k_B)

    @property
    def n_particles(self):
        return len(self.x)

    def save(self, output_path) -> None:
        os.makedirs("/".join(output_path.split("/")[:-1]), exist_ok=True)
        chunk_size = min(self.n_particles, 1024)
        with h5py.File(output_path, "w") as f:
            f.create_dataset("num_particles", data=np.uint64(self.n_particles))
            f.create_dataset("step", data=np.array([0], dtype=np.int32))
            f.create_dataset("global_time", data=np.array([self.t], dtype=np.float64))
            for name, data in (
                ("x", self.x),
                ("y", self.y),
                ("z", self.z),
                ("vx", self.vx),
                ("vy", self.vy),
                ("vz", self.vz),
                ("q", self.q),
                ("m", self.m),
            ):
                f.create_dataset(
                    name,
                    data=data.astype(np.float64),
                    chunks=(chunk_size,),
                    compression="gzip",
                    compression_opts=6,
                )
        print(f"Saved particles to {output_path}")
