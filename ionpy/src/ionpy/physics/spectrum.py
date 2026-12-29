from time import perf_counter

import numpy as np

from ionpy.container import Ions, PaulTrap
from ionpy.physics.constants import ION_MASS, e, eps0, h, smoothing


def snapshot_energies(
    ions: Ions,
    trap: PaulTrap,
    *,
    pseudo_potential=False,
    rf_fractional_noise=None,
    softening=smoothing,
    permittivity=8.8541878128e-12,
):
    """Return kinetic, Coulomb, trap and total energies in joules.

    Use raw snapshot positions/velocities and the saved absolute time (seconds).
    The trap energy matches interaction.cuh, which uses each ion's own mass
    in the Mathieu force. ``trap`` and ``softening`` must match the run.
    ``permittivity`` defaults to CUDA's EPS0.

    For an RF run, explicitly supply the instantaneous fractional amplitude
    noise, or 0.0 for a noise-free run. RMS noise is NOT this instantaneous
    value. No noise realization is inferred from the snapshot.
    """
    r = np.asarray(ions.positions, dtype=float)
    v = np.asarray(ions.velocities, dtype=float)
    masses = np.asarray(ions.masses, dtype=float)
    charges = np.asarray(ions.charges, dtype=float)
    if (
        r.ndim != 2
        or r.shape[0] != 3
        or v.shape != r.shape
        or masses.shape != (r.shape[1],)
        or charges.shape != masses.shape
    ):
        raise ValueError("Expected positions/velocities (3, N) and masses/charges (N,)")
    if softening < 0 or permittivity <= 0:
        raise ValueError("Softening must be nonnegative and permittivity positive")

    kinetic = 0.5 * np.sum(masses * np.sum(v**2, axis=0))

    # Count each pair once, without self-interaction or an N x N allocation.
    coulomb = 0.0
    for i in range(r.shape[1] - 1):
        displacement = r[:, i, None] - r[:, i + 1 :]
        distance = np.sqrt(np.sum(displacement**2, axis=0) + softening**2)
        if np.any(distance == 0):
            raise ValueError("Coincident ions with zero softening have singular energy")
        coulomb += charges[i] * np.sum(charges[i + 1 :] / distance)
    coulomb /= 4.0 * np.pi * permittivity

    if pseudo_potential:
        stiffness_per_mass = trap.secular_frequencies**2
    else:
        if rf_fractional_noise is None:
            raise ValueError("Supply instantaneous rf_fractional_noise; use 0.0 for no noise")
        if ions.time is None:
            raise ValueError("RF energy requires the snapshot's absolute time")
        rf_cos = (1.0 + float(rf_fractional_noise)) * np.cos(trap.Omega_RF * ions.time)
        stiffness_per_mass = trap.Omega_RF**2 / 4.0 * (trap.a - 2.0 * trap.q * rf_cos)
    trap_energy = 0.5 * np.sum(masses * np.sum(stiffness_per_mass[:, None] * r**2, axis=0))
    return dict(
        kinetic=float(kinetic),
        coulomb=float(coulomb),
        trap=float(trap_energy),
        total=float(kinetic + coulomb + trap_energy),
    )


def hessian_matrix(
    positions: np.ndarray,
    charges: np.ndarray,
    masses: np.ndarray,
    omega: np.ndarray,
    smoothing: float,
) -> np.ndarray:
    k_e = 1.0 / (4.0 * np.pi * eps0)

    n = positions.shape[1]
    x = positions.T
    displacement = x[:, None, :] - x[None, :, :]
    r2 = np.einsum("ijk,ijk->ij", displacement, displacement)

    off_diagonal = ~np.eye(n, dtype=bool)
    if np.any((r2 == 0.0) & off_diagonal):
        raise ValueError("Two distinct particles occupy the same position")

    inv_r = 1.0 / np.sqrt(r2 + smoothing**2)
    inv_r3 = inv_r**3
    inv_r5 = inv_r**5

    identity = np.eye(3)
    outer = displacement[..., :, None] * displacement[..., None, :]
    prefactor = k_e * charges[:, None] * charges[None, :]

    pair_blocks = prefactor[..., None, None] * (
        3.0 * outer * inv_r5[..., None, None] - identity * inv_r3[..., None, None]
    )
    pair_blocks[np.arange(n), np.arange(n)] = 0.0

    h_blocks = -pair_blocks
    trap_blocks = masses[:, None, None] * np.diag(omega**2)
    h_blocks[np.arange(n), np.arange(n)] = pair_blocks.sum(axis=1) + trap_blocks

    return h_blocks.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)


def hessian_matrix_chunked(
    positions: np.ndarray,
    charges: np.ndarray,
    masses: np.ndarray,
    omega: np.ndarray,
    smoothing: float,
    *,
    block_size: int = 128,
) -> np.ndarray:
    """Build the dense Hessian in ion-major order using bounded row chunks.

    The result still needs ``8 * (3 * N)**2`` bytes, but pairwise temporary
    arrays hold at most ``block_size * N`` pairs instead of ``N * N``.
    """
    if not isinstance(block_size, (int, np.integer)) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    k_e = 1.0 / (4.0 * np.pi * eps0)

    n = positions.shape[1]
    x = positions.T
    hessian = np.empty((3 * n, 3 * n), dtype=float)
    # Write directly in the returned layout: a final transpose/reshape would
    # otherwise allocate another complete Hessian.
    h_blocks = hessian.reshape(n, 3, n, 3)
    axes = np.arange(3)
    trap_stiffness = np.diag(omega**2)

    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        rows = np.arange(start, stop)
        local_rows = np.arange(stop - start)
        displacement = x[start:stop, None, :] - x[None, :, :]
        r2 = np.einsum("ijk,ijk->ij", displacement, displacement)
        # Ignore self-interaction before taking inverse powers, including
        # when smoothing is zero.
        r2[local_rows, rows] = np.inf
        if np.any(r2 == 0.0):
            raise ValueError("Two distinct particles occupy the same position")

        inv_r = 1.0 / np.sqrt(r2 + smoothing**2)
        pair_blocks = displacement[..., :, None] * displacement[..., None, :]
        pair_blocks *= (3.0 * inv_r**5)[..., None, None]
        pair_blocks[..., axes, axes] -= (inv_r**3)[..., None]
        pair_blocks *= (k_e * charges[start:stop, None] * charges[None, :])[..., None, None]

        np.negative(pair_blocks.transpose(0, 2, 1, 3), out=h_blocks[start:stop])
        h_blocks[rows, :, rows, :] = pair_blocks.sum(axis=1) + masses[start:stop, None, None] * trap_stiffness

    return hessian


def get_mode_spectrum(ions: Ions, trap: PaulTrap):
    positions = ions.positions
    charges = ions.charges
    masses = ions.masses

    H = hessian_matrix(positions, charges, masses, trap.secular_frequencies, smoothing=smoothing)

    D = H / ION_MASS

    eigvals, eigvecs = np.linalg.eigh(D)
    frequencies_hz = np.sign(eigvals) * np.sqrt(np.abs(eigvals)) / (2.0 * np.pi)
    return frequencies_hz, eigvecs


def get_mode_extremes(
    ions: Ions,
    trap: PaulTrap,
    *,
    k=10,
    backend="scipy",
    ncv=100,
    tol=1e-6,
    maxiter=None,
    block_size=128,
    verbose=False,
):
    """Return the k lowest and k highest mode frequencies (Hz) and vectors.

    Returns ``freqs_low, modes_low, freqs_high, modes_high`` as NumPy arrays,
    sorted by signed frequency within each end. Vectors use ion-major order.
    Like ``get_mode_spectrum``, this uses the reference ``ION_MASS``.

    ``backend='cupy'`` requires CuPy and a CUDA device. The chunked CPU
    Hessian is scaled in place, uploaded once in row chunks, then released
    from host RAM. Both GPU solves reuse the same float64 device matrix.
    CuPy may keep freed allocations in its memory pool for reuse.

    ``maxiter`` is backend-specific: SciPy counts ARPACK update iterations,
    CuPy counts Lanczos steps. None uses each library's default. Returned
    eigenpairs must have scaled residuals below max(10 * tol, 1e-12).
    """
    dimension = 3 * ions.positions.shape[1]
    if backend not in ("scipy", "cupy"):
        raise ValueError("backend must be 'scipy' or 'cupy'")
    if not isinstance(k, (int, np.integer)) or k < 1 or 2 * k + 1 >= dimension:
        raise ValueError("k must be positive and 3 * N must be at least 2 * k + 2")
    if not isinstance(ncv, (int, np.integer)) or ncv < 2 * k + 2:
        raise ValueError("ncv must be an integer at least 2 * k + 2")
    ncv = min(ncv, dimension - 1)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    if maxiter is not None and (not isinstance(maxiter, (int, np.integer)) or maxiter < 1):
        raise ValueError("maxiter must be a positive integer or None")
    scale = float(np.max(trap.secular_frequencies**2))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Trap frequency scale must be finite and positive")

    def report(message):
        if verbose:
            print(message, flush=True)

    if backend == "cupy":
        # Fail before allocating a multi-GB CPU Hessian if CUDA is unavailable.
        try:
            import cupy as cp
            from cupyx.scipy.sparse.linalg import eigsh
        except ImportError as exc:
            raise ImportError(
                "The cupy backend requires CuPy. For CUDA 12 install "
                "cupy-cuda12x in the notebook environment; "
                "or select backend='scipy'."
            ) from exc
        free_bytes, _ = cp.cuda.Device().mem_info
        available = free_bytes + cp.get_default_memory_pool().free_bytes()
        # Matrix, solver vectors/temporaries, and a modest library reserve.
        estimated_bytes = 8 * dimension**2 + 4 * 8 * dimension * ncv + 256 * 1024**2
        if estimated_bytes > available:
            raise MemoryError(
                f"GPU solve needs approximately {estimated_bytes / 1024**3:.2f} GiB; "
                f"{available / 1024**3:.2f} GiB is available."
            )
    else:
        from scipy.sparse.linalg import eigsh

    report(f"Building {dimension} x {dimension} Hessian in CPU row chunks...")
    started = perf_counter()
    matrix = hessian_matrix_chunked(
        ions.positions,
        ions.charges,
        ions.masses,
        trap.secular_frequencies,
        smoothing=smoothing,
        block_size=block_size,
    )
    matrix /= ION_MASS * scale
    report(f"Hessian and scaling: {perf_counter() - started:.2f} s")

    if backend == "cupy":
        started = perf_counter()
        report(f"Uploading {matrix.nbytes / 1024**3:.2f} GiB Hessian to GPU...")
        device_matrix = cp.empty(matrix.shape, dtype=cp.float64)
        # Bound transfer staging memory as well as Hessian construction memory.
        for start in range(0, dimension, 3 * block_size):
            stop = min(start + 3 * block_size, dimension)
            device_matrix[start:stop].set(matrix[start:stop])
        cp.cuda.get_current_stream().synchronize()
        del matrix
        matrix = device_matrix
        del device_matrix
        xp = cp
        report(f"GPU upload: {perf_counter() - started:.2f} s")
    else:
        xp = np

    def finish(matrix, values, vectors):
        # Check the true residual: CuPy can return without reaching tolerance.
        residual = xp.linalg.norm(matrix @ vectors - vectors * values, axis=0)
        residual /= xp.maximum(1.0, xp.abs(values))
        worst = float(xp.max(residual))
        if not np.isfinite(worst) or worst > max(10 * tol, 1e-12):
            raise RuntimeError(
                f"Mode solve did not converge: largest scaled residual {worst:.3g}. Increase maxiter or ncv."
            )
        order = xp.argsort(values)
        values, vectors = values[order], vectors[:, order]
        if backend == "cupy":
            values, vectors = cp.asnumpy(values), cp.asnumpy(vectors)
        eigenvalues = values * scale
        frequencies = np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues)) / (2 * np.pi)
        return frequencies, vectors

    try:
        if backend == "scipy":
            started = perf_counter()
            report(f"Solving {k} lowest and {k} highest modes on CPU...")
            values, vectors = eigsh(
                matrix,
                k=2 * k,
                which="BE",
                ncv=ncv,
                tol=tol,
                maxiter=maxiter,
            )
            frequencies, vectors = finish(matrix, values, vectors)
            report(f"CPU eigensolve and residual check: {perf_counter() - started:.2f} s")
            return frequencies[:k], vectors[:, :k], frequencies[-k:], vectors[:, -k:]

        ends = []
        for which, label in (("SA", "lowest"), ("LA", "highest")):
            started = perf_counter()
            report(f"Solving {k} {label} modes on GPU...")
            values, vectors = eigsh(
                matrix,
                k=k,
                which=which,
                ncv=ncv,
                tol=tol,
                maxiter=maxiter,
            )
            ends.append(finish(matrix, values, vectors))
            del values, vectors
            report(f"GPU {label} modes and residual check: {perf_counter() - started:.2f} s")
        return *ends[0], *ends[1]
    finally:
        # Keep no device matrix in the returned results, including on failure.
        del matrix


def field_gradient_tensors(positions):
    n = positions.shape[1]
    gradients = np.zeros((n, 3, 3))
    identity = np.eye(3)
    prefactor = e / (4.0 * np.pi * eps0)

    for i in range(n):
        displacement = positions[:, i, None] - positions
        r2 = np.sum(displacement**2, axis=0)

        # Exclude the ion's own electric field.
        r2[i] = np.inf

        isotropic = identity * np.sum(r2 ** (-1.5))
        directional = np.einsum("an,bn,n->ab", displacement, displacement, r2 ** (-2.5))
        gradients[i] = prefactor * (isotropic - 3.0 * directional)

    return gradients


def trap_gradient_tensor(mass, f_rf, a):
    omega_rf = 2.0 * np.pi * f_rf
    return -mass * omega_rf**2 / (4.0 * e) * np.diag(a)


def geometry_factor(V, alpha=0.0, beta=0.0):
    Vxx = V[..., 0, 0]
    Vyy = V[..., 1, 1]
    Vzz = V[..., 2, 2]
    Vxy = V[..., 0, 1]
    Vxz = V[..., 0, 2]
    Vyz = V[..., 1, 2]

    return (
        (Vzz / 4.0) * (3.0 * np.cos(beta) ** 2 - 1.0)
        + 0.5 * np.sin(2.0 * beta) * (Vxz * np.cos(alpha) + Vyz * np.sin(alpha))
        + 0.25 * np.sin(beta) ** 2 * ((Vxx - Vyy) * np.cos(2.0 * alpha) + 2.0 * Vxy * np.sin(2.0 * alpha))
    )


def quadrupole_shifts(positions, theta, J, mJ, alpha=0.0, beta=0.0):
    angular_factor = (J * (J + 1.0) - 3.0 * mJ**2) / (J * (2.0 * J - 1.0))
    prefactor = theta * angular_factor / h
    ion_gradients = field_gradient_tensors(positions)

    ion_shifts = prefactor * geometry_factor(ion_gradients, alpha, beta)
    return ion_shifts
