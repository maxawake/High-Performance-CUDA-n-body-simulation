# ionpy

## Partial mode spectra on CPU or GPU

`get_mode_extremes` computes only the lowest and highest modes, with a
chunked dense Hessian and a restarted iterative eigensolver:

```python
from ionpy.physics.spectrum import get_mode_extremes

freqs_low, vecs_low, freqs_high, vecs_high = get_mode_extremes(
    ions, trap, k=10, backend="cupy", ncv=100, tol=1e-6,
    maxiter=20000, verbose=True,
)
```

For the project's CUDA 12 setup, install optional CuPy in the same Python
environment as the notebook with `python -m pip install cupy-cuda12x`
(or `%pip install cupy-cuda12x` inside Jupyter), then restart the kernel.
For CUDA 13, use `cupy-cuda13x` instead. See the
[CuPy installation guide](https://docs.cupy.dev/en/stable/install.html).
Use `backend="scipy"` to run on CPU without CuPy; GPU failures are reported
instead of silently switching to CPU.

At 10,000 ions the float64 Hessian is 6.71 GiB. The GPU path builds and scales
it on CPU, uploads it in chunks, releases the CPU matrix, and reuses one GPU
matrix for sequential smallest/largest Lanczos solves. Allow about 7–8 GiB
of available VRAM. Results are sorted NumPy arrays in Hz with ion-major
eigenvector columns, using the same reference ion mass as `get_mode_spectrum`.
Unstable modes retain negative signed frequencies. The true eigenpair
residuals are checked before returning results. `maxiter` counts Lanczos
steps in CuPy and ARPACK update iterations in SciPy, so the limits are not
directly comparable. CuPy may retain freed VRAM in its pool for reuse.

These modes do not cover the full spectrum; a maximum heating rate over
this subset is not necessarily the maximum over all modes.

## Interactive crystal modes

Run `uv sync` in this directory to install the project dependencies, including
Plotly and Dash. The final cell in `notebooks/calculator.ipynb` opens the mode
viewer in a separate browser tab after the mode spectrum and RF heating rates have been calculated.

```python
from ionpy.visualization import create_mode_viewer

app = create_mode_viewer(ions, freqs_Hz, eigenvecs, heating_rates)
# From a notebook, open a separate browser tab:
app.run(jupyter_mode="tab", port=8051)
# From a Python script, serve at http://127.0.0.1:8051:
# app.run(port=8051)
```

Use the equilibrium `ions` that defined the spectrum, with eigenvector columns
in ion-major order (x0, y0, z0, x1, y1, z1, …). Heating rates are in phonons/s.
Select a mode from the searchable dropdown or click the heating plot. The five
strongest heated modes are marked with stars and red arrows/plot markers;
the initial selection is the strongest heated mode. Sorting by heating keeps
original mode indices. Nonpositive frequencies and invalid rates are excluded
from rankings but their eigenvectors remain selectable.

Arrow lengths preserve relative amplitudes within each mode and are scaled to
the typical ion spacing for visibility; they are not physical displacements.
The scale slider and sign toggle help inspect weak components and opposite
oscillation phases. The crystal camera remains fixed when switching modes.

Enable **Play animation** to oscillate the ions along the selected eigenvector;
uncheck it to pause, or use **Reset motion** to return to equilibrium. Faint
markers show equilibrium positions and arrows remain anchored there. The speed
slider sets the fastest stable mode's displayed cycles per second; other modes
retain their physical frequency ratios. Switching modes resets the phase.

The default amplitude model gives each mode the same largest ion displacement.
**Equal mode energy** instead uses normalized eigenvectors and amplitudes
proportional to `1/f = 1/sqrt(eigenvalue)`, assuming identical ion masses. Both use an arbitrary common visual
scale, not measured motion or heating-driven amplitude growth. Zero-frequency
and unstable modes are not animated as harmonic oscillations.

## Offline HTML export

After creating the viewer and calculating the modes once:

```python
mode_app.export_html("crystal_modes.html")
```

Open `crystal_modes.html` directly in a browser or share that single file. It
includes Plotly and all mode data, and needs no Python server, internet
connection, or original snapshot files. Mode selection, heating-plot clicks,
sorting, amplitude controls and animation work in the browser. The file grows
with the number of modes and ions because all eigenvectors are embedded.
Exporting requires the same Python dependencies as creating the Dash viewer.
