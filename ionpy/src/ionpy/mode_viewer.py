"""Interactive crystal eigenmodes using ion-major eigenvector columns."""

import numpy as np


def create_mode_viewer(ions, frequencies_hz, eigenvectors, heating_rates):
    """Return a browser Dash app; run with ``app.run(port=8051)``.

    From a notebook, use ``app.run(jupyter_mode='tab', port=8051)``
    to open the viewer in a separate browser tab.

    Positions must be the equilibrium crystal used to calculate eigenvectors.
    Eigenvectors have shape (3*N, M), ordered x0,y0,z0,x1,y1,z1,...;
    heating rates are in phonons/s. Nonpositive frequencies and invalid rates
    remain selectable but are excluded from heating rankings. Arrow lengths
    preserve relative amplitudes within each mode, with a visual scale only.
    The equal-energy amplitude model assumes identical ion masses.
    """
    import plotly.graph_objects as go
    from dash import Dash, Input, Output, dcc, html

    positions = np.asarray(ions.positions, dtype=float).T.copy()
    frequencies = np.asarray(frequencies_hz, dtype=float).copy()
    vectors = np.asarray(eigenvectors, dtype=float).copy()
    rates = np.asarray(heating_rates, dtype=float).copy()
    count = frequencies.size
    if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions):
        raise ValueError("Expected a nonempty crystal with positions (3, N)")
    if frequencies.shape != (count,) or not count or rates.shape != (count,):
        raise ValueError(
            "Frequencies and heating rates must be matching nonempty 1D arrays"
        )
    if vectors.shape != (3 * len(positions), count):
        raise ValueError("Eigenvectors must have shape (3*N, number of modes)")
    if not all(np.all(np.isfinite(a)) for a in (positions, frequencies, vectors)):
        raise ValueError("Positions, frequencies and eigenvectors must be finite")
    if np.any(np.linalg.norm(vectors, axis=0) == 0):
        raise ValueError("Eigenvectors must be nonzero")

    valid = (frequencies > 0) & np.isfinite(rates) & (rates >= 0)
    ranked = np.flatnonzero(valid)
    ranked = ranked[np.argsort(-rates[ranked], kind="stable")]
    ranks = {int(alpha): rank + 1 for rank, alpha in enumerate(ranked)}
    strongest = set(map(int, ranked[:5]))
    initial = int(ranked[0]) if len(ranked) else 0
    total = rates[valid].sum()
    # Typical ion spacing keeps glyphs readable for both chains and 3D crystals.
    from scipy.spatial import cKDTree

    distances = (
        cKDTree(positions).query(positions, k=2)[0][:, 1] if len(positions) > 1 else []
    )
    spacing = (
        np.median(np.asarray(distances)[np.asarray(distances) > 0])
        if np.any(np.asarray(distances) > 0)
        else 1e-6
    )
    base = ions.plot_3d(size=5, show=False)
    base.data[0].name = "Equilibrium ions"
    base.data[0].customdata = np.arange(len(positions))
    base.data[
        0
    ].hovertemplate = "Ion %{customdata}<br>x=%{x:.3e} m<br>y=%{y:.3e} m<br>z=%{z:.3e} m<extra></extra>"
    padding = 2.2 * spacing
    # Fix the scene proportions from the equilibrium crystal, rather than
    # allowing Plotly to recompute them from the moving ion coordinates.
    spans = np.ptp(positions, axis=0) + 2 * padding
    base.update_layout(
        height=550,
        scene_aspectmode="manual",
        scene_aspectratio=dict(zip("xyz", spans / spans.max())),
        scene_uirevision="crystal",
        uirevision="crystal",
        margin=dict(l=0, r=0, b=0, t=45),
    )
    for axis, coordinate in zip("xyz", positions.T):
        base.layout.scene[axis + "axis"].autorange = False
        base.layout.scene[axis + "axis"].range = [
            coordinate.min() - padding,
            coordinate.max() + padding,
        ]

    stable = frequencies > 0
    reference_frequency = frequencies[stable].max() if np.any(stable) else 1.0
    # Normalize columns so an equal-energy comparison does not depend on the
    # input eigensolver's eigenvector normalization.
    unit_vectors = vectors / np.linalg.norm(vectors, axis=0)
    energy_extent = (
        (
            np.linalg.norm(
                unit_vectors[:, stable].T.reshape(-1, len(positions), 3), axis=2
            )
            / frequencies[stable, None]
        ).max()
        if np.any(stable)
        else 1.0
    )

    def figures(alpha, scale, reverse, amplitude="relative"):
        alpha = int(alpha)
        beta = vectors[:, alpha].reshape(-1, 3)
        if amplitude == "energy" and frequencies[alpha] > 0:
            # E = 1/2 m omega^2 A^2: at equal energy, A is proportional to 1/omega.
            displacement = (
                unit_vectors[:, alpha].reshape(-1, 3)
                / frequencies[alpha]
                / energy_extent
                * float(scale)
                * spacing
            )
        else:
            displacement = beta * (
                float(scale) * spacing / np.linalg.norm(beta, axis=1).max()
            )
        if reverse:
            displacement = -displacement
        tips = positions + displacement
        color = "#dc2626" if alpha in strongest else "#2563eb"
        fig = go.Figure(base)
        # Explicit shafts and raw-size cone heads preserve each ion's amplitude.
        shafts = np.full((len(positions), 3, 3), np.nan)
        shafts[:, 0] = positions
        shafts[:, 1] = tips
        fig.add_trace(
            go.Scatter3d(
                x=shafts[:, :, 0].ravel(),
                y=shafts[:, :, 1].ravel(),
                z=shafts[:, :, 2].ravel(),
                mode="lines",
                line=dict(color=color, width=5),
                hoverinfo="skip",
                name="Eigenvector",
            )
        )
        nonzero = np.linalg.norm(displacement, axis=1) > 0
        heads = 0.3 * displacement[nonzero]
        fig.add_trace(
            go.Cone(
                x=tips[nonzero, 0],
                y=tips[nonzero, 1],
                z=tips[nonzero, 2],
                u=heads[:, 0],
                v=heads[:, 1],
                w=heads[:, 2],
                anchor="tip",
                sizemode="raw",
                sizeref=1,
                colorscale=[[0, color], [1, color]],
                showscale=False,
                customdata=np.column_stack((np.flatnonzero(nonzero), beta[nonzero])),
                hovertemplate="Ion %{customdata[0]}<br>βx=%{customdata[1]:.4f}<br>βy=%{customdata[2]:.4f}<br>βz=%{customdata[3]:.4f}<extra></extra>",
                showlegend=False,
            )
        )
        equilibrium = go.Scatter3d(
            x=positions[:, 0],
            y=positions[:, 1],
            z=positions[:, 2],
            mode="markers",
            marker=dict(size=3, color="#94a3b8", opacity=0.25),
            name="Equilibrium",
            hoverinfo="skip",
        )
        fig.add_trace(equilibrium)
        fig.data[0].name = "Moving ions"
        fig.update_layout(title=f"Mode {alpha} · {frequencies[alpha] / 1e3:.3f} kHz")
        if valid[alpha]:
            share = (
                f" · {100 * rates[alpha] / total:.2f}% of total" if total > 0 else ""
            )
            info = f"RF heating: {rates[alpha]:.4g} phonons/s · rank {ranks[alpha]}/{len(ranked)}{share}"
        else:
            info = "Heating unavailable (nonpositive frequency or invalid rate)"
        weights = np.sum(beta**2, axis=0) / np.sum(beta**2)
        info += f" · axis weights: x {weights[0]:.1%}, y {weights[1]:.1%}, z {weights[2]:.1%}"
        chart = go.Figure(
            go.Scatter(
                x=frequencies[valid] / 1e3,
                y=rates[valid],
                customdata=np.flatnonzero(valid),
                mode="markers",
                marker=dict(
                    size=8,
                    color=[
                        "#dc2626" if i in strongest else "#94a3b8"
                        for i in np.flatnonzero(valid)
                    ],
                ),
                hovertemplate="Mode %{customdata}<br>%{x:.3f} kHz<br>%{y:.4g} phonons/s<extra></extra>",
                name="Modes",
            )
        )
        if valid[alpha]:
            chart.add_trace(
                go.Scatter(
                    x=[frequencies[alpha] / 1e3],
                    y=[rates[alpha]],
                    customdata=[alpha],
                    mode="markers",
                    marker=dict(
                        size=15, symbol="circle-open", color="#111827", line_width=3
                    ),
                    name="Selected",
                )
            )
        chart.update_layout(
            xaxis_title="Mode frequency [kHz]",
            yaxis_title="RF heating [phonons/s]",
            yaxis_type="log"
            if np.any(rates[valid] > 0) and np.all(rates[valid] > 0)
            else "linear",
            uirevision="heating",
            margin=dict(l=65, r=20, b=45, t=35),
            title="Click a mode · red = five strongest heated modes",
        )
        if frequencies[alpha] <= 0:
            info += " · Animation disabled: unstable or zero-frequency mode"
        else:
            info += (
                f" · eigenvalue ω² = {(2 * np.pi * frequencies[alpha]) ** 2:.4g} s⁻²"
            )
        motion = dict(
            positions=positions.tolist(),
            displacement=displacement.tolist(),
            frequency=float(max(frequencies[alpha], 0)),
            reference_frequency=float(reference_frequency),
        )
        return dict(figure=fig.to_plotly_json(), motion=motion), chart, info

    def options(order):
        indices = (
            ranked.tolist() + np.flatnonzero(~valid).tolist()
            if order == "heating"
            else range(count)
        )
        return [
            dict(
                value=int(i),
                label=f"{'★ ' if i in strongest else ''}Mode {i} · {frequencies[i] / 1e3:.3f} kHz · "
                + (f"{rates[i]:.3g} phonons/s" if valid[i] else "heating unavailable"),
            )
            for i in indices
        ]

    app = Dash(__name__)
    crystal, heating, info = figures(initial, 0.8, False)
    app.layout = html.Div(
        [
            html.H3("Crystal eigenmodes"),
            dcc.RadioItems(
                id="mode-order",
                options=[
                    {"label": "Frequency order", "value": "frequency"},
                    {"label": "Strongest heating first", "value": "heating"},
                ],
                value="heating",
                inline=True,
            ),
            dcc.Dropdown(
                id="mode-select",
                options=options("heating"),
                value=initial,
                clearable=False,
            ),
            html.Label("Arrow / movement scale (relative to typical ion spacing)"),
            dcc.Slider(id="arrow-scale", min=0.1, max=2, step=0.1, value=0.8),
            dcc.Checklist(
                id="reverse-mode",
                options=[{"label": "Reverse eigenvector sign", "value": "reverse"}],
                value=[],
            ),
            dcc.RadioItems(
                id="amplitude-model",
                options=[
                    {"label": "Same maximum displacement", "value": "relative"},
                    {
                        "label": "Equal mode energy (amplitude ∝ 1/√eigenvalue)",
                        "value": "energy",
                    },
                ],
                value="relative",
                inline=True,
            ),
            dcc.Checklist(
                id="animate-mode",
                options=[{"label": "Play animation", "value": "play"}],
                value=[],
            ),
            html.Button("Reset motion", id="reset-motion", n_clicks=0),
            html.Label("Playback speed (fastest mode: cycles per second)"),
            dcc.Slider(id="playback-speed", min=0.1, max=2, step=0.1, value=1),
            dcc.Interval(id="motion-tick", interval=40, disabled=True),
            dcc.Store(id="motion-config", data=crystal),
            dcc.Store(id="motion-state", data={"phase": 0, "timestamp": None}),
            html.Div(info, id="mode-info"),
            html.Div(
                "Motion follows r(t) = r₀ + Aβ sin(ωt) in slow motion. Eigenvalues set frequency, not amplitude; choose a visual amplitude model. Arrows stay anchored at equilibrium."
            ),
            dcc.Graph(
                id="crystal-modes", figure=crystal["figure"], style={"height": "550px"}
            ),
            dcc.Graph(id="mode-heating", figure=heating, style={"height": "260px"}),
        ],
        style={"maxWidth": "1200px", "margin": "auto", "fontFamily": "sans-serif"},
    )

    @app.callback(Output("mode-select", "options"), Input("mode-order", "value"))
    def reorder(order):
        return options(order)

    @app.callback(
        Output("mode-select", "value"),
        Input("mode-heating", "clickData"),
        prevent_initial_call=True,
    )
    def select_mode(click):
        from dash import no_update

        return int(click["points"][0]["customdata"]) if click else no_update

    @app.callback(
        Output("motion-config", "data"),
        Output("mode-heating", "figure"),
        Output("mode-info", "children"),
        Input("mode-select", "value"),
        Input("arrow-scale", "value"),
        Input("reverse-mode", "value"),
        Input("amplitude-model", "value"),
    )
    def update(alpha, scale, reverse, amplitude):
        return figures(alpha, scale, "reverse" in reverse, amplitude)

    from dash import State

    # Frames are calculated in the browser without per-frame server requests.
    app.clientside_callback(
        """
        function(tick, config, playing, speed, reset, state) {
            const trigger = dash_clientside.callback_context.triggered;
            const changed = trigger.some(t =>
                t.prop_id === 'motion-config.data' || t.prop_id === 'reset-motion.n_clicks');
            const now = performance.now();
            let phase = changed ? 0 : (state && state.phase || 0);
            const motion = config.motion;
            const active = playing.includes('play') && motion.frequency > 0;
            if (active && !changed && state && state.timestamp !== null) {
                const dt = Math.min(Math.max((now - state.timestamp) / 1000, 0), 0.1);
                phase = (phase + 2 * Math.PI * motion.frequency /
                         motion.reference_frequency * speed * dt) % (2 * Math.PI);
            }
            const sine = Math.sin(phase);
            const xyz = [[], [], []];
            motion.positions.forEach((r, i) => {
                for (let axis = 0; axis < 3; axis++) {
                    xyz[axis].push(r[axis] + motion.displacement[i][axis] * sine);
                }
            });
            const data = config.figure.data.slice();
            data[0] = Object.assign({}, data[0], {x: xyz[0], y: xyz[1], z: xyz[2]});
            return [Object.assign({}, config.figure, {data: data}),
                    {phase: phase, timestamp: active ? now : null}, !active];
        }
        """,
        Output("crystal-modes", "figure"),
        Output("motion-state", "data"),
        Output("motion-tick", "disabled"),
        Input("motion-tick", "n_intervals"),
        Input("motion-config", "data"),
        Input("animate-mode", "value"),
        Input("playback-speed", "value"),
        Input("reset-motion", "n_clicks"),
        State("motion-state", "data"),
    )

    def export_html(path):
        """Write a standalone offline viewer containing all modes and controls."""
        from ionpy.static_modes import write_mode_html

        return write_mode_html(
            path,
            crystal["figure"],
            heating,
            dict(
                positions=positions.tolist(),
                vectors=vectors.T.reshape(count, -1, 3).tolist(),
                frequencies=frequencies.tolist(),
                rates=[float(r) if v else None for r, v in zip(rates, valid)],
                ranked=ranked.tolist(),
                strongest=sorted(strongest),
                initial=initial,
                spacing=float(spacing),
                energy_extent=float(energy_extent),
                reference_frequency=float(reference_frequency),
            ),
        )

    app.export_html = export_html
    return app
