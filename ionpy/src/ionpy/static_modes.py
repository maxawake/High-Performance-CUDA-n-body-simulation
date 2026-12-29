"""Standalone offline HTML rendering for the crystal mode viewer."""

import json
from pathlib import Path


def write_mode_html(path, crystal, heating, modes):
    import plotly.io as pio

    plots = pio.to_html(
        crystal,
        full_html=False,
        include_plotlyjs=True,
        div_id="crystal",
        config={"responsive": True},
    )
    plots += pio.to_html(
        heating,
        full_html=False,
        include_plotlyjs=False,
        div_id="heating",
        config={"responsive": True},
    )
    payload = json.dumps(modes, allow_nan=False).replace("<", "\\u003c")
    script = Path(__file__).with_name("static_modes.js").read_text(encoding="utf-8")
    document = (
        """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Crystal eigenmodes</title><style>
body{font-family:system-ui,sans-serif;max-width:1200px;margin:20px auto;padding:0 16px}
.controls{display:flex;flex-wrap:wrap;gap:16px;align-items:center;margin:12px 0}
select{max-width:100%;padding:6px}label{display:inline-flex;gap:6px;align-items:center}
#crystal{height:550px!important}#heating{height:260px!important}
</style></head><body><h2>Crystal eigenmodes</h2>
<div class="controls"><label>Order <select id="order"><option value="heating">Strongest heating first</option><option value="frequency">Frequency</option></select></label>
<select id="mode" aria-label="Mode"></select></div>
<div class="controls"><label>Movement scale <input id="scale" type="range" min="0.1" max="2" step="0.1" value="0.8"></label>
<label>Amplitude <select id="amplitude"><option value="relative">Same maximum displacement</option><option value="energy">Equal mode energy</option></select></label>
<label><input id="reverse" type="checkbox">Reverse sign</label>
<label><input id="play" type="checkbox">Play animation</label><button id="reset">Reset motion</button>
<label>Speed <input id="speed" type="range" min="0.1" max="2" step="0.1" value="1"></label></div>
<p id="info"></p><p>Motion follows r(t) = r₀ + Aβ sin(ωt) in slow motion. Equal energy assumes identical ion masses. Amplitudes are a visual scale. Red marks the five strongest heated modes.</p>
"""
        + plots
        + '<script id="mode-data" type="application/json">'
        + payload
        + "</script><script>"
        + script
        + "</script></body></html>"
    )
    destination = Path(path)
    destination.write_text(document, encoding="utf-8")
    return destination
