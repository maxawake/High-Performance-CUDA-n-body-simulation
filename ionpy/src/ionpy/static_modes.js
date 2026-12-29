(() => {
    const modes = JSON.parse(document.getElementById('mode-data').textContent);
    const el = id => document.getElementById(id);
    const crystal = el('crystal'), heating = el('heating');
    const strong = new Set(modes.strongest);
    let phase = 0, previous = null, lastFrame = 0, displacement = [], pending = false;
    const total = modes.rates.reduce((a, r) => a + (r || 0), 0);

    function populate() {
        const selected = el('mode').value || String(modes.initial);
        const indices = modes.frequencies.map((_, i) => i);
        if (el('order').value === 'heating') {
            indices.sort((a, b) => (modes.rates[b] ?? -1) - (modes.rates[a] ?? -1));
        }
        el('mode').replaceChildren(...indices.map(i => {
            const option = document.createElement('option');
            option.value = i;
            option.textContent = `${strong.has(i) ? '★ ' : ''}Mode ${i} · ${(modes.frequencies[i]/1000).toFixed(3)} kHz · ${modes.rates[i] === null ? 'heating unavailable' : modes.rates[i].toPrecision(4) + ' phonons/s'}`;
            return option;
        }));
        el('mode').value = selected;
    }

    function coordinates() {
        const sine = Math.sin(phase);
        return [0, 1, 2].map(axis => modes.positions.map((r, i) => r[axis] + displacement[i][axis] * sine));
    }

    async function update() {
        // Finish any preceding frame before updating glyphs or changing mode.
        if (pending) { setTimeout(update, 40); return; }
        pending = true;
        try {
            const alpha = Number(el('mode').value), beta = modes.vectors[alpha];
            const frequency = modes.frequencies[alpha];
            const norm = Math.sqrt(beta.flat().reduce((a, v) => a + v*v, 0));
            const maximum = Math.max(...beta.map(r => Math.hypot(...r)));
            const factor = el('amplitude').value === 'energy' && frequency > 0
                ? 1 / (norm * frequency * modes.energy_extent) : 1 / maximum;
            const scale = Number(el('scale').value) * modes.spacing * (el('reverse').checked ? -1 : 1);
            displacement = beta.map(r => r.map(v => v * factor * scale));
            phase = 0; previous = null;
            const tips = modes.positions.map((r, i) => r.map((v, a) => v + displacement[i][a]));
            const shafts = [0, 1, 2].map(a => modes.positions.flatMap((r, i) => [r[a], tips[i][a], null]));
            const nonzero = displacement.map((r,i) => Math.hypot(...r) > 0 ? i : -1).filter(i => i >= 0);
            const color = strong.has(alpha) ? '#dc2626' : '#2563eb';
            await Plotly.restyle(crystal, {x:[modes.positions.map(r=>r[0])], y:[modes.positions.map(r=>r[1])], z:[modes.positions.map(r=>r[2])]}, [0]);
            await Plotly.restyle(crystal, {x:[shafts[0]], y:[shafts[1]], z:[shafts[2]], 'line.color':color}, [1]);
            await Plotly.restyle(crystal, {
                x:[nonzero.map(i=>tips[i][0])], y:[nonzero.map(i=>tips[i][1])], z:[nonzero.map(i=>tips[i][2])],
                u:[nonzero.map(i=>.3*displacement[i][0])], v:[nonzero.map(i=>.3*displacement[i][1])], w:[nonzero.map(i=>.3*displacement[i][2])],
                customdata:[nonzero.map(i=>[i,...beta[i]])], colorscale:[[[0,color],[1,color]]]
            }, [2]);
            await Plotly.relayout(crystal, {'title.text':`Mode ${alpha} · ${(frequency/1000).toFixed(3)} kHz`});
            // Use a dedicated selection trace even when the initial mode has no valid rate.
            const selected = {type:'scatter', mode:'markers', name:'Selected', customdata:[alpha],
                x:modes.rates[alpha] === null ? [] : [frequency/1000],
                y:modes.rates[alpha] === null ? [] : [modes.rates[alpha]],
                marker:{size:15, symbol:'circle-open', color:'#111827', line:{width:3}}};
            if (heating.data.length > 1) await Plotly.deleteTraces(heating, [1]);
            await Plotly.addTraces(heating, selected);
            const weights = [0,1,2].map(a => beta.reduce((s,r)=>s+r[a]*r[a],0)/(norm*norm));
            el('info').textContent = (modes.rates[alpha] === null ? 'Heating unavailable' :
                `RF heating: ${modes.rates[alpha].toPrecision(4)} phonons/s · rank ${modes.ranked.indexOf(alpha)+1}/${modes.ranked.length}` +
                (total > 0 ? ` · ${(100*modes.rates[alpha]/total).toFixed(2)}% of total` : '')) +
                ` · axis weights x/y/z: ${weights.map(w=>(100*w).toFixed(1)+'%').join(' / ')}` +
                (frequency <= 0 ? ' · Animation disabled: unstable or zero-frequency mode' : '');
        } finally { pending = false; }
    }

    async function frame(now) {
        if (!document.body.contains(crystal)) return;
        const frequency = modes.frequencies[Number(el('mode').value)];
        if (el('play').checked && frequency > 0 && !pending && displacement.length && now-lastFrame >= 40) {
            pending = true;
            try {
                const dt = previous === null ? 0 : Math.min((now-previous)/1000, .1);
                previous = now; lastFrame = now;
                phase = (phase + 2*Math.PI*frequency/modes.reference_frequency*Number(el('speed').value)*dt) % (2*Math.PI);
                const xyz = coordinates();
                await Plotly.restyle(crystal, {x:[xyz[0]], y:[xyz[1]], z:[xyz[2]]}, [0]);
            } finally { pending = false; }
        } else if (!el('play').checked || frequency <= 0) previous = null;
        requestAnimationFrame(frame);
    }
    populate();
    el('order').onchange = populate;
    for (const id of ['mode','scale','amplitude','reverse']) el(id).onchange = update;
    el('reset').onclick = update;
    heating.on('plotly_click', event => {
        const alpha = event.points[0].customdata;
        if (Number.isInteger(alpha)) { el('mode').value = alpha; update(); }
    });
    update().then(() => requestAnimationFrame(frame));
})();
