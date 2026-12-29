/* Charts and interactive pieces for the Tiny LM site. All data comes from data.js (window.DATA). */
(function () {
  const D = window.DATA;
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const C = {
    ink: css('--ink'), muted: css('--muted'), line: css('--line'), accent: css('--accent'), accent2: css('--accent-2'),
    good: css('--good'), bad: css('--bad'),
  };
  const CAT = ['entity_tracking', 'pronoun_resolution', 'causal_continuation', 'narrative_consistency'];
  const CATN = { entity_tracking: 'Entity tracking', pronoun_resolution: 'Pronoun resolution', causal_continuation: 'Causal continuation', narrative_consistency: 'Narrative consistency' };
  const CATC = { entity_tracking: '#c2571a', pronoun_resolution: '#0f6e8c', causal_continuation: '#2f7d4f', narrative_consistency: '#8a5cb8' };
  const MODELS = ['baseline-9m-s42', 't1-9m-s101', 't1-9m-s202', 't1-3m', 't1-18m', 't1-9m-modern', 't1-18m-modern'];
  const MODC = {
    'baseline-9m-s42': '#0f6e8c', 't1-9m-s101': '#3f93b0', 't1-9m-s202': '#79b6cc', 't1-3m': '#9aa3b2',
    't1-18m': '#123f5c', 't1-9m-modern': '#ef8d4f', 't1-18m-modern': '#c2571a',
  };
  const isModern = (n) => n.includes('modern');

  Chart.defaults.color = C.muted;
  Chart.defaults.borderColor = C.line;
  Chart.defaults.font.family = '-apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif';
  Chart.defaults.maintainAspectRatio = false;
  Chart.defaults.plugins.legend.labels.boxWidth = 12;
  const narrow = window.matchMedia('(max-width: 760px)').matches;
  if (narrow) {
    Chart.defaults.font.size = 10.5;
    Chart.defaults.plugins.legend.labels.boxWidth = 9;
    Chart.defaults.plugins.legend.labels.padding = 6;
    Chart.defaults.elements.point.radius = 1.5;
  }

  const fmtTok = (v) => v >= 1e6 ? (v / 1e6).toFixed(v < 1e7 ? 1 : 0).replace(/\.0$/, '') + 'M' : v >= 1e3 ? (v / 1e3) + 'k' : String(v);
  const logTokAxis = (title = 'tokens seen') => ({
    type: 'logarithmic', title: { display: true, text: title },
    ticks: { callback: (v) => { const l = Math.log10(v); return Math.abs(l - Math.round(l)) < 1e-6 ? fmtTok(v) : ''; } },
  });
  const group = (sel, attr, fn) => {
    document.querySelectorAll(sel).forEach((b) => b.addEventListener('click', () => {
      document.querySelectorAll(sel).forEach((x) => x.classList.remove('on'));
      b.classList.add('on'); fn(b.dataset[attr]);
    }));
  };
  const fillSelect = (el, opts, val) => { el.innerHTML = opts.map((o) => `<option value="${o}">${CATN[o] || o}</option>`).join(''); el.value = val; };

  /* ---------- clean/corrupted pair examples ---------- */
  const PAIRS = [
    ['Entity tracking', 'Mia has a ', 'red', ' ball. Mia puts the ball in a box. Later, Mia opens the box and sees the', 'blue', ' red', ' blue'],
    ['Pronoun', 'One day, ', 'Mia', ' was very happy, so', 'Sam', ' she', ' he'],
    ['Causal', 'Once upon a time, The ', 'cup fell on the floor', ' and', 'bird spread its wings', ' broke', ' flew'],
  ];
  document.getElementById('pairs').innerHTML = PAIRS.map(([cat, pre, a, post, b, t, d]) => `
    <div class="pair" style="margin-bottom:14px">
      <div style="font-family:-apple-system,sans-serif;font-weight:600;font-size:13px;margin-bottom:2px">${cat}</div>
      <div class="row"><span class="tag">clean</span><span>${pre}<span class="diff">${a}</span>${post} → <span class="tgt">${t}</span></span></div>
      <div class="row"><span class="tag">corrupted</span><span>${pre}<span class="diff">${b}</span>${post} → <span class="dis">${d}</span></span></div>
    </div>`).join('') +
    '<div class="caption">Highlighted: the one detail that differs. Green: the answer that is correct for the clean prompt. Red: the distractor, which is correct for the corrupted prompt. A fourth category, narrative consistency, works the same way.</div>';

  /* ---------- §2 developmental curve ---------- */
  const dev = D.baseline_dev.filter((d) => d.tokens > 0);
  new Chart(document.getElementById('c-dev'), {
    type: 'line',
    data: {
      datasets: [
        ...CAT.map((c) => ({ label: CATN[c], data: dev.map((d) => ({ x: d.tokens, y: d[c] })), borderColor: CATC[c], backgroundColor: CATC[c], tension: 0.25, pointRadius: 2.5, yAxisID: 'y' })),
        { label: 'Val loss', data: dev.map((d) => ({ x: d.tokens, y: d.val_loss })), borderColor: C.ink, borderDash: [6, 4], pointRadius: 0, yAxisID: 'y2', tension: 0.25 },
      ],
    },
    options: {
      interaction: { mode: 'nearest', axis: 'x', intersect: false },
      scales: {
        x: logTokAxis(),
        y: { min: 0, max: 1.05, title: { display: true, text: 'diagnostic accuracy' } },
        y2: { position: 'right', grid: { display: false }, title: { display: true, text: 'val loss' } },
      },
      plugins: { tooltip: { callbacks: { title: (it) => fmtTok(it[0].parsed.x) + ' tokens' } } },
    },
  });

  /* ---------- §3 seven models ---------- */
  const finalOG = {};
  for (const m of MODELS) { const rows = D.copying[m]; finalOG[m] = rows[rows.length - 1].order_gain; }
  const t1 = MODELS.map((n) => ({ ...D.track1.find((x) => x.name === n), order_gain: finalOG[n] }));
  const LBL = { val_loss: 'Validation loss (lower is better)', diag: 'Diagnostic accuracy', entity: 'Entity-tracking accuracy', order_gain: 'Natural-text order gain (nats)' };
  const cm = new Chart(document.getElementById('c-models'), {
    type: 'bar',
    data: { labels: t1.map((m) => m.name), datasets: [{ label: LBL.val_loss, data: t1.map((m) => m.val_loss), backgroundColor: t1.map((m) => isModern(m.name) ? C.accent2 : C.accent), borderRadius: 4 }] },
    options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: false, title: { display: true, text: LBL.val_loss } } } },
  });
  group('#models button', 'm', (k) => {
    cm.data.datasets[0].data = t1.map((m) => m[k]);
    cm.options.scales.y.title.text = LBL[k];
    cm.options.scales.y.beginAtZero = k !== 'val_loss';
    cm.options.scales.y.min = k === 'val_loss' ? 1.4 : 0;
    cm.update();
  });
  cm.options.scales.y.min = 1.4; cm.update();
  document.getElementById('t-models').innerHTML =
    '<thead><tr><th>Model</th><th class="n">Params</th><th class="n">Tokens</th><th class="n">Val loss</th><th class="n">Diag acc</th>' +
    CAT.map((c) => `<th class="n">${CATN[c].split(' ')[0]}</th>`).join('') + '<th class="n">Order gain</th></tr></thead><tbody>' +
    t1.map((m) => `<tr${m.name === 't1-18m-modern' ? ' class="hl"' : ''}><td>${m.name}</td><td class="n">${(m.params / 1e6).toFixed(1)}M</td><td class="n">${Math.round(m.tokens / 1e6)}M</td><td class="n">${m.val_loss.toFixed(3)}</td><td class="n">${m.diag.toFixed(3)}</td>` +
      CAT.map((c) => `<td class="n">${m.by_cat[c].toFixed(2)}</td>`).join('') + `<td class="n">${m.order_gain.toFixed(2)}</td></tr>`).join('') + '</tbody>';

  /* ---------- §4 patching position diagram ---------- */
  const toks = ['Mia', 'has', 'a', 'red', 'ball', '.', '…', 'sees', 'the'];
  const EXPLAIN = {
    all: '<b>Every position:</b> copy the clean activation in at all positions. At early layers this simply re-inserts the clean token ("red"), so restoration is trivially high. This is what produced the misleading "MLP0 restores 0.89" result.',
    changed: '<b>Changed token only:</b> patch only where "red" and "blue" differ. High restoration here means the component holds information <em>about that token</em>, but says nothing about whether it ever reaches the answer.',
    final: '<b>Final position only:</b> patch only at "the", where the next word is predicted. High restoration here means the information <em>has already reached</em> the answer position by this layer. This is the test that locates the actual computation.',
  };
  function drawTok(pos) {
    const g = document.getElementById('tok-row');
    const w = 86, x0 = 40;
    let s = '';
    toks.forEach((t, i) => {
      const x = x0 + i * (w + 6);
      const hot = pos === 'all' || (pos === 'changed' && i === 3) || (pos === 'final' && i === toks.length - 1);
      s += `<rect class="${hot ? 'hot' : 'box'}" x="${x}" y="40" width="${w}" height="38" rx="6"/>`;
      s += `<text x="${x + w / 2}" y="64" text-anchor="middle">${t === 'red' ? 'red / blue' : t}</text>`;
      for (let L = 0; L < 4; L++) {
        const y = 92 + L * 30;
        s += `<rect class="${hot ? 'hot' : 'box'}" x="${x + 10}" y="${y}" width="${w - 20}" height="22" rx="4" opacity="${hot ? 1 : 0.6}"/>`;
      }
    });
    s += '<text x="10" y="108" font-size="11" class="muted">L0</text><text x="10" y="198" font-size="11" class="muted">L3</text>';
    const xf = x0 + (toks.length - 1) * (w + 6) + w / 2;
    s += `<text x="${xf}" y="234" text-anchor="middle" font-size="12" fill="${C.good}">predict " red"</text>`;
    g.innerHTML = s;
    document.getElementById('pos-explain').innerHTML = EXPLAIN[pos];
  }
  drawTok('changed');
  group('#patching button[data-pos]', 'pos', drawTok);

  /* MLP all / changed / final */
  const selMlp = document.getElementById('sel-mlp');
  fillSelect(selMlp, MODELS, 'baseline-9m-s42');
  const mlpChart = new Chart(document.getElementById('c-mlp'), {
    type: 'bar', data: { labels: [], datasets: [] },
    options: { scales: { y: { min: 0, max: 1.05, title: { display: true, text: 'restoration' } }, x: { title: { display: true, text: 'MLP layer' } } } },
  });
  function drawMlp() {
    const p = D.patching[selMlp.value];
    mlpChart.data.labels = p.mlp_all.map((_, i) => 'MLP' + i);
    mlpChart.data.datasets = [
      { label: 'every position (old method)', data: p.mlp_all, backgroundColor: C.muted },
      { label: 'changed token', data: p.mlp_changed, backgroundColor: C.accent2 },
      { label: 'final position', data: p.mlp_final, backgroundColor: C.accent },
    ];
    mlpChart.update();
  }
  selMlp.onchange = drawMlp; drawMlp();

  /* residual final by layer */
  const selRes = document.getElementById('sel-resid');
  fillSelect(selRes, MODELS, 'baseline-9m-s42');
  const resChart = new Chart(document.getElementById('c-resid'), {
    type: 'line', data: { labels: [], datasets: [] },
    options: {
      interaction: { mode: 'index', intersect: false },
      scales: { y: { min: -0.1, max: 1.1, title: { display: true, text: 'final-position restoration' } }, x: { title: { display: true, text: 'layer (resid_pre)' } } },
    },
  });
  function drawRes() {
    const p = D.patching[selRes.value];
    resChart.data.labels = p.resid_final.map((_, i) => i === 0 ? 'emb' : 'L' + i);
    resChart.data.datasets = CAT.map((c) => ({ label: CATN[c], data: p.resid_final.map((l) => l[c]), borderColor: CATC[c], backgroundColor: CATC[c], borderWidth: c === 'entity_tracking' ? 3.5 : 2, tension: 0.2, pointRadius: 3 }));
    resChart.update();
  }
  selRes.onchange = drawRes; drawRes();

  /* head heatmap */
  const selH = document.getElementById('sel-heads'), selHC = document.getElementById('sel-heads-cat');
  fillSelect(selH, MODELS, 'baseline-9m-s42');
  fillSelect(selHC, CAT, 'entity_tracking');
  function heatColor(v) {
    const t = Math.max(0, Math.min(1, v / 0.7));
    const neg = v < 0 ? Math.min(1, -v / 0.3) : 0;
    if (neg > 0) return `rgba(80,140,220,${0.15 + 0.6 * neg})`;
    return `rgba(${Math.round(250 - 56 * t)},${Math.round(245 - 158 * t)},${Math.round(235 - 209 * t)},1)`;
  }
  function drawHeat() {
    const grid = D.patching[selH.value].heads_final[selHC.value];
    const nH = grid[0].length;
    let s = `<div class="heat" style="grid-template-columns:40px repeat(${nH},1fr)"><div></div>`;
    for (let h = 0; h < nH; h++) s += `<div class="h">H${h}</div>`;
    grid.forEach((row, L) => {
      s += `<div class="h">L${L}</div>`;
      row.forEach((v) => { s += `<div class="c" style="background:${heatColor(v)}" title="L${L} restoration ${v}">${Math.abs(v) >= 0.05 ? v.toFixed(2) : ''}</div>`; });
    });
    document.getElementById('heatmap').innerHTML = s + '</div>';
  }
  selH.onchange = drawHeat; selHC.onchange = drawHeat; drawHeat();

  /* ---------- §5 backup heads ---------- */
  const pts = [];
  for (const m of MODELS) for (const c of CAT) {
    const b = D.backup[m][c];
    pts.push({ x: b.removed_direct_H1, y: b.others_change_H1, m, c, h: b.H1 });
  }
  const maxX = Math.max(...pts.map((p) => p.x)) * 1.05;
  new Chart(document.getElementById('c-backup'), {
    type: 'scatter',
    data: {
      datasets: [
        ...CAT.map((c) => ({ label: CATN[c], data: pts.filter((p) => p.c === c), backgroundColor: CATC[c], pointRadius: 6, pointHoverRadius: 8 })),
        { type: 'line', label: 'perfect backup (y = x)', data: [{ x: 0, y: 0 }, { x: maxX, y: maxX }], borderColor: C.good, borderDash: [6, 4], pointRadius: 0 },
        { type: 'line', label: 'no compensation (y = 0)', data: [{ x: 0, y: 0 }, { x: maxX, y: 0 }], borderColor: C.muted, borderWidth: 1, pointRadius: 0 },
      ],
    },
    options: {
      scales: { x: { title: { display: true, text: "H1's direct contribution to the logit diff" } }, y: { min: -1.5, max: 2, title: { display: true, text: "change in other heads' direct contribution" } } },
      plugins: { tooltip: { callbacks: { label: (it) => it.raw.m ? `${it.raw.m} · ${CATN[it.raw.c]} · H1=${it.raw.h}: removed ${it.raw.x.toFixed(2)}, others ${it.raw.y >= 0 ? '+' : ''}${it.raw.y.toFixed(2)}` : '' } } },
    },
  });

  /* ---------- §6 induction ---------- */
  const IND = { order_gain: 'order gain (nats)', copy_gain: 'copy gain (nats)', nat_attn: 'max induction attention (natural text)', rand_attn: 'max induction attention (random tokens)' };
  const indChart = new Chart(document.getElementById('c-ind'), {
    type: 'line', data: { datasets: [] },
    options: {
      interaction: { mode: 'nearest', intersect: false },
      scales: { x: logTokAxis(), y: { title: { display: true, text: IND.order_gain } } },
      plugins: { tooltip: { callbacks: { title: (it) => fmtTok(it[0].parsed.x) + ' tokens' } } },
    },
  });
  function drawInd(k) {
    indChart.data.datasets = MODELS.map((m) => ({
      label: m, data: D.copying[m].filter((r) => r.tokens > 0).map((r) => ({ x: r.tokens, y: r[k] })),
      borderColor: MODC[m], backgroundColor: MODC[m], borderWidth: isModern(m) ? 3 : 2, borderDash: isModern(m) ? [5, 3] : [], pointRadius: 2, tension: 0.2,
    }));
    indChart.options.scales.y.title.text = IND[k];
    indChart.update();
  }
  drawInd('order_gain');
  group('#induction button', 'ind', drawInd);

  /* ---------- §7 grokking ---------- */
  new Chart(document.getElementById('c-grok'), {
    type: 'line',
    data: {
      datasets: [
        { label: 'train acc', data: D.grok.map((r) => ({ x: r.step, y: r.train_acc })), borderColor: C.muted, pointRadius: 0, tension: 0.1 },
        { label: 'val acc', data: D.grok.map((r) => ({ x: r.step, y: r.val_acc })), borderColor: C.accent, borderWidth: 3, pointRadius: 0, tension: 0.1 },
        { label: 'top-5 Fourier power share', data: D.grok.map((r) => ({ x: r.step, y: r.fourier_top5_frac })), borderColor: C.accent2, borderDash: [6, 4], pointRadius: 0, tension: 0.1 },
      ],
    },
    options: { interaction: { mode: 'index', intersect: false }, scales: { x: { type: 'linear', title: { display: true, text: 'training step' } }, y: { min: 0, max: 1.05 } } },
  });

  const traj = D.fourier_ablation.trajectory;
  const key = new Set(D.fourier_ablation.key_freqs_80pct);
  const sl = document.getElementById('sl-fourier'), lbl = document.getElementById('lbl-fourier');
  sl.max = traj.length - 1; sl.value = traj.length - 1;
  const freqLabels = traj[0].spectrum.map((_, i) => i + 1);
  const fc = new Chart(document.getElementById('c-fourier'), {
    type: 'bar',
    data: { labels: freqLabels, datasets: [{ label: 'power share', data: [], backgroundColor: freqLabels.map((f) => key.has(f) ? C.accent2 : C.accent), borderRadius: 2 }] },
    options: { animation: { duration: 150 }, plugins: { legend: { display: false } }, scales: { y: { min: 0, max: 0.2, title: { display: true, text: 'share of embedding power' } }, x: { title: { display: true, text: 'frequency k (orange = 8 key frequencies)' } } } },
  });
  function drawF() { const t = traj[+sl.value]; fc.data.datasets[0].data = t.spectrum; lbl.textContent = 'step ' + t.step; fc.update(); }
  sl.oninput = drawF; drawF();

  new Chart(document.getElementById('c-ablate'), {
    type: 'bar',
    data: {
      labels: ['no ablation', 'remove top-5 freqs', 'keep only top-5', 'keep only 8 key freqs', 'remove 5 random freqs'],
      datasets: [{ data: [1.0, 0.016, 0.84, 0.999, 1.0], backgroundColor: [C.muted, C.bad, C.accent2, C.good, C.muted], borderRadius: 4 }],
    },
    options: { indexAxis: 'y', plugins: { legend: { display: false } }, scales: { x: { min: 0, max: 1, title: { display: true, text: 'validation accuracy' } } } },
  });

  /* ---------- §8 state tracking ---------- */
  const EX = [
    ['SET', 'A', '3'], ['SET', 'B', '7'], ['SET', 'C', '12', 't'], ['SET', 'D', '0'],
    ['SWAP', 'A', 'C', 't'], ['INC', 'A', '', 't'], ['SET', 'B', '5'], ['SWAP', 'A', 'D', 't'], ['INC', 'D', '', 't'], ['SWAP', 'B', 'C'],
  ];
  document.getElementById('st-example').innerHTML = EX.map(([op, a, b, t]) =>
    `<span class="op${t ? ' trace' : ''}">${op}</span><span${t ? ' class="trace"' : ''}>${a}</span>${b ? `<span${t ? ' class="trace"' : ''}>${b}</span>` : ''}<span style="border:none;background:none;color:var(--muted)">;</span>`).join('') +
    '<span class="op q">QUERY</span><span class="q">D</span><span class="q">→ 14</span>';
  document.getElementById('st-explain').innerHTML = 'Values wrap mod 16. To answer <b>D</b>, trace backwards: <code>INC D</code> (+1 hop), then <code>SWAP A D</code> says D\'s value came from A, then <code>INC A</code> (+1 hop), then <code>SWAP A C</code> says it came from C, and <code>SET C 12</code> ends the trace. 12 + 2 = <b>14</b>, at <b>dependency depth 2</b>. Highlighted tokens are the ones on the trace; everything else is a distractor.';

  const runs = D.depth_sweep.filter((r) => r.steps === 4000);
  const mean = (arr) => arr.reduce((a, b) => a + b, 0) / arr.length;
  const agg = (filt) => mean(runs.filter(filt).map((r) => r.final.val_acc));
  const ops = [2, 3, 4, 6], layers = [2, 4, 6, 8];
  const barOpts = (xt) => ({ plugins: { legend: { display: false } }, scales: { y: { min: 0, max: 1, title: { display: true, text: 'val accuracy' } }, x: { title: { display: true, text: xt } } } });
  new Chart(document.getElementById('c-sweep-ops'), {
    type: 'bar', data: { labels: ops.map(String), datasets: [{ data: ops.map((o) => agg((r) => r.n_layer === 4 && r.n_ops === o)), backgroundColor: C.accent, borderRadius: 4 }] }, options: barOpts('number of operations (4 layers)'),
  });
  new Chart(document.getElementById('c-sweep-layers'), {
    type: 'bar', data: { labels: layers.map(String), datasets: [{ data: layers.map((l) => agg((r) => r.n_ops === 6 && r.n_layer === l)), backgroundColor: C.accent2, borderRadius: 4 }] }, options: barOpts('number of layers (6 operations)'),
  });

  const DEPC = ['#2f7d4f', '#0f6e8c', '#8a5cb8', '#c2571a', '#b3342b'];
  const freshChart = new Chart(document.getElementById('c-fresh'), {
    type: 'line', data: { datasets: [] },
    options: { interaction: { mode: 'index', intersect: false }, scales: { x: { type: 'linear', title: { display: true, text: 'training step (fresh batch every step)' } }, y: { min: 0, max: 1.05, title: { display: true, text: 'val accuracy' } } } },
  });
  function drawFresh(seed) {
    const h = D.fresh[seed];
    freshChart.data.datasets = [
      { label: 'overall', data: h.map((r) => ({ x: r.step, y: r.val_acc })), borderColor: C.ink, borderWidth: 3.5, pointRadius: 0, tension: 0.2 },
      ...[0, 1, 2, 3, 4].map((d) => ({ label: 'depth ' + d, data: h.map((r) => ({ x: r.step, y: r.by_depth[String(d)] })), borderColor: DEPC[d], borderWidth: 2, pointRadius: 0, tension: 0.2 })),
    ];
    freshChart.update();
  }
  drawFresh('43');
  group('#state button[data-seed]', 'seed', drawFresh);

  /* ---------- §9 DiLoCo workers ---------- */
  let w = '';
  for (let i = 0; i < 8; i++) {
    const x = 30 + i * 108;
    w += `<rect class="cool" x="${x}" y="120" width="92" height="56" rx="6"/><text x="${x + 46}" y="143" text-anchor="middle">worker ${i}</text><text x="${x + 46}" y="160" text-anchor="middle" class="muted" font-size="10">50 inner steps</text>`;
    w += `<path class="arrow" d="M${x + 46} 118 L${450 + (i - 3.5) * 14} 62"/>`;
  }
  w += '<text x="450" y="196" text-anchor="middle" class="muted" font-size="11">domains: cosmopedia · fineweb-edu · Python, 55 outer rounds ≈ 360M tokens</text>';
  document.getElementById('diloco-workers').innerHTML = w;

  /* ---------- gallery ---------- */
  const FIGS = [
    ['loss_curve', 'Baseline 9M loss curve'], ['diagnostic_emergence', 'Diagnostic accuracy by category over training'],
    ['track1_comparison', 'Track 1: seven-model comparison'], ['track1_developmental_curves', 'Track 1 developmental curves'],
    ['track1_circuit_comparison', 'Track 1 circuit comparison'], ['circuit_emergence', 'Circuit emergence (baseline)'],
    ['attention_taxonomy', 'Attention head taxonomy'], ['patching_heatmaps', 'Original (all-position) patching heatmaps; see §4 correction'],
    ['induction_prev_token_trajectories', 'Induction and previous-token score trajectories'], ['synthetic_induction_phase_transition', 'Random-token induction probe'],
    ['neuron_atlas', 'Neuron atlas summary'], ['track3_grokking_and_state_tracking', 'Track 3: grokking and state tracking'],
    ['track3_fourier_spectrum', 'Track 3: Fourier spectrum over training'], ['track3_depth_vs_hops', 'Track 3: depth sweep vs hops'],
  ];
  document.getElementById('gallery').innerHTML = FIGS.map(([f, cap]) => `<figure><img loading="lazy" src="figures/${f}.png" alt="${cap}"><figcaption>${cap}</figcaption></figure>`).join('');
  const lb = document.getElementById('lightbox');
  document.getElementById('gallery').addEventListener('click', (e) => { if (e.target.tagName === 'IMG') { lb.querySelector('img').src = e.target.src; lb.style.display = 'flex'; } });
  lb.addEventListener('click', () => { lb.style.display = 'none'; });
})();

/* ---------- navigation: mobile menu, active section, back-to-top ---------- */
(function () {
  const nav = document.querySelector('nav.top');
  const btn = document.getElementById('menu-btn');
  const cur = document.getElementById('nav-current');
  const links = [...document.querySelectorAll('#nav-links a')];
  const setOpen = (o) => { nav.classList.toggle('open', o); btn.setAttribute('aria-expanded', String(o)); btn.textContent = o ? 'Close ✕' : 'Sections ☰'; };
  btn.addEventListener('click', () => setOpen(!nav.classList.contains('open')));
  links.forEach((a) => a.addEventListener('click', () => setOpen(false)));
  document.addEventListener('click', (e) => { if (!nav.contains(e.target)) setOpen(false); });

  const byId = Object.fromEntries(links.map((a) => [a.getAttribute('href').slice(1), a]));
  const sections = [...document.querySelectorAll('main section[id]')];
  function update() {
    const y = window.scrollY + 90;
    let active = null;
    for (const s of sections) if (s.offsetTop <= y) active = s;
    links.forEach((a) => a.classList.remove('active'));
    if (active && byId[active.id]) {
      const a = byId[active.id];
      a.classList.add('active');
      cur.textContent = a.textContent;
      if (!nav.classList.contains('open') && window.innerWidth > 760) {
        const inner = a.parentElement;
        const l = a.offsetLeft - inner.offsetLeft;
        if (l < inner.scrollLeft || l + a.offsetWidth > inner.scrollLeft + inner.clientWidth) inner.scrollTo({ left: l - 40, behavior: 'smooth' });
      }
    } else cur.textContent = '';
    document.getElementById('to-top').classList.toggle('show', window.scrollY > 800);
  }
  let ticking = false;
  window.addEventListener('scroll', () => { if (!ticking) { ticking = true; requestAnimationFrame(() => { update(); ticking = false; }); } }, { passive: true });
  update();
})();
