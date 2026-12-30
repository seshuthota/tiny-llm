import React from 'react';
import {interpolate} from 'remotion';
import {Arrow, Bars, Box, C, Formula, Pointer, Section, Text, alpha, at, done, ends, ramp, useTime} from './kit';
import {LineChart, Switch, Tag, chartXY} from './common';
import D from './data.json';

// Numbers: data.json = scripts/videos/data/extension.json. LOCAL = runs/local-24m-py20-s42 (one GPU, AdamW);
// T2 = the Track 2 DiLoCo run. The loss landscape below is a toy function: an illustration only.
const LOCAL = D.runs['local-24m-py20-s42'].curves;
const T2 = D.track2.curves;
const DL = D.diloco;
const STEPS_LOCAL = D.adamw_steps_360M;
const STEPS_WORKER = DL.rounds * DL.inner_steps;
const fmt = (n: number) => n.toLocaleString('en-US');
const M = (v: number) => `${Math.round(v / 1e6)}M`;

// ---------- the toy landscape (illustration) ----------
const f = (x: number, y: number) => 0.15 * (x - 2.2) ** 2 + 1.2 * (y - 0.4 * Math.sin(1.3 * x)) ** 2;
const grad = (x: number, y: number): [number, number] => {
  const dy = 2.4 * (y - 0.4 * Math.sin(1.3 * x));
  return [0.3 * (x - 2.2) + dy * (-0.4 * 1.3 * Math.cos(1.3 * x)), dy];
};
function rng(seed: number) {
  let a = seed >>> 0;
  const u = () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u());
}
function sgd(start: [number, number], n: number, lr = 0.18, noise = 0, seed = 0): [number, number][] {
  const g = rng(seed + 1);
  let p: [number, number] = [...start];
  const out: [number, number][] = [p];
  for (let i = 0; i < n; i++) {
    const [gx, gy] = grad(...p);
    p = [p[0] - lr * (gx + noise * g()), p[1] - lr * (gy + noise * g())];
    out.push(p);
  }
  return out;
}
const START: [number, number] = [-2.6, 1.6];
const SGD = sgd(START, 60);
type Round = {shared: [number, number]; paths: [number, number][][]; next: [number, number]};
const ROUNDS: Round[] = (() => {
  let shared: [number, number] = [...START];
  const out: Round[] = [];
  for (let r = 0; r < 6; r++) {
    const paths = Array.from({length: 8}, (_, w) => sgd(shared, 6, 0.24, 0.55, 100 * r + w));
    const avg = paths.reduce((a, p) => [a[0] + (p[6][0] - shared[0]) / 8, a[1] + (p[6][1] - shared[1]) / 8], [0, 0]);
    const next: [number, number] = [shared[0] + 0.7 * avg[0], shared[1] + 0.7 * avg[1]];
    out.push({shared, paths, next});
    shared = next;
  }
  return out;
})();
const LX = 640, LY = 560, LW = 960, LH = 570;
const lx = (x: number) => LX - LW / 2 + ((x + 3.2) / 6.4) * LW;
const ly = (y: number) => LY + LH / 2 - ((y + 1.6) / 3.8) * LH;
const pathD = (pts: [number, number][]) => pts.map(([x, y], i) => `${i ? 'L' : 'M'} ${lx(x).toFixed(1)} ${ly(y).toFixed(1)}`).join(' ');
const MIN: [number, number] = [2.2, 0.4 * Math.sin(1.3 * 2.2)];
const CELLS = (() => {
  const out: {x: number; y: number; v: number}[] = [];
  for (let i = 0; i < 48; i++) for (let j = 0; j < 30; j++) {
    const x = -3.2 + (i + 0.5) * (6.4 / 48), y = -1.6 + (j + 0.5) * (3.8 / 30);
    out.push({x, y, v: f(x, y)});
  }
  return out;
})();
const VMAX = Math.max(...CELLS.map(c => c.v));
const Landscape: React.FC<{at: number}> = ({at: a}) => {
  const now = useTime();
  const o = ramp(now, a, 0.8);
  const cw = LW / 48, ch = LH / 30;
  return <svg data-box="landscape" style={{position: 'absolute', left: LX - LW / 2, top: LY - LH / 2, opacity: o, borderRadius: 12}} width={LW} height={LH}>
    {CELLS.map((c, k) => <rect key={k} x={lx(c.x) - LX + LW / 2 - cw / 2} y={ly(c.y) - LY + LH / 2 - ch / 2} width={cw + 0.5} height={ch + 0.5}
      fill={alpha(C.blue, 0.85 - 0.8 * Math.pow(c.v / VMAX, 0.35))}/>)}
    <text x={lx(MIN[0]) - LX + LW / 2} y={ly(MIN[1]) - LY + LH / 2 + 12} textAnchor="middle" fontSize={40} fill={C.accent}>★</text>
  </svg>;
};
/** The part of a path shown at progress p (0..1), as SVG. */
const Trace: React.FC<{pts: [number, number][]; p: number; color: string; width?: number; dot?: boolean; opacity?: number}> =
  ({pts, p, color, width = 4, dot = true, opacity = 1}) => {
    if (p <= 0) return null;
    const n = Math.max(1, Math.round(p * (pts.length - 1)));
    const shown = pts.slice(0, n + 1);
    const [ex, ey] = shown[shown.length - 1];
    return <g opacity={opacity}>
      <path d={pathD(shown)} fill="none" stroke={color} strokeWidth={width} strokeLinejoin="round"/>
      {dot && <circle cx={lx(ex)} cy={ly(ey)} r={10} fill={color} stroke="#FFFFFF" strokeWidth={3}/>}
    </g>;
  };

// ---------- 1 · intro ----------
const TA = 360, TW = 1200, tx = (v: number) => TA + (v / 360e6) * TW;
const TokenAxis: React.FC<{y: number; at: number; marks: {v: number; label: string; color: string; at: number}[]}> = ({y, at: a, marks}) => {
  const now = useTime();
  return <svg style={{position: 'absolute', left: 0, top: 0, opacity: ramp(now, a, 0.5)}} width={1920} height={1080}>
    <line x1={tx(0)} y1={y} x2={tx(360e6)} y2={y} stroke={C.fg} strokeWidth={3}/>
    {[0, 90e6, 180e6, 270e6, 360e6].map(v => <g key={v}><line x1={tx(v)} y1={y - 8} x2={tx(v)} y2={y + 8} stroke={C.fg} strokeWidth={3}/>
      <text x={tx(v)} y={y + 44} textAnchor="middle" fontSize={28} fill={C.dim} fontFamily={C.font}>{M(v)}</text></g>)}
    <text x={tx(360e6)} y={y + 84} textAnchor="end" fontSize={28} fill={C.dim} fontFamily={C.font}>training tokens</text>
    {marks.map((m, i) => { const q = ramp(now, m.at, 0.5); return q > 0 ? <g key={i} opacity={q}>
      <circle cx={tx(m.v)} cy={y} r={16} fill={m.color} stroke="#FFFFFF" strokeWidth={3}/>
      <text x={tx(m.v)} y={y - 34} textAnchor="middle" fontSize={32} fill={m.color} fontFamily={C.font} fontWeight={700}>{m.label}</text></g> : null; })}
  </svg>;
};
const NEW_CROSS = 36e6, OLD_CROSS = 229e6;
const Intro: React.FC = () => <>
  <Text x={960} y={210} size={40} at={at('in1', 0)}>from the video about Python code:</Text>
  <Text x={960} y={280} size={36} color={C.dim} at={at('in1', 1)}>same model, same mix of text…</Text>
  <Text x={960} y={340} size={40} weight={700} color={C.ink} at={at('in1', 2)}>…copying started at very different times</Text>
  <TokenAxis y={560} at={at('in2', 0)} marks={[{v: NEW_CROSS, label: 'new runs: 36M', color: C.ink, at: at('in2', 1)},
    {v: OLD_CROSS, label: 'cloud run: 229M', color: '#7A7A7A', at: at('in2', 3)}]}/>
  <Text x={960} y={760} size={34} color={C.dim} at={at('in3', 0)}>what was different?</Text>
  <Box x={960} y={860} w={640} h={100} title="the way it was trained" size={40} at={at('in3', 1)} hot={[at('in3', 1) + 0.4]}/>
  <Pointer moves={[{at: at('in2', 0), x: tx(NEW_CROSS), y: 560, ring: 40}, {at: at('in2', 2), x: tx(OLD_CROSS), y: 560, ring: 40},
    {at: at('in3', 0), hide: true}]}/>
</>;

// ---------- 2 · what training means ----------
const DIGITS = (() => { const g = rng(7); return Array.from({length: 48}, () => (g() * 0.4).toFixed(2)); })();
const Weights: React.FC = () => <>
  <Text x={960} y={210} size={44} weight={700} at={at('tr1', 0)}>what is training?</Text>
  <Tag x={1700} y={210} at={at('tr2', 0)}/>
  {DIGITS.map((d, i) => <Text key={i} x={560 + (i % 8) * 110} y={340 + Math.floor(i / 8) * 64} size={30} mono at={at('tr2', 0) + i * 0.02}
    color={C.dim} label={`w${i}`}>{d}</Text>)}
  <Text x={960} y={760} size={40} at={at('tr2', 1)}>ours: <b>24,000,000</b> weights</Text>
  <Text x={960} y={830} size={34} color={C.dim} at={at('tr2', 2)}>at the start: random</Text>
  <Text x={960} y={890} size={34} color={C.bad} at={at('tr2', 3)}>so its guesses are terrible</Text>
</>;
const Downhill: React.FC = () => {
  const now = useTime();
  const p = interpolate(now, [at('tr4', 3), done('tr4', 3) + 0.4, at('tr5', 0), done('tr5', 0) + 1.5], [0, 0.05, 0.05, 1],
    {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  return <>
    <Landscape at={at('tr3', 2)}/>
    <svg style={{position: 'absolute', left: 0, top: 0}} width={1920} height={1080}>
      <Trace pts={SGD} p={Math.max(p, now >= at('tr4', 1) ? 0.0001 : 0)} color={C.bad}/>
    </svg>
    <Text x={1500} y={240} size={38} align="center" at={at('tr3', 0)}>the <b>loss</b>: how bad the guesses are</Text>
    <Text x={1500} y={300} size={32} color={C.good} at={at('tr3', 1)}>lower is better</Text>
    <Text x={1500} y={380} size={30} color={C.dim} at={at('tr3', 3)}>darker = lower loss</Text>
    <Text x={1500} y={430} size={30} color={C.ink} at={at('tr3', 4)}>goal: the ★</Text>
    <Text x={1500} y={540} size={34} weight={700} at={at('tr4', 0)}>one simple step, repeated:</Text>
    <Text x={1500} y={600} size={30} at={at('tr4', 1)}>1. show it a batch of text</Text>
    <Text x={1500} y={650} size={30} at={at('tr4', 2)}>2. find which way is downhill</Text>
    <Text x={1500} y={700} size={30} at={at('tr4', 3)}>3. take a small step</Text>
    <Text x={1500} y={790} size={30} color={C.dim} at={at('tr5', 0)}>…many thousands of times</Text>
    <Tag x={1500} y={860} at={at('tr5', 1)}/>
    <Text x={1500} y={910} size={28} color={C.dim} at={at('tr5', 2)}>real: 24 million directions, not 2</Text>
    <Pointer moves={[{at: at('tr3', 4), x: lx(MIN[0]), y: ly(MIN[1]), ring: 40}, {at: at('tr4', 0), hide: true},
      {at: at('tr4', 2), x: lx(SGD[0][0]) + 40, y: ly(SGD[0][1]) + 30, ring: 40}, {at: at('tr4', 3), hide: true}]}/>
  </>;
};

// ---------- 3 · ordinary training ----------
const Ordinary: React.FC = () => {
  const now = useTime();
  const k = Math.round(interpolate(now, [at('or3', 1), done('or3', 2) + 0.8], [0, STEPS_LOCAL], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'}));
  const nDots = Math.min(40, Math.ceil((k / STEPS_LOCAL) * 40));
  return <>
    <Box x={960} y={230} w={680} h={100} title="one machine" size={44} at={at('or1', 0)}/>
    <Box x={560} y={400} w={420} h={100} title="one graphics card" size={34} at={at('or2', 0)}/>
    <Box x={1360} y={400} w={500} h={100} title="batch: ~16,000 tokens" sub="per step" size={32} at={at('or2', 1)}/>
    <Text x={960} y={540} size={34} at={at('or3', 0)}>360M tokens of text →</Text>
    <Text x={960} y={610} size={52} weight={700} color={C.ink} at={at('or3', 1)} label="steps">{`${fmt(k)} steps`}</Text>
    <svg style={{position: 'absolute', left: 0, top: 0, opacity: ramp(now, at('or3', 2), 0.4)}} width={1920} height={1080}>
      {Array.from({length: nDots}, (_, i) => <g key={i}>
        <circle cx={240 + i * 37} cy={740} r={9} fill={C.ink}/>
        {i > 0 && <line x1={240 + (i - 1) * 37 + 9} y1={740} x2={240 + i * 37 - 9} y2={740} stroke={C.ink} strokeWidth={3}/>}
      </g>)}
    </svg>
    <Text x={960} y={800} size={30} color={C.dim} at={at('or3', 2)}>one after another</Text>
    <Text x={960} y={870} size={34} at={at('or4', 0)}>each step starts where the previous one ended</Text>
    <Text x={960} y={930} size={34} weight={700} color={C.ink} at={at('or4', 1)}>every step builds on all the steps before it</Text>
  </>;
};

// ---------- 4 · why the cloud run was different ----------
const mx = (i: number) => 330 + i * 180;
const WhyCloud: React.FC = () => {
  const now = useTime();
  const flash = now >= at('wy3', 1) && now < at('wy4', 0) ? 0.5 + 0.5 * Math.sin(now * 8) : 0;
  return <>
    <Text x={960} y={210} size={40} weight={700} at={at('wy1', 0)}>our earlier cloud run</Text>
    <Text x={960} y={270} size={32} color={C.dim} at={at('wy1', 1)}>trained with the computers we had</Text>
    {Array.from({length: 8}, (_, i) => <Box key={i} x={mx(i)} y={420} w={150} h={110} size={28} title={`machine ${i + 1}`}
      sub="CPU only" at={at('wy2', 0) + i * 0.1} hot={i === 0 ? [at('wy2', 1)] : []}/>)}
    <Text x={960} y={530} size={32} color={C.bad} at={at('wy2', 2)}>no graphics cards</Text>
    <svg style={{position: 'absolute', left: 0, top: 0, opacity: ramp(now, at('wy3', 0), 0.4) * (1 - ramp(now, at('wy4', 0), 0.4))}} width={1920} height={1080}>
      {Array.from({length: 7}, (_, i) => <path key={i} d={`M ${mx(i)} 480 Q ${(mx(i) + mx(i + 1)) / 2} 600 ${mx(i + 1)} 480`}
        fill="none" stroke={C.ink} strokeWidth={3 + 3 * flash} opacity={0.5 + 0.5 * flash}/>)}
    </svg>
    <Text x={960} y={650} size={34} at={at('wy3', 0)}>usual way: share results after <b>every step</b></Text>
    <Text x={960} y={710} size={30} color={C.dim} at={at('wy3', 2)}>slow network links…</Text>
    <Text x={960} y={760} size={34} weight={700} color={C.bad} at={at('wy3', 3)}>…mostly waiting</Text>
    <Box x={960} y={860} w={820} h={110} title="DiLoCo" sub="distributed low-communication training" size={40} color={C.ink} at={at('wy4', 0)}
      hot={[at('wy4', 3), at('wy4', 4)]}/>
    <Text x={1580} y={860} size={30} color={C.ink} at={at('wy4', 2)} label="built">built for slow links</Text>
    <Pointer moves={[{at: at('wy4', 1), x: 960, y: 885, sweep: 600}, {at: at('wy4', 2), hide: true}]}/>
  </>;
};

// ---------- 5 · how DiLoCo works ----------
const WCOL = [C.blue, C.good, C.bad, C.ink, '#6A4C93', '#00838F', '#AD1457', '#5D4037'];
const HowDiLoCo: React.FC = () => {
  const now = useTime();
  const r0 = ROUNDS[0];
  const pw = ramp(now, at('hw3', 1), 2.4);
  const back = ramp(now, at('hw5', 1), 0.8);
  const avgP = ramp(now, at('hw6', 0), 1.0);
  const later = interpolate(now, [at('hw7', 0), done('hw7', 1) + 1.5], [0, 5], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  const sharedPts: [number, number][] = [ROUNDS[0].shared, ...ROUNDS.map(r => r.next)];
  const nShared = avgP >= 1 ? 1 + Math.floor(later) : 0;
  const cur = sharedPts[Math.min(sharedPts.length - 1, nShared)];
  return <>
    <Landscape at={at('hw1', 0)}/>
    <Tag x={LX + LW / 2 - 90} y={LY - LH / 2 - 30} at={at('hw1', 0)}/>
    <svg style={{position: 'absolute', left: 0, top: 0}} width={1920} height={1080}>
      {/* round 1: eight workers */}
      {now < at('hw7', 0) + 0.5 && r0.paths.map((p, w) => <Trace key={w} pts={p} p={pw} color={WCOL[w]} width={3}
        opacity={(1 - 0.6 * back) * ramp(now, at('hw3', 0), 0.3)}/>)}
      {now >= at('hw2', 1) && now < at('hw3', 0) + 0.3 && r0.paths.map((_, w) => <circle key={w} cx={lx(r0.shared[0]) + 18 * Math.cos(w * 0.785)}
        cy={ly(r0.shared[1]) + 18 * Math.sin(w * 0.785)} r={8} fill={WCOL[w]} opacity={ramp(now, at('hw2', 1) + w * 0.08, 0.3)}/>)}
      {back > 0 && now < at('hw7', 0) + 0.5 && r0.paths.map((p, w) => <line key={w} x1={lx(r0.shared[0])} y1={ly(r0.shared[1])}
        x2={lx(p[6][0])} y2={ly(p[6][1])} stroke={WCOL[w]} strokeWidth={2} strokeDasharray="6 6" opacity={back}/>)}
      {avgP > 0 && <path d={pathD(sharedPts.slice(0, Math.max(2, nShared + 1)))} fill="none" stroke={C.fg} strokeWidth={6}
        strokeLinejoin="round" pathLength={1} strokeDasharray="1" strokeDashoffset={nShared <= 1 ? 1 - avgP : 0}/>}
      <circle cx={lx(cur[0])} cy={ly(cur[1])} r={14} fill={C.fg} stroke={C.accent} strokeWidth={5} opacity={ramp(now, at('hw2', 0), 0.4)}/>
    </svg>
    <Text x={1530} y={220} size={40} weight={700} at={at('hw1', 0)}>DiLoCo, round by round</Text>
    <Text x={1530} y={300} size={30} at={at('hw2', 0)} label="h1">● shared model (black)</Text>
    <Text x={1530} y={350} size={30} at={at('hw2', 1)} label="h2">8 workers get a copy</Text>
    <Text x={1530} y={420} size={30} at={at('hw3', 0)} label="h3">each trains on its own text:</Text>
    <Text x={1530} y={465} size={30} color={C.ink} at={at('hw3', 1)} label="h4">50 ordinary steps</Text>
    <Text x={1530} y={510} size={30} color={C.dim} at={at('hw3', 2)} label="h5">no talking</Text>
    <Text x={1530} y={575} size={30} color={C.dim} at={at('hw4', 1)} label="h6">the copies drift apart</Text>
    <Text x={1530} y={640} size={30} at={at('hw5', 1)} label="h7">each sends back its move</Text>
    <Text x={1530} y={705} size={30} weight={700} at={at('hw6', 0)} label="h8">average the 8 moves → one move</Text>
    <Text x={1530} y={760} size={28} color={C.dim} at={at('hw6', 2)} label="h9">+ momentum (a rolling ball)</Text>
    <Text x={1530} y={840} size={30} color={C.ink} at={at('hw7', 0)} label="h10">then the next round…</Text>
    <Text x={1530} y={890} size={28} color={C.dim} at={at('hw7', 1)} label="h11">(paths drawn with 6 steps, not 50)</Text>
    <Pointer moves={[{at: at('hw4', 0), x: lx(r0.paths[0][6][0]), y: ly(r0.paths[0][6][1]), ring: 30},
      {at: at('hw5', 0), x: lx(r0.shared[0]), y: ly(r0.shared[1]), ring: 40},
      {at: at('hw6', 1), x: lx(r0.next[0]), y: ly(r0.next[1]), ring: 34},
      {at: at('hw6', 3), x: lx(r0.next[0]), y: ly(r0.next[1]), ring: 50}, {at: at('hw6', 4), hide: true}]}/>
  </>;
};

// ---------- 6 · counting ----------
const Count: React.FC = () => <>
  <Text x={960} y={200} size={44} weight={700} at={at('ct1', 0)}>let's count</Text>
  <Text x={420} y={320} size={44} at={at('ct1', 1)}>8 workers</Text>
  <Text x={700} y={320} size={44} at={at('ct1', 2)}>× 50 steps</Text>
  <Text x={1060} y={320} size={44} at={at('ct1', 3)}>× 16,384 tokens</Text>
  <Text x={1480} y={320} size={44} weight={700} color={C.ink} at={at('ct1', 4)}>{`= ${fmt(DL.tokens_per_round)}`}</Text>
  <Text x={1480} y={375} size={28} color={C.dim} at={at('ct1', 4)}>tokens per round</Text>
  <Text x={720} y={460} size={40} at={at('ct2', 0)}>55 rounds</Text>
  <Text x={1110} y={460} size={40} at={at('ct2', 1)}>{`= ${M(DL.rounds * DL.tokens_per_round)} tokens`}</Text>
  <Text x={1500} y={460} size={40} color={C.ink} at={at('ct2', 2)}>= ordinary</Text>
  <Bars x={960} y={690} w={1300} h={330} max={STEPS_LOCAL} format={fmt} label="steps bars" at={at('ct3', 0)} data={[
    {label: 'ordinary: steps in a row', value: STEPS_LOCAL, at: at('ct3', 1), color: C.ink},
    {label: 'each DiLoCo worker', value: STEPS_WORKER, at: at('ct4', 1), color: C.blue},
    {label: 'shared-model updates', value: DL.rounds, at: at('ct5', 0), color: C.bad}]}/>
  <Pointer moves={[{at: at('ct4', 0), x: 960, y: 830, ring: 60}, {at: at('ct4', 1), hide: true}]}/>
</>;

// ---------- 7 · compared ----------
const LCX = 500, RCX = 1380, CCY = 560, CCW = 720, CCH = 460;
const Compare: React.FC = () => {
  const lossL = LOCAL.tokens.map((t, i) => [t, LOCAL.loss.cosmopedia[i]] as [number, number]).slice(1);
  const lossD = T2.tokens.map((t, i) => [t, T2.loss.cosmopedia[i]] as [number, number]).slice(1);
  const PL = chartXY(LCX, CCY, CCW, CCH, [0, 360e6], [2.5, 6]);
  const PR = chartXY(RCX, CCY, CCW, CCH, [0, 360e6], [-0.1, 1.6]);
  return <>
    <Text x={960} y={190} size={40} weight={700} at={at('cm1', 0)}>how did they compare?</Text>
    <LineChart x={LCX} y={CCY} w={CCW} h={CCH} xr={[0, 360e6]} yr={[2.5, 6]} at={at('cm1', 1)} label="loss chart"
      xticks={[0, 180e6, 360e6]} fx={M} yticks={[3, 4, 5, 6]} ylabel="loss on textbook-style text (lower is better)"
      series={[{points: lossL, color: C.ink, at: at('cm1', 2), dur: 2}, {points: lossD, color: '#8A8A8A', at: at('cm1', 2), dur: 2}]}
      marks={[{x: LOCAL.tokens[1], y: LOCAL.loss.cosmopedia[1], at: at('cm2', 2), color: C.ink, text: '3.9', dx: -30, dy: 50},
        {x: T2.tokens[1], y: T2.loss.cosmopedia[1], at: at('cm2', 3), color: '#7A7A7A', text: '5.5'},
        {x: LOCAL.tokens[LOCAL.tokens.length - 1], y: LOCAL.loss.cosmopedia[LOCAL.tokens.length - 1], at: at('cm3', 1), color: C.ink, text: '3.0', dx: -30, dy: 50},
        {x: T2.tokens[T2.tokens.length - 1], y: T2.loss.cosmopedia[T2.tokens.length - 1], at: at('cm3', 2), color: '#7A7A7A', text: '3.25', dx: -70, dy: -24}]}/>
    <Text x={LCX} y={890} size={30} at={at('cm3', 3)}>ordinary training ahead the whole way</Text>
    <LineChart x={RCX} y={CCY} w={CCW} h={CCH} xr={[0, 360e6]} yr={[-0.1, 1.6]} at={at('cm4', 0)} label="copy chart"
      xticks={[0, 180e6, 360e6]} fx={M} yticks={[0, 0.5, 1, 1.5]} fy={v => v.toFixed(1)} ylabel="copying score"
      hline={{y: 0.3, at: at('cm4', 0)}}
      series={[{points: LOCAL.tokens.map((t, i) => [t, LOCAL.order_gain.prose[i]] as [number, number]), color: C.ink, at: at('cm4', 1), dur: 1.5},
        {points: T2.tokens.map((t, i) => [t, T2.order_gain.prose[i]] as [number, number]), color: '#8A8A8A', at: at('cm4', 2), dur: 2}]}/>
    <Text x={720} y={260} size={30} color={C.ink} at={at('cm1', 2)} label="leg o">— ordinary (one GPU)</Text>
    <Text x={1240} y={260} size={30} color={'#7A7A7A'} at={at('cm1', 2)} label="leg d">— DiLoCo (8 CPU machines)</Text>
    <Pointer moves={[{at: at('cm2', 0), x: PL(30e6, 4.7)[0], y: PL(30e6, 4.7)[1], ring: 60},
      {at: at('cm2', 1), x: PL(LOCAL.tokens[1], LOCAL.loss.cosmopedia[1])[0], y: PL(LOCAL.tokens[1], LOCAL.loss.cosmopedia[1])[1], ring: 40},
      {at: at('cm2', 2), hide: true}, {at: at('cm3', 0), x: PL(350e6, 3.1)[0], y: PL(350e6, 3.1)[1], ring: 60}, {at: at('cm3', 1), hide: true},
      {at: at('cm4', 3), x: PR(130e6, 0.06)[0], y: PR(130e6, 0.06)[1], ring: 40}, {at: ends('cm4') + 0.3, hide: true}]}/>
  </>;
};

// ---------- 8 · likely reason ----------
const Reason: React.FC = () => {
  const now = useTime();
  const chain = ramp(now, at('re2', 0), 2.5);
  const fans = ramp(now, at('re3', 0), 2.5);
  const g = rng(3);
  const angles = Array.from({length: 12}, () => Array.from({length: 8}, () => g() * 0.9));
  return <>
    <Text x={960} y={190} size={40} weight={700} at={at('re1', 0)}>why so much slower?</Text>
    <Text x={960} y={250} size={30} color={C.dim} at={at('re1', 1)}>a likely reason</Text>
    <Text x={1380} y={250} size={28} color={C.bad} at={at('re1', 2)}>(not yet tested)</Text>
    <Tag x={1720} y={190} at={at('re2', 0)}/>
    <Text x={200} y={360} size={32} align="left" at={at('re2', 0)} label="chain t">ordinary training: each step builds on the last</Text>
    <svg style={{position: 'absolute', left: 0, top: 0}} width={1920} height={1080}>
      {Array.from({length: Math.round(chain * 60)}, (_, i) => {
        const x0 = 200 + i * 25, y0 = 450 + 12 * Math.sin(i * 0.4);
        const x1 = x0 + 25, y1 = 450 + 12 * Math.sin((i + 1) * 0.4);
        return <g key={i}><line x1={x0} y1={y0} x2={x1} y2={y1} stroke={C.ink} strokeWidth={3}/><circle cx={x1} cy={y1} r={4} fill={C.ink}/></g>;
      })}
      {Array.from({length: Math.round(fans * 12)}, (_, i) => {
        const x0 = 200 + i * 125, y0 = 680;
        return <g key={i}>
          {angles[i].map((a, w) => <line key={w} x1={x0} y1={y0} x2={x0 + 70 * Math.cos(a)} y2={y0 + 70 * Math.sin(a)}
            stroke={WCOL[w]} strokeWidth={2} opacity={0.75}/>)}
          <line x1={x0} y1={y0} x2={x0 + 70 * angles[i].reduce((s, a) => s + Math.cos(a), 0) / 8} y2={y0}
            stroke={C.fg} strokeWidth={6} opacity={ramp(now, at('re3', 1), 0.5)}/>
        </g>;
      })}
    </svg>
    <Text x={200} y={580} size={32} align="left" at={at('re3', 0)} label="fan t">DiLoCo: 8 workers × 50 steps, then averaged</Text>
    <Text x={200} y={790} size={30} align="left" color={C.dim} at={at('re3', 2)} label="fan e">≈ one careful step in an averaged direction</Text>
    <Text x={1100} y={790} size={30} align="left" color={C.bad} at={at('re3', 3)} label="fan n">not 8× as many steps</Text>
    <Text x={960} y={870} size={34} at={at('re4', 0)} label="fewer">far fewer steps in a row:</Text>
    <Text x={680} y={930} size={38} weight={700} color={C.blue} at={at('re4', 1)} label="dl n">{`DiLoCo: ${fmt(STEPS_WORKER)} per worker`}</Text>
    <Text x={1260} y={930} size={38} weight={700} color={C.ink} at={at('re4', 2)} label="or n">{`ordinary: ${fmt(STEPS_LOCAL)}`}</Text>
    <Pointer moves={[{at: at('re2', 1), x: 900, y: 450, sweep: 1300}, {at: at('re3', 0), hide: true},
      {at: at('re4', 1), x: 680, y: 930, ring: 50}, {at: at('re4', 2), x: 1260, y: 930, ring: 50}, {at: ends('re4') + 0.3, hide: true}]}/>
  </>;
};

// ---------- 9 · caveat ----------
const Caveat: React.FC = () => {
  const cards: {k: string; t: string; items: [string, number, string?][]}[] = [
    {k: 'cv2', t: '1 · training method', items: [['DiLoCo, 8 workers', at('cv2', 1)], ['ordinary, 1 machine', at('cv2', 2)]]},
    {k: 'cv3', t: '2 · step size', items: [['DiLoCo: steps…', at('cv3', 1)], ['…shrink over training', at('cv3', 2), C.dim],
      ['new runs: constant', at('cv3', 3)]]},
    {k: 'cv4', t: '3 · the text itself', items: [['same sources, same mix', at('cv4', 1)], ['prepared separately', at('cv4', 2)],
      ['seen in a different order', at('cv4', 3), C.dim]]},
  ];
  return <>
    <Text x={960} y={190} size={36} color={C.bad} at={at('cv1', 0)}>careful:</Text>
    <Text x={960} y={260} size={44} weight={700} at={at('cv1', 1)}>three things differed, not one</Text>
    {cards.map(({k, t, items}, i) => {
      const x = 380 + i * 580;
      return <React.Fragment key={k}>
        <Box x={x} y={400} w={520} h={110} title={t} size={38} at={at(k, 0)} color={C.ink}/>
        {items.map(([txt, a2, col], j) => <Text key={j} x={x} y={520 + j * 60} size={32} color={col ?? C.fg} at={a2} label={`${k}${j}`}>{txt}</Text>)}
      </React.Fragment>;
    })}
    <Text x={960} y={780} size={36} at={at('cv5', 0)}>we can't yet say how much each one mattered</Text>
    <Text x={960} y={850} size={32} color={C.dim} at={at('cv5', 1)}>separating them takes more runs,</Text>
    <Text x={960} y={900} size={32} color={C.ink} at={at('cv5', 2)}>each changing just one thing</Text>
  </>;
};

// ---------- 10 · lesson ----------
const Lesson: React.FC = () => <>
  <Text x={960} y={200} size={44} weight={700} at={at('le1', 0)}>a broader lesson</Text>
  <Text x={960} y={260} size={30} color={C.dim} at={at('le1', 1)}>for studying how abilities appear in training</Text>
  <Text x={960} y={360} size={36} at={at('le2', 0)}>“a model learns to copy after N tokens”?</Text>
  <TokenAxis y={570} at={at('le3', 0)} marks={[{v: NEW_CROSS, label: 'one setup: 36M', color: C.ink, at: at('le3', 1)},
    {v: OLD_CROSS, label: 'another: 229M', color: '#7A7A7A', at: at('le3', 2)}]}/>
  <Text x={960} y={780} size={40} weight={700} color={C.ink} at={at('le4', 0)}>when a skill appears depends on how the model is trained</Text>
  <Text x={960} y={850} size={34} color={C.dim} at={at('le4', 1)}>not only on the model and its data</Text>
</>;

// ---------- 11 · summary ----------
const Summary: React.FC = () => {
  const pts: [string, number][] = [
    ['Training: many small steps downhill on the loss.', at('sm1', 1)],
    [`Ordinary training: about ${fmt(STEPS_LOCAL)} steps in a row.`, at('sm2', 0)],
    ['DiLoCo: train separately, average the moves every 50 steps.', at('sm3', 0)],
    ['Here, ordinary training started copying about 6× sooner.', at('sm4', 0)],
    ['Three things differed at once: the cause is still open.', at('sm5', 0)],
  ];
  return <>
    <Text x={960} y={200} size={44} weight={700} at={at('sm1', 0)}>To sum up</Text>
    {pts.map(([s, a], i) => <Text key={i} x={200} y={330 + i * 110} size={40} align="left" at={a} label={`s${i}`}
      hot={i === 1 ? [at('sm2', 1)] : i === 2 ? [at('sm3', 1), at('sm3', 2)] : i === 3 ? [at('sm4', 1)] : i === 4 ? [at('sm5', 1)] : []}>{s}</Text>)}
  </>;
};

export const Scenes: React.FC = () => <>
  <Section id="in1"><Intro/></Section>
  <Section id="tr1"><Switch parts={[[0, <Weights/>], [at('tr3', 0), <Downhill/>]]}/></Section>
  <Section id="or1"><Ordinary/></Section>
  <Section id="wy1"><WhyCloud/></Section>
  <Section id="hw1"><HowDiLoCo/></Section>
  <Section id="ct1"><Count/></Section>
  <Section id="cm1"><Compare/></Section>
  <Section id="re1"><Reason/></Section>
  <Section id="cv1"><Caveat/></Section>
  <Section id="le1"><Lesson/></Section>
  <Section id="sm1"><Summary/></Section>
</>;
