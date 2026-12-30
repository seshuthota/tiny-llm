import React from 'react';
import {interpolate} from 'remotion';
import {Arrow, Bars, Box, C, Code, Formula, Pointer, Section, Text, at, done, ends, ramp, useTime} from './kit';
import {LineChart, Series, Stack, Switch, Tag, Tok, chartXY, pct, rowLayout} from './common';
import D from './data.json';

// Numbers: data.json = scripts/videos/data/extension.json (runs/local-24m-*, results/extension, Track 2 run).
type Run = {arm: string; curves: {tokens: number[]; order_gain: Record<string, number[]>; random_induction: number[]};
  'tokens_to_0.3': number; final_prose_order_gain: number; top_heads: string[]; removed: Record<string, number>;
  random3_removed: Record<string, number>; copy_top1_S32: number};
const R = D.runs as unknown as Record<string, Run>;
const ORDER = ['local-24m-py20-s42', 'local-24m-py20-s43', 'local-24m-py0-s42', 'local-24m-py0-s43'];
const NAME: Record<string, string> = {
  'local-24m-py20-s42': 'with Python, run 1', 'local-24m-py20-s43': 'with Python, run 2',
  'local-24m-py0-s42': 'no Python, run 1', 'local-24m-py0-s43': 'no Python, run 2'};
const COL = (r: string) => (R[r].arm === 'py20' ? C.blue : C.good);
const M = (v: number) => `${Math.round(v / 1e6)}M`;

// ---------- 1 · the question ----------
const Question: React.FC = () => <>
  <Box x={960} y={260} w={640} h={110} title="induction heads" sub="copy from earlier in the text" size={40} at={at('in1', 0)} hot={[at('in1', 2)]}/>
  <Text x={960} y={370} size={36} color={C.dim} at={at('in1', 1)}>A B … A  →  B</Text>
  <Box x={560} y={520} w={520} h={120} title="our 24M model" sub="copies well" size={38} at={at('in2', 0)} hot={[at('in2', 1)]}/>
  <Box x={1360} y={520} w={520} h={120} title="small story models" sub="copy far less" size={38} at={at('in2', 2)}/>
  <Text x={960} y={650} size={32} color={C.dim} at={at('in3', 0)}>the 24M model's training text:</Text>
  <Box x={460} y={760} w={400} h={100} title="textbook-style" sub="45%" size={34} at={at('in3', 1)}/>
  <Box x={960} y={760} w={400} h={100} title="web pages" sub="35%" size={34} at={at('in3', 2)}/>
  <Box x={1460} y={760} w={400} h={100} title="Python code" sub="20%" size={34} at={at('in3', 3)} hot={[at('in3', 4) + 0.2]}/>
  <Text x={960} y={890} size={44} weight={700} color={C.ink} at={at('in3', 5)}>was it the code?</Text>
</>;

// ---------- 2 · why code ----------
const CODE = `total = 0
for price in items:
    total = total + price
return total`;
const Why: React.FC = () => <>
  <Text x={960} y={210} size={44} weight={700} at={at('wh1', 0)}>why code seemed likely</Text>
  <Code x={700} y={500} w={760} code={CODE} size={40} at={at('wh2', 0)}
    marks={[{line: 1, at: at('wh3', 1), out: at('wh3', 2)}, {line: 3, at: at('wh3', 1), out: at('wh3', 2)}, {line: 4, at: at('wh3', 1), out: at('wh3', 2)},
      {line: 2, at: at('wh3', 2), out: at('wh4', 0)}, {line: 3, at: at('wh3', 2), out: at('wh4', 0)}]}/>
  <Text x={700} y={720} size={30} color={C.dim} at={at('wh2', 1)}>adds up a list of prices (written for this video)</Text>
  <Text x={1420} y={420} size={36} align="left" at={at('wh3', 0)} label="same names">the same names return:</Text>
  <Text x={1420} y={490} size={36} align="left" color={C.ink} at={at('wh3', 1)} label="total4"><b>total</b> × 4</Text>
  <Text x={1420} y={550} size={36} align="left" color={C.ink} at={at('wh3', 2)} label="price2"><b>price</b> × 2</Text>
  <Text x={960} y={840} size={38} at={at('wh4', 0)}>predicting code means copying names exactly</Text>
  <Text x={960} y={910} size={38} weight={700} color={C.ink} at={at('wh4', 2)}>so: lots of practice at copying?</Text>
  <Pointer moves={[{at: at('wh4', 1), x: 520, y: 440, sweep: 340}, {at: at('wh4', 2), hide: true}]}/>
</>;

// ---------- 3 · fair test ----------
const Fair: React.FC = () => {
  const checks = [['same model size', 1], ['same training method', 2], ['same amount of text: 360M tokens', 3]] as const;
  return <>
    <Text x={960} y={200} size={40} at={at('fa1', 0)}>a fair test</Text>
    <Text x={800} y={260} size={32} color={C.dim} at={at('fa1', 1)}>two groups of models,</Text>
    <Text x={1130} y={260} size={32} weight={700} color={C.ink} at={at('fa1', 2)}>one difference</Text>
    <Box x={300} y={380} w={300} h={90} title="Group A" size={38} at={at('fa2', 0)}/>
    <Stack x={1060} y={380} w={1000} h={70} at={at('fa2', 1)} parts={[{v: 0.8, color: C.dim, label: 'prose 80%'}, {v: 0.2, color: C.blue, label: 'Python 20%'}]}/>
    <Box x={300} y={510} w={300} h={90} title="Group B" size={38} at={at('fa3', 0)}/>
    <Stack x={1060} y={510} w={1000} h={70} at={at('fa3', 1)} parts={[{v: 1, color: C.dim, label: 'prose 100%'}]}/>
    <Text x={1060} y={580} size={30} color={C.good} at={at('fa3', 2)}>no Python at all</Text>
    <Text x={300} y={660} size={32} align="left" at={at('fa4', 0)} label="else">everything else the same:</Text>
    {checks.map(([s, k], i) => <Text key={s} x={300} y={720 + i * 52} size={32} align="left" at={at('fa4', k)} label={s}>✓ {s}</Text>)}
    {ORDER.map((r, i) => <Box key={r} x={1150 + (i % 2) * 340} y={720 + Math.floor(i / 2) * 110} w={310} h={90} size={28}
      title={NAME[r]} color={COL(r)} at={i % 2 === 0 ? at('fa5', 0) : at('fa5', 1)} hot={[at('fa5', 2) + 0.2]}/>)}
    <Text x={1320} y={930} size={28} color={C.dim} at={at('fa5', 3)}>two runs each: how much is just chance?</Text>
    <Pointer moves={[{at: at('fa2', 2), x: 1460, y: 380, ring: 70}, {at: at('fa3', 0), hide: true}]}/>
  </>;
};

// ---------- 4 · rules ----------
const Rules: React.FC = () => <>
  <Text x={960} y={200} size={40} weight={700} at={at('ru1', 0)}>before any run finished…</Text>
  <Text x={960} y={260} size={32} color={C.dim} at={at('ru1', 1)}>we wrote down what would count as a yes</Text>
  <Text x={960} y={310} size={28} color={C.dim} at={at('ru1', 2)}>(no moving the goalposts later)</Text>
  <Box x={960} y={470} w={1500} h={150} at={at('ru2', 0)} size={36} title="Rule 1 · faster" hot={[at('ru2', 1)]}
    sub={<span>Python arm reaches the copying threshold ≥ 30M tokens sooner, in both runs</span>}/>
  <Box x={960} y={680} w={1500} h={150} at={at('ru3', 0)} size={36} title="Rule 2 · stronger" hot={[at('ru3', 1)]}
    sub={<span>gap between the two groups &gt; gap between two runs of the same group</span>}/>
  <Text x={960} y={870} size={40} weight={700} color={C.bad} at={at('ru4', 0)}>neither met → the answer is no</Text>
  <Pointer moves={[{at: at('ru2', 2), x: 960, y: 515, sweep: 900}, {at: at('ru2', 3), x: 1500, y: 515, ring: 60},
    {at: at('ru3', 2), x: 760, y: 725, sweep: 500}, {at: at('ru3', 3), x: 1200, y: 725, sweep: 520}, {at: at('ru4', 0), hide: true}]}/>
</>;

// ---------- 5 · measuring copying ----------
const PASS = ['the', 'dog', 'ran', 'to', 'the', 'park'];
const SHUF = ['park', 'the', 'to', 'ran', 'dog', 'the'];
const Measure: React.FC = () => {
  const L = rowLayout([...PASS, ...PASS], 1080, 30, 8);
  const half = (i: number) => i >= 6;
  return <>
    <Text x={960} y={200} size={40} weight={700} at={at('me1', 0)}>measuring copying in ordinary prose</Text>
    <Text x={960} y={255} size={30} color={C.dim} at={at('me1', 1)}>a simple trick</Text>
    <Tag x={1760} y={200} at={at('me2', 0)}/>
    <Text x={80} y={400} size={30} align="left" at={at('me2', 0)} label="real">real passage</Text>
    {[...PASS, ...PASS].map((t, i) => <Tok key={`r${i}`} x={L.xs[i]} y={400} w={L.ws[i]} t={t} size={30}
      at={half(i) ? at('me2', 1) + (i - 6) * 0.08 : at('me2', 0) + i * 0.08} hot={half(i) ? [at('me2', 2) + 0.2] : []}/>)}
    <Text x={80} y={560} size={30} align="left" at={at('me3', 0)} label="shuf">shuffled first</Text>
    {[...SHUF, ...PASS].map((t, i) => <Tok key={`s${i}`} x={L.xs[i]} y={560} w={L.ws[i]} t={t} size={30}
      at={at('me3', 0) + i * 0.08} hot={half(i) ? [at('me3', 1) + 0.2] : []}/>)}
    <Text x={(L.xs[6] + L.xs[11]) / 2} y={640} size={28} color={C.ink} at={at('me2', 2)}>measured: the second half</Text>
    <Formula x={960} y={740} size={46} at={at('me4', 0)} hot={[at('me4', 1)]}
      tex={'\\text{copying score} = \\text{loss}_{\\,\\text{after shuffled}} - \\text{loss}_{\\,\\text{after real}}'}/>
    <Text x={960} y={820} size={30} color={C.dim} at={at('me5', 0)}>same words either way: only the order differs</Text>
    <Text x={960} y={870} size={30} color={C.dim} at={at('me5', 3)}>unit: nats (how much less surprised)</Text>
    <Text x={960} y={930} size={36} weight={700} color={C.ink} at={at('me6', 0)}>started copying = score above 0.3</Text>
    <Pointer moves={[{at: at('me4', 2), x: 1250, y: 740, sweep: 700}, {at: at('me5', 1), x: 960, y: 820, sweep: 700},
      {at: at('me5', 2), x: (L.xs[0] + L.xs[11]) / 2, y: 440, sweep: L.xs[11] - L.xs[0]},
      {at: at('me5', 4), x: 960, y: 870, sweep: 560}, {at: at('me6', 0), hide: true}]}/>
  </>;
};

// ---------- 6 · the race (and 11 · surprise) ----------
const CX = 740, CY = 560, CW = 1060, CH = 520;
const XR: [number, number] = [0, 360e6], YR: [number, number] = [-0.1, 1.6];
const P = chartXY(CX, CY, CW, CH, XR, YR);
function clip(xs: number[], ys: number[], upto: number): [number, number][] {
  const out: [number, number][] = [];
  for (let i = 0; i < xs.length; i++) {
    if (xs[i] <= upto) out.push([xs[i], ys[i]]);
    else { if (i > 0) { const f = (upto - xs[i - 1]) / (xs[i] - xs[i - 1]); out.push([upto, ys[i - 1] + f * (ys[i] - ys[i - 1])]); } break; }
  }
  return out;
}
const T2 = D.track2.curves;
const T2_CROSS = (() => { const g = T2.order_gain.prose; for (let i = 1; i < g.length; i++) if (g[i] >= 0.3) {
  const f = (0.3 - g[i - 1]) / (g[i] - g[i - 1]); return T2.tokens[i - 1] + f * (T2.tokens[i] - T2.tokens[i - 1]); } return 0; })();
const meanCross = ORDER.reduce((a, r) => a + R[r]['tokens_to_0.3'], 0) / 4;
const RaceChart: React.FC<{upto: number; start: number; dots?: number; track2?: number; t2dur?: number}> = ({upto, start, dots, track2, t2dur = 2}) => {
  const series: Series[] = ORDER.map(r => ({points: clip(R[r].curves.tokens, R[r].curves.order_gain.prose, upto),
    color: COL(r), at: R[r].arm === 'py20' ? at('ra1', 1) : at('ra1', 2), dur: 0.01, width: 5}));
  if (track2 !== undefined) series.push({points: T2.tokens.map((t, i) => [t, T2.order_gain.prose[i]] as [number, number]),
    color: '#9A9A9A', at: track2, dur: t2dur, width: 6});
  return <LineChart x={CX} y={CY} w={CW} h={CH} xr={XR} yr={YR} at={start} series={series} label="race chart"
    xticks={[0, 90e6, 180e6, 270e6, 360e6]} fx={M} yticks={[0, 0.5, 1, 1.5]} fy={v => v.toFixed(1)}
    xlabel="training tokens" ylabel="copying score (nats)" hline={{y: 0.3, at: start, label: 'threshold 0.3'}}
    marks={dots === undefined ? [] : ORDER.map((r, i) => ({x: R[r]['tokens_to_0.3'], y: 0.3, at: dots + i * 0.15, color: COL(r), r: 11}))}/>;
};
const Race: React.FC = () => {
  const now = useTime();
  const upto = interpolate(now, [at('ra2', 0), ends('ra2'), at('ra3', 0), done('ra3', 2)], [0, 30e6, 30e6, 360e6],
    {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  return <>
    <RaceChart upto={upto} start={at('ra1', 0)} dots={at('ra4', 0)}/>
    <Text x={1360} y={330} size={32} align="left" color={C.blue} at={at('ra1', 1)} label="leg1">with Python</Text>
    <Text x={1360} y={380} size={32} align="left" color={C.good} at={at('ra1', 2)} label="leg2">no Python</Text>
    <Text x={1360} y={560} size={30} align="left" w={500} at={at('ra4', 1)} label="cross">crossed at 35M–39M tokens</Text>
    <Text x={1360} y={650} size={30} align="left" w={500} color={C.ink} at={at('ra4', 2)} label="both">both groups</Text>
    <Pointer moves={[{at: at('ra2', 0), x: P(15e6, 0)[0], y: P(15e6, 0)[1], ring: 50},
      {at: at('ra3', 0), x: P(36e6, 0.3)[0], y: P(36e6, 0.3)[1], ring: 50}, {at: at('ra3', 1), x: P(60e6, 0.75)[0], y: P(60e6, 0.75)[1], ring: 60}, {at: at('ra3', 2), hide: true},
      {at: at('ra4', 1), x: P(37e6, 0.3)[0], y: P(37e6, 0.3)[1], ring: 45}, {at: ends('ra4'), hide: true}]}/>
  </>;
};

// ---------- 7 · verdict ----------
const V = D.verdict;
const NX0 = 360, NW = 1200, nx = (v: number) => NX0 + ((v + 10e6) / 50e6) * NW;
const Verdict1: React.FC = () => {
  const now = useTime();
  const d = V['py0_minus_py20_tokens_to_prose_order_gain_0.3'];
  return <>
    <Text x={960} y={200} size={44} weight={700} at={at('ve1', 0)}>rule 1: did Python start copying 30M tokens sooner?</Text>
    <svg style={{position: 'absolute', left: 0, top: 0, opacity: ramp(now, at('ve1', 0), 0.5)}} width={1920} height={1080}>
      <rect x={nx(30e6)} y={380} width={nx(40e6) - nx(30e6)} height={120} fill={C.accent} opacity={0.45 * ramp(now, at('ve2', 3), 0.5)}/>
      <line x1={nx(-10e6)} y1={500} x2={nx(40e6)} y2={500} stroke={C.fg} strokeWidth={3}/>
      {[-10, 0, 10, 20, 30, 40].map(v => <g key={v}><line x1={nx(v * 1e6)} y1={492} x2={nx(v * 1e6)} y2={508} stroke={C.fg} strokeWidth={3}/>
        <text x={nx(v * 1e6)} y={545} textAnchor="middle" fontSize={28} fill={C.dim} fontFamily={C.font}>{v}M</text></g>)}
    </svg>
    <Text x={960} y={600} size={30} color={C.dim} at={at('ve1', 0)}>how many tokens sooner the Python run started copying</Text>
    <Text x={nx(35e6)} y={350} size={30} color={C.ink} at={at('ve2', 3)}>needed: ≥ 30M</Text>
    <Text x={nx(d[0])} y={440} size={40} color={C.blue} at={at('ve2', 0)} label="pair1">●</Text>
    <Text x={nx(d[0]) - 40} y={380} size={28} align="center" color={C.blue} at={at('ve2', 1)} label="pair1 l">pair 1: 1.3M slower</Text>
    <Text x={nx(d[1])} y={440} size={40} color={C.blue} at={at('ve2', 2)} label="pair2">●</Text>
    <Text x={nx(d[1]) + 80} y={330} size={28} color={C.blue} at={at('ve2', 2)} label="pair2 l">pair 2: 3.7M sooner</Text>
    <Text x={960} y={760} size={52} weight={700} color={C.bad} at={at('ve2', 4)} hot={[at('ve2', 4) + 0.3]}>rule 1 fails</Text>
  </>;
};
const Verdict2: React.FC = () => {
  const fg = V.final_prose_order_gain;
  return <>
    <Text x={600} y={200} size={36} weight={700} at={at('ve3', 0)}>rule 2: final copying scores</Text>
    <Bars x={600} y={570} w={900} h={520} max={1.6} format={v => v.toFixed(2)} label="final bars" data={[
      {label: 'Python 1', value: fg.py20[0], color: C.blue, at: at('ve3', 0)}, {label: 'Python 2', value: fg.py20[1], color: C.blue, at: at('ve3', 0) + 0.2},
      {label: 'no Py 1', value: fg.py0[0], color: C.good, at: at('ve3', 0) + 0.4}, {label: 'no Py 2', value: fg.py0[1], color: C.good, at: at('ve3', 0) + 0.6}]}/>
    <Text x={600} y={880} size={32} color={C.dim} at={at('ve3', 1)}>nearly identical</Text>
    <Text x={1450} y={400} size={34} align="center" at={at('ve4', 0)} label="gap1">gap between groups: <b>{Math.abs(V.gap_py20_minus_py0).toFixed(2)}</b></Text>
    <Text x={1450} y={480} size={34} align="center" at={at('ve4', 1)} label="gap2">gap within a group: up to <b>{V.max_within_arm_spread.toFixed(2)}</b></Text>
    <Text x={1450} y={600} size={48} weight={700} color={C.bad} at={at('ve4', 2)}>rule 2 fails</Text>
    <Box x={1450} y={780} w={640} h={150} at={at('ve5', 0)} size={46} title="the answer is no" color={C.ink}
      sub="Python neither speeds up nor strengthens copying in prose" hot={[at('ve5', 1)]}/>
  </>;
};

// ---------- 8 · same machinery ----------
const range = (o: Record<string, number>) => { const v = Object.values(o); return [Math.min(...v), Math.max(...v)]; };
const Machinery: React.FC = () => <>
  <Text x={960} y={200} size={40} weight={700} at={at('ma1', 0)}>looking inside</Text>
  <Text x={960} y={260} size={30} color={C.dim} at={at('ma1', 1)}>the test from the induction head video:</Text>
  <Text x={960} y={305} size={30} color={C.dim} at={at('ma1', 2)}>switch off the 3 strongest copying heads</Text>
  {ORDER.map((r, i) => {
    const x = 270 + i * 460;
    const [lo, hi] = range(R[r].removed);
    const [rlo, rhi] = range(R[r].random3_removed);
    const layers = R[r].top_heads.map(h => h.split('H')[0].slice(1));
    return <React.Fragment key={r}>
      <Box x={x} y={430} w={420} h={90} title={NAME[r]} size={32} color={COL(r)} at={at('ma2', 0) + i * 0.15}/>
      <Text x={x} y={530} size={30} color={C.dim} at={at('ma2', 1)}>copying removed</Text>
      <Text x={x} y={590} size={44} weight={700} color={C.bad} at={at('ma2', 2) + i * 0.15}>{`${Math.round(lo * 100)}–${Math.round(hi * 100)}%`}</Text>
      <Text x={x} y={660} size={28} color={C.dim} at={at('ma2', 4)}>{`3 random heads: ${Math.round(rlo * 100)} to ${Math.round(rhi * 100)}%`}</Text>
      <Text x={x} y={760} size={30} color={C.ink} at={at('ma3', 2)} hot={[at('ma3', 3)]} label={`heads${i}`}>{R[r].top_heads.join(' ')}</Text>
      <Text x={x} y={810} size={26} color={C.dim} at={at('ma3', 3)} label={`lay${i}`}>{`layers ${[...new Set(layers)].join(', ')}`}</Text>
    </React.Fragment>;
  })}
  <Text x={960} y={890} size={32} at={at('ma3', 4)} hot={[at('ma3', 5)]}>where it sits depends on the random start (run 1 vs run 2), not on Python</Text>
  <Pointer moves={[{at: at('ma2', 3), x: 960, y: 590, sweep: 1500}, {at: at('ma2', 4), hide: true},
    {at: at('ma3', 0), x: 270 + 2 * 460 + 230, y: 430, sweep: 880}, {at: at('ma3', 1), x: 270 + 2 * 460 + 230, y: 590, ring: 110},
    {at: at('ma3', 2), hide: true}]}/>
</>;

// ---------- 9 · what Python changes ----------
const EX = D.examples;
const PyChange: React.FC = () => <>
  <Text x={960} y={190} size={40} weight={700} at={at('py1', 0)}>does Python change anything?</Text>
  <Text x={960} y={250} size={34} color={C.ink} at={at('py1', 1)}>yes: for code itself</Text>
  <Code x={960} y={360} w={980} size={28} at={at('py2', 0)} code={EX.py20.prompt} label="prompt"/>
  <Text x={420} y={480} size={30} color={C.good} at={at('py2', 1)} label="nopy">no Python:</Text>
  <Code x={420} y={560} w={380} size={30} at={at('py2', 2)} code={'```'} label="backticks"/>
  <Text x={420} y={650} size={26} color={C.dim} at={at('py2', 3)} label="bt expl">ends a code block in a web page</Text>
  <Text x={1260} y={470} size={30} color={C.blue} at={at('py3', 0)} label="withpy">with Python:</Text>
  <Code x={1260} y={710} w={900} size={22} at={at('py3', 0)} code={EX.py20.body.replace(/^\n/, '')} label="body"
    marks={[{line: 3, at: at('py5', 2)}, {line: 5, at: at('py5', 2)}]}/>
  <Text x={420} y={760} size={30} at={at('py4', 0)} label="parse t">valid Python (computer can read it)</Text>
  <Text x={420} y={830} size={38} weight={700} color={C.blue} at={at('py4', 1)} label="parse a">with Python: 23–24%</Text>
  <Text x={420} y={890} size={38} weight={700} color={C.good} at={at('py4', 2)} label="parse b">no Python: 0%</Text>
  <Text x={1260} y={950} size={30} color={C.bad} at={at('py5', 0)} label="valid">valid ≠ correct: it never reverses the string</Text>
  <Text x={420} y={950} size={28} color={C.dim} at={at('py5', 3)} label="small">small models:</Text>
  <Text x={420} y={995} size={28} color={C.dim} at={at('py5', 4)} label="nonsense">nonsense in the right shape</Text>
  <Pointer moves={[{at: at('py5', 1), x: 1260, y: 710, ring: 200}, {at: at('py5', 2), hide: true}]}/>
</>;

// ---------- 10 · hint ----------
const Hint: React.FC = () => <>
  <Text x={960} y={200} size={40} weight={700} at={at('hi1', 0)}>one more small difference</Text>
  <Text x={960} y={260} size={30} color={C.dim} at={at('hi2', 0)}>repeated random tokens: top guess right on the 2nd copy</Text>
  <Bars x={760} y={600} w={1000} h={520} max={0.2} format={pct} label="hint bars" data={ORDER.map((r, i) => ({
    label: NAME[r].replace('with Python', 'Python').replace('no Python', 'no Py'), value: R[r].copy_top1_S32, color: COL(r), at: at('hi2', 0) + i * 0.2}))}/>
  <Text x={1560} y={440} size={34} align="left" w={340} color={C.blue} at={at('hi2', 1)} label="better">Python: slightly higher</Text>
  <Text x={1560} y={540} size={30} align="left" w={340} at={at('hi2', 2)} label="both">in both runs</Text>
  <Text x={1560} y={680} size={30} align="left" w={340} color={C.dim} at={at('hi3', 0)} label="two">only 2 runs per group</Text>
  <Text x={1560} y={760} size={32} align="left" w={340} weight={700} color={C.ink} at={at('hi3', 1)} label="hint">a hint to test,</Text>
  <Text x={1560} y={810} size={32} align="left" w={340} color={C.ink} at={at('hi3', 2)} label="notres">not a result</Text>
</>;

// ---------- 11 · surprise ----------
const Surprise: React.FC = () => <>
  <RaceChart upto={360e6} start={at('sp1', 0)} track2={at('sp2', 2)}/>
  <Text x={1360} y={300} size={30} align="left" w={500} at={at('sp1', 1)} label="cmp">vs our earlier cloud run</Text>
  <Text x={1360} y={370} size={28} align="left" w={500} color={C.dim} at={at('sp2', 0)} label="same model">same model</Text>
  <Text x={1360} y={420} size={28} align="left" w={500} color={C.dim} at={at('sp2', 1)} label="same mix">same mix, 20% Python</Text>
  <Text x={1360} y={490} size={30} align="left" w={500} color={'#7A7A7A'} at={at('sp2', 2)} label="grey">grey: cloud run</Text>
  <Text x={1360} y={570} size={30} align="left" w={500} at={at('sp2', 4)} label="229">{`passes 0.3 at ${M(T2_CROSS)}`}</Text>
  <Text x={1360} y={640} size={30} align="left" w={500} color={C.ink} at={at('sp3', 0)} label="36">new runs: {M(meanCross)}</Text>
  <Text x={1360} y={720} size={44} align="left" w={500} weight={700} color={C.ink} at={at('sp3', 1)} label="6x">≈ 6× sooner</Text>
  <Text x={1360} y={810} size={32} align="left" at={at('sp3', 2)} label="what changed">what changed: how it was trained</Text>
  <Text x={1360} y={860} size={30} align="left" color={C.dim} at={at('sp3', 3)} label="order">(and the order of the text)</Text>
  <Text x={1360} y={910} size={28} align="left" color={C.dim} at={at('sp3', 4)} label="next">→ the video on DiLoCo</Text>
  <Pointer moves={[{at: at('sp2', 3), x: P(150e6, 0.1)[0], y: P(150e6, 0.1)[1], ring: 60},
    {at: at('sp2', 4), x: P(T2_CROSS, 0.3)[0], y: P(T2_CROSS, 0.3)[1], ring: 40},
    {at: at('sp3', 0), x: P(meanCross, 0.3)[0], y: P(meanCross, 0.3)[1], ring: 40}, {at: at('sp3', 2), hide: true}]}/>
</>;

// ---------- 12 · summary ----------
const Summary: React.FC = () => {
  const pts: [string, number][] = [
    ['We guessed code teaches copying, and tested it fairly, rules first.', at('sm2', 0)],
    ['Both groups started copying at the same time, just as strongly,', at('sm3', 0)],
    ['with the same kind of three-head circuit.', at('sm3', 2)],
    ['Python does teach a model to write Python, a little.', at('sm4', 0)],
    ['The much bigger difference: how the model was trained.', at('sm5', 0)],
  ];
  return <>
    <Text x={960} y={200} size={44} weight={700} at={at('sm1', 0)}>To sum up</Text>
    {pts.map(([s, a], i) => <Text key={i} x={180} y={330 + i * 110} size={40} align="left" at={a} label={`sm${i}`}
      hot={i === 0 ? [at('sm2', 1), at('sm2', 2), at('sm2', 3)] : i === 1 ? [at('sm3', 1)] : i === 4 ? [at('sm5', 1)] : []}
      color={i === 4 ? C.ink : C.fg} weight={i === 4 ? 700 : 400}>{s}</Text>)}
  </>;
};

export const Scenes: React.FC = () => <>
  <Section id="in1"><Question/></Section>
  <Section id="wh1"><Why/></Section>
  <Section id="fa1"><Fair/></Section>
  <Section id="ru1"><Rules/></Section>
  <Section id="me1"><Measure/></Section>
  <Section id="ra1"><Race/></Section>
  <Section id="ve1"><Switch parts={[[0, <Verdict1/>], [at('ve3', 0), <Verdict2/>]]}/></Section>
  <Section id="ma1"><Machinery/></Section>
  <Section id="py1"><PyChange/></Section>
  <Section id="hi1"><Hint/></Section>
  <Section id="sp1"><Surprise/></Section>
  <Section id="sm1"><Summary/></Section>
</>;
