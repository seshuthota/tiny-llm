import React from 'react';
import {interpolate} from 'remotion';
import {Bars, Box, C, Pointer, Section, Text, alpha, at, done, ends, ramp, useTime} from './kit';
import {LineChart, Tok, chartXY, pct, rowLayout, show} from './common';
import D from './data.json';

// Numbers: data.json = scripts/videos/data/patching.json (results/activation_patching.json, baseline-9m-s42).
const PE = D.pronoun_example, CE = D.example;
const CLEAN = PE.clean.tokens, CORR = PE.corrupted.tokens;
const NL = D.n_layer;                       // 8 layers; rows 0..8 = input, after layer 1..8
const RF = D.resid_final, RC = D.resid_changed;
const NAME_COL = CLEAN.indexOf(' Mia'), LAST = CLEAN.length - 1;
const p0 = (v: number) => `${Math.round(v * 100)}%`;
const signed = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`;

// ---------- the grid of states ----------
const GX0 = 300, CW = 118, CG = 8, RH = 58, RG = 6, GB = 870;
const cx = (i: number) => GX0 + i * (CW + CG) + CW / 2;
const cy = (r: number) => GB - r * (RH + RG) - RH / 2;
type Cell = {i: number; r: number};
const Grid: React.FC<{tokens: string[]; at: number; rowsAt?: number; heat?: (c: Cell) => number | null; heatAt?: (c: Cell) => number;
  hot?: {c: Cell; t: number}[]; outline?: {cols?: number[]; rows?: number[]; t: number; out?: number}[]; flow?: {col: number; from: number; t: number; dur: number};
  swapped?: {i: number; t: number}}> = ({tokens, at: a, rowsAt, heat, heatAt, hot = [], outline = [], flow, swapped}) => {
  const now = useTime();
  const o = ramp(now, a, 0.6);
  if (o <= 0) return null;
  const rl = ramp(now, rowsAt ?? a, 0.5);
  return <svg style={{position: 'absolute', left: 0, top: 0, opacity: o}} width={1920} height={1080}>
    {Array.from({length: NL + 1}, (_, r) => <text key={`r${r}`} x={GX0 - 16} y={cy(r) + 10} textAnchor="end" fontSize={28}
      fill={C.dim} fontFamily={C.font} opacity={rl}>{r === 0 ? 'input' : `layer ${r}`}</text>)}
    {tokens.map((t, i) => <text key={`t${i}`} x={cx(i)} y={GB + 40} textAnchor="middle" fontSize={28} fontFamily={C.mono}
      fill={swapped && swapped.i === i && now >= swapped.t ? C.bad : C.fg} fontWeight={swapped && swapped.i === i && now >= swapped.t ? 700 : 400}>{show(t)}</text>)}
    {tokens.map((_, i) => Array.from({length: NL + 1}, (_, r) => {
      const v = heat ? heat({i, r}) : null;
      const q = v !== null && heatAt ? ramp(now, heatAt({i, r}), 0.5) : 0;
      const f = flow && flow.col === i && r > flow.from ? ramp(now, flow.t + ((r - flow.from - 1) / (NL - flow.from)) * flow.dur, 0.3) : 0;
      const h = hot.find(hh => hh.c.i === i && hh.c.r === r && now >= hh.t);
      return <g key={`${i}-${r}`}>
        <rect x={cx(i) - CW / 2} y={cy(r) - RH / 2} width={CW} height={RH} rx={8}
          fill={v !== null && q > 0 ? alpha(C.accent, Math.max(0.06, Math.min(1, v)) * q) : f > 0 ? alpha(C.blue, 0.25 * f) : (heat && v === null ? alpha(C.fg, 0.05) : C.panel)}
          stroke={h ? C.bad : C.line} strokeWidth={h ? 5 : 2}/>
        {v !== null && q > 0 && <text x={cx(i)} y={cy(r) + 10} textAnchor="middle" fontSize={28} fontWeight={700}
          fill={C.fg} fontFamily={C.font} opacity={q}>{p0(v)}</text>}
      </g>;
    }))}
    {outline.map((ol, k) => { const q = ramp(now, ol.t, 0.4) * (ol.out !== undefined ? 1 - ramp(now, ol.out, 0.3) : 1); if (q <= 0) return null;
      return <g key={`o${k}`} opacity={q}>
        {(ol.cols ?? []).map(i => <rect key={`c${i}`} x={cx(i) - CW / 2 - 6} y={cy(NL) - RH / 2 - 6} width={CW + 12} height={(NL + 1) * (RH + RG) + 6}
          rx={12} fill="none" stroke={C.ink} strokeWidth={5}/>)}
        {(ol.rows ?? []).map(r => <rect key={`r${r}`} x={GX0 - 6} y={cy(r) - RH / 2 - 6} width={tokens.length * (CW + CG) + 4} height={RH + 12}
          rx={12} fill="none" stroke={C.ink} strokeWidth={5}/>)}
      </g>; })}
  </svg>;
};
const RIGHT = 1680;

// ---------- 1 · intro ----------
const Intro: React.FC = () => <>
  <Text x={960} y={260} size={44} at={at('in1', 0)}>the model gives the right answer…</Text>
  <Text x={960} y={340} size={44} weight={700} color={C.ink} at={at('in1', 1)}>…which parts inside it did the work?</Text>
  <Text x={960} y={450} size={32} color={C.dim} at={at('in2', 0)}>one of the most useful tools:</Text>
  <Box x={960} y={560} w={700} h={130} title="activation patching" size={52} at={at('in2', 1)} hot={[at('in2', 1) + 0.4]}/>
  <Text x={460} y={780} size={36} at={at('in2', 2)}>how it works</Text>
  <Text x={960} y={780} size={36} at={at('in2', 3)}>what it found</Text>
  <Text x={1460} y={780} size={36} at={at('in2', 4)}>a mistake, and the fix</Text>
</>;

// ---------- 2 · question ----------
const QROW = rowLayout(CLEAN, 860, 36);
const Question: React.FC = () => {
  const now = useTime();
  const arc = interpolate(now, [at('qu3', 2), done('qu3', 3)], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  const x0 = QROW.xs[NAME_COL], x1 = QROW.xs[LAST] + 140;
  return <>
    <Text x={960} y={190} size={40} at={at('qu1', 0)}>an example</Text>
    <Text x={960} y={260} size={30} color={C.dim} at={at('qu2', 0)}>our 9M-parameter model, trained on children's stories</Text>
    {CLEAN.map((t, i) => <Tok key={i} x={QROW.xs[i]} y={470} w={QROW.ws[i]} t={t} size={36} at={at('qu2', 1) + i * 0.12}
      hot={i === NAME_COL ? [at('qu3', 2)] : []}/>)}
    <Box x={x1} y={470} w={130} h={65} title="?" size={36} at={at('qu2', 1) + 1.1} hot={[done('qu3', 3)]}/>
    <Text x={x1} y={580} size={40} weight={700} color={C.ink} at={at('qu2', 2)}>she</Text>
    <Text x={x1} y={640} size={36} color={C.ink} at={at('qu2', 3)}>{p0(PE.clean.p_target)}</Text>
    <Text x={960} y={330} size={34} at={at('qu3', 0)}>it must carry a fact:</Text>
    <Text x={1340} y={330} size={34} weight={700} color={C.ink} at={at('qu3', 1)}>Mia is a girl</Text>
    {arc > 0 && <svg style={{position: 'absolute', left: 0, top: 0}} width={1920} height={1080}>
      <path d={`M ${x0} 425 C ${x0} 360, ${x1} 360, ${x1} 425`} fill="none" stroke={C.accent} strokeWidth={8}
        pathLength={1} strokeDasharray="1" strokeDashoffset={1 - arc} strokeLinecap="round"/>
    </svg>}
    <Text x={960} y={750} size={40} weight={700} at={at('qu4', 0)}>where does it travel?</Text>
    <Text x={520} y={850} size={36} color={C.dim} at={at('qu4', 1)}>which layer?</Text>
    <Text x={960} y={850} size={36} color={C.dim} at={at('qu4', 2)}>which part?</Text>
    <Text x={1400} y={850} size={36} color={C.dim} at={at('qu4', 3)}>which position?</Text>
  </>;
};

// ---------- 3 · two runs ----------
const TROW = rowLayout(CLEAN, 760, 34);
const TwoRuns: React.FC = () => <>
  <Text x={960} y={190} size={40} at={at('tw1', 0)}>two versions of the same prompt</Text>
  <Text x={150} y={340} size={30} color={C.dim} at={at('tw1', 0)} label="clean l">clean</Text>
  {CLEAN.map((t, i) => <Tok key={`c${i}`} x={TROW.xs[i]} y={340} w={TROW.ws[i]} t={t} size={34} at={at('tw1', 0) + i * 0.06}/>)}
  <Text x={1500} y={340} size={40} weight={700} color={C.ink} at={at('tw1', 0) + 0.8} label="she a">{`she ${p0(PE.clean.p_target)}`}</Text>
  <Text x={150} y={530} size={30} color={C.dim} at={at('tw2', 0)} label="corr l">corrupted</Text>
  {CORR.map((t, i) => <Tok key={`k${i}`} x={TROW.xs[i]} y={530} w={TROW.ws[i]} t={t} size={34} at={at('tw2', 0) + i * 0.06}
    color={i === NAME_COL ? C.bad : undefined} hot={i === NAME_COL ? [at('tw2', 1)] : []}/>)}
  <Text x={1500} y={530} size={40} weight={700} color={C.bad} at={at('tw2', 2)} label="he a">he</Text>
  <Text x={1590} y={530} size={40} weight={700} color={C.bad} at={at('tw2', 3)} label="he p">{p0(PE.corrupted.p_distractor)}</Text>
  <Text x={760} y={650} size={32} color={C.dim} at={at('tw3', 0)}>everything else: identical</Text>
  <Text x={760} y={705} size={32} weight={700} at={at('tw3', 1)}>only difference: one word</Text>
  <Text x={960} y={810} size={34} at={at('tw4', 0)}>how much it prefers “she” over “he”:</Text>
  <Text x={960} y={870} size={34} weight={700} color={C.ink} at={at('tw4', 1)}>the logit difference</Text>
  <Text x={1790} y={340} size={40} weight={700} color={C.good} at={at('tw4', 2)} label="ld c">{signed(PE.clean.logit_diff)}</Text>
  <Text x={1790} y={530} size={40} weight={700} color={C.bad} at={at('tw4', 3)} label="ld k">{signed(PE.corrupted.logit_diff)}</Text>
  <Pointer moves={[{at: at('tw3', 1), x: TROW.xs[NAME_COL], y: 530, ring: 60}, {at: at('tw4', 0), hide: true}]}/>
</>;

// ---------- 4 · grid ----------
const GridIntro: React.FC = () => <>
  <Text x={960} y={180} size={38} at={at('gr1', 0)}>picture the inside as a grid</Text>
  <Grid tokens={CLEAN} at={at('gr1', 0)} rowsAt={at('gr2', 2)}
    outline={[{cols: [5], t: at('gr2', 0), out: at('gr2', 1)}, {rows: [4], t: at('gr2', 1), out: at('gr2', 2)}]}
    hot={[{c: {i: 5, r: 4}, t: at('gr3', 0)}, {c: {i: LAST, r: NL}, t: at('gr4', 0)}]}/>
  <Text x={RIGHT} y={330} size={30} at={at('gr2', 0)} label="col">column = a position</Text>
  <Text x={RIGHT} y={380} size={30} at={at('gr2', 1)} label="row">row = a layer</Text>
  <Text x={RIGHT} y={430} size={30} color={C.ink} at={at('gr2', 2)} label="8">{`${NL} layers`}</Text>
  <Text x={RIGHT} y={520} size={30} at={at('gr3', 0)} label="box">box = internal state</Text>
  <Text x={RIGHT} y={562} size={28} color={C.dim} at={at('gr3', 1)} label="pl">this position, this layer</Text>
  <Text x={RIGHT} y={608} size={28} mono color={C.ink} at={at('gr3', 2)} label="nums">[0.12, −0.48, …]</Text>
  <Text x={RIGHT} y={652} size={28} color={C.dim} at={at('gr3', 3)} label="notes">running notes as it reads</Text>
  <Text x={RIGHT} y={720} size={30} at={at('gr4', 0)} label="tr">top right box:</Text>
  <Text x={RIGHT} y={770} size={28} color={C.dim} at={at('gr4', 1)} label="last">last position, last layer</Text>
  <Text x={RIGHT} y={830} size={34} weight={700} color={C.ink} at={at('gr4', 2)} label="ans">→ the answer</Text>
  <Pointer moves={[{at: at('gr4', 1), x: cx(LAST), y: cy(NL), ring: 50}, {at: at('gr4', 2), hide: true}]}/>
</>;

// ---------- 5 · experiment ----------
const CHOSEN = {i: LAST, r: 4};
const Experiment: React.FC = () => {
  const now = useTime();
  const fly = interpolate(now, [at('ex2', 2), done('ex2', 2)], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  const fx = 300 + (cx(CHOSEN.i) - 300) * fly, fy = 200 + (cy(CHOSEN.r) - 200) * fly;
  return <>
    <Text x={960} y={180} size={38} at={at('ex1', 0)}>the experiment</Text>
    <Grid tokens={CORR} at={at('ex1', 1)} swapped={{i: NAME_COL, t: at('ex1', 2)}} hot={[{c: CHOSEN, t: at('ex2', 0)}]}
      flow={{col: LAST, from: CHOSEN.r, t: at('ex3', 0), dur: 1.5}}/>
    <Text x={RIGHT} y={260} size={30} color={C.bad} at={at('ex1', 1)} label="corr">run: corrupted (Sam)</Text>
    <Text x={RIGHT} y={330} size={30} at={at('ex2', 0)} label="one">at one chosen box…</Text>
    <Text x={RIGHT} y={380} size={30} at={at('ex2', 1)} label="repl">…replace its state</Text>
    {now >= at('ex2', 2) && <div data-box="clean card" style={{position: 'absolute', left: fx - 60, top: fy - 30, width: 120, height: 60,
      background: alpha(C.good, 0.85), borderRadius: 10, display: 'flex', alignItems: 'center', justifyContent: 'center',
      color: '#fff', fontSize: 28, fontFamily: C.font, fontWeight: 700}}>clean</div>}
    <Text x={RIGHT} y={430} size={30} color={C.good} at={at('ex2', 2)} label="fromclean">with the clean run's state</Text>
    <Text x={RIGHT} y={480} size={28} color={C.dim} at={at('ex2', 3)} label="mia">(the one with Mia)</Text>
    <Text x={RIGHT} y={570} size={30} at={at('ex3', 0)} label="carry">carry on</Text>
    <Text x={RIGHT} y={620} size={30} weight={700} at={at('ex3', 1)} label="back">he → she?</Text>
    <Text x={RIGHT} y={710} size={30} color={C.good} at={at('ex4', 0)} label="full">fully back to “she”</Text>
    <Text x={RIGHT} y={760} size={34} weight={700} color={C.ink} at={at('ex4', 1)} label="100">= 100% restoration</Text>
    <Text x={RIGHT} y={810} size={28} color={C.dim} at={at('ex4', 2)} label="carried">that box carried it</Text>
    <Text x={RIGHT} y={880} size={30} at={at('ex4', 3)} label="zero">no change = 0%</Text>
  </>;
};

// ---------- 6 · pronoun results ----------
const PRONOUN = RF.pronoun_resolution, PRON_NAME = RC.pronoun_resolution;
const Pronoun: React.FC = () => <>
  <Text x={960} y={180} size={36} at={at('pr1', 0)}>restoration, averaged over many prompt pairs</Text>
  <Grid tokens={CLEAN} at={at('pr1', 0)} outline={[{cols: [NAME_COL, LAST], t: at('pr1', 1), out: at('pr2', 0)},
    {cols: [LAST], t: at('pr3', 0), out: at('pr4', 0)}]}
    heat={c => (c.i === NAME_COL ? PRON_NAME[c.r] : c.i === LAST ? PRONOUN[c.r] : null)}
    heatAt={c => c.i === NAME_COL ? (c.r <= 2 ? at('pr2', 1) + c.r * 0.15 : at('pr2', 4) + (c.r - 3) * 0.2)
      : ({1: at('pr4', 0), 3: at('pr4', 1), 6: at('pr4', 2), 7: at('pr4', 3)} as Record<number, number>)[c.r] ?? at('pr4', 4) + c.r * 0.08}/>
  <Text x={RIGHT} y={260} size={28} color={C.dim} at={at('pr1', 1)} label="two">patched at 2 positions</Text>
  <Text x={RIGHT} y={300} size={28} color={C.dim} at={at('pr1', 2)} label="grey">grey: not patched</Text>
  <Text x={RIGHT} y={380} size={30} at={at('pr2', 1)} label="early">at “Mia”: full, early on</Text>
  <Text x={RIGHT} y={425} size={28} color={C.dim} at={at('pr2', 2)} label="sense">makes sense:</Text>
  <Text x={RIGHT} y={465} size={28} color={C.dim} at={at('pr2', 3)} label="name">the name is there</Text>
  <Text x={RIGHT} y={520} size={30} at={at('pr2', 4)} label="less">later: less and less</Text>
  <Text x={RIGHT} y={560} size={28} color={C.dim} at={at('pr2', 5)} label="moved">it has moved on</Text>
  <Text x={RIGHT} y={640} size={30} weight={700} at={at('pr3', 0)} label="final">final position</Text>
  <Text x={RIGHT} y={680} size={28} color={C.dim} at={at('pr3', 1)} label="prod">where the answer is made</Text>
  <Text x={RIGHT} y={730} size={30} color={C.ink} at={at('pr3', 2)} label="grad">arrives gradually</Text>
  <Text x={RIGHT} y={820} size={30} weight={700} color={C.ink} at={at('pr4', 4)} label="step">step by step,</Text>
  <Text x={RIGHT} y={860} size={28} color={C.dim} at={at('pr4', 5)} label="mid">through the middle layers</Text>
  <Pointer moves={[{at: at('pr2', 0), x: cx(NAME_COL), y: cy(0), ring: 40}, {at: at('pr2', 1), hide: true},
    {at: at('pr4', 5), x: cx(LAST) + CW / 2 + 20, y: cy(5), ring: 40}, {at: ends('pr4') + 0.3, hide: true}]}/>
</>;

// ---------- 7 · colours ----------
const Colours: React.FC = () => <>
  <Text x={640} y={200} size={36} at={at('co1', 0)}>a harder question</Text>
  <Text x={640} y={290} size={34} at={at('co2', 0)}>Mia has a <b style={{color: C.bad}}>red</b> ball.</Text>
  <Text x={640} y={350} size={34} at={at('co2', 1)}>Mia puts the ball in a box.</Text>
  <Text x={640} y={410} size={34} at={at('co2', 2)}>Later, Mia opens the box and sees the ___</Text>
  <Text x={640} y={490} size={36} weight={700} color={C.bad} at={at('co2', 3)}>answer: red</Text>
  <Text x={640} y={560} size={32} color={C.blue} at={at('co2', 4)}>corrupted: …a <b>blue</b> ball…</Text>
  <Text x={1420} y={200} size={34} at={at('co3', 0)}>something telling:</Text>
  <Bars x={1420} y={460} w={700} h={400} max={1.3} format={v => signed(v)} label="ld bars" at={at('co3', 1)} data={[
    {label: 'red ball', value: CE.clean.logit_diff, at: at('co3', 1), color: C.bad},
    {label: 'blue ball', value: CE.corrupted.logit_diff, at: at('co3', 2), color: C.blue}]}/>
  <Text x={1420} y={700} size={30} color={C.dim} at={at('co3', 1)}>preference for red over blue</Text>
  <Text x={1420} y={750} size={30} color={C.bad} at={at('co3', 3)}>never switches to blue</Text>
  <Text x={960} y={840} size={34} at={at('co4', 0)}>across 50 colour questions:</Text>
  <Text x={600} y={910} size={34} color={C.good} at={at('co4', 1)}>leans the right way: 50 of 50</Text>
  <Text x={1320} y={910} size={34} weight={700} color={C.bad} at={at('co4', 2)}>answer changes: 1 of 50</Text>
</>;

// ---------- 8 · too late ----------
const LX = 760, LY = 560, LW = 960, LH = 520;
const PLc = chartXY(LX, LY, LW, LH, [0, 8], [0, 1.05]);
const ENT = RF.entity_tracking.map((v, i) => [i, v] as [number, number]);
const Late: React.FC = () => <>
  <LineChart x={LX} y={LY} w={LW} h={LH} xr={[0, 8]} yr={[0, 1.05]} at={at('la1', 0)} label="late chart"
    xticks={[0, 1, 2, 3, 4, 5, 6, 7, 8]} fx={v => (v === 0 ? 'in' : String(v))} yticks={[0, 0.5, 1]} fy={p0}
    xlabel="after layer" ylabel="restoration at the final position"
    series={[{points: PRONOUN.map((v, i) => [i, v] as [number, number]), color: '#9A9A9A', at: at('la1', 0), dur: 1, width: 3},
      {points: ENT.slice(0, 7), color: C.bad, at: at('la2', 1), dur: 2}, {points: ENT.slice(6), color: C.bad, at: at('la3', 0), dur: 0.8}]}
    marks={[{x: 6, y: ENT[6][1], at: at('la2', 3), color: C.bad, text: p0(ENT[6][1]), dx: -30, dy: -26},
      {x: 7, y: ENT[7][1], at: at('la3', 1), color: C.bad, text: p0(ENT[7][1]), dx: -90, dy: -10}]}/>
  <Text x={1560} y={250} size={30} color={'#7A7A7A'} at={at('la1', 0)} label="lp">— pronouns</Text>
  <Text x={1560} y={300} size={30} color={C.bad} at={at('la2', 0)} label="lc">— colours</Text>
  <Text x={1560} y={420} size={30} at={at('la2', 2)} label="six">first six layers:</Text>
  <Text x={1560} y={465} size={30} color={C.bad} at={at('la2', 3)} label="max">at most ~20%</Text>
  <Text x={1560} y={540} size={30} at={at('la3', 0)} label="sev">after layer 7:</Text>
  <Text x={1560} y={585} size={30} weight={700} color={C.bad} at={at('la3', 1)} label="80">over 80%</Text>
  <Text x={1560} y={680} size={30} at={at('la4', 0)} label="end">arrives at the very end</Text>
  <Text x={1560} y={725} size={28} color={C.dim} at={at('la4', 1)} label="left">almost no layers left</Text>
  <Text x={1560} y={800} size={28} color={C.good} at={at('la4', 2)} label="lean">leans the right way…</Text>
  <Text x={1560} y={845} size={28} color={C.bad} at={at('la4', 3)} label="rare">…rarely changes its answer</Text>
  <Pointer moves={[{at: at('la1', 0) + 0.6, x: PLc(4, 0.5)[0], y: PLc(4, 0.5)[1], sweep: 400}, {at: at('la2', 0), hide: true}]}/>
</>;

// ---------- 9 · heads ----------
const HEADS = D.heads_final_entity;
const HMAX = Math.max(...HEADS.flat());
const BEST = (() => { let b = {l: 0, h: 0}; HEADS.forEach((row, l) => row.forEach((v, h) => { if (v > HEADS[b.l][b.h]) b = {l, h}; })); return b; })();
const HX = 330, HY = 250, HC = 72;
const Heads: React.FC = () => {
  const now = useTime();
  const o = ramp(now, at('hd2', 0), 0.6);
  return <>
    <Text x={620} y={180} size={36} at={at('hd1', 0)}>zoom in further:</Text>
    <Text x={1240} y={180} size={36} weight={700} color={C.ink} at={at('hd1', 1)}>one attention head at a time</Text>
    <svg data-box="head grid" style={{position: 'absolute', left: HX - 90, top: HY - 10, opacity: o}} width={8 * HC + 100} height={8 * HC + 70}>
      {HEADS.map((row, l) => row.map((v, h) => { const best = l === BEST.l && h === BEST.h;
        return <g key={`${l}-${h}`}>
          <rect x={90 + h * HC} y={(7 - l) * HC} width={HC - 6} height={HC - 6} rx={6} fill={alpha(C.accent, Math.max(0.04, v / HMAX))}
            stroke={best && now >= at('hd3', 0) ? C.bad : C.line} strokeWidth={best && now >= at('hd3', 0) ? 5 : 1.5}/>
          {best && now >= at('hd3', 0) && <text x={90 + h * HC + (HC - 6) / 2} y={(7 - l) * HC + HC / 2 + 4} textAnchor="middle" fontSize={28}
            fontWeight={700} fill={C.fg} fontFamily={C.font}>{p0(v)}</text>}
        </g>; }))}
      {Array.from({length: 8}, (_, l) => <text key={`l${l}`} x={78} y={(7 - l) * HC + HC / 2 + 6} textAnchor="end" fontSize={28}
        fill={l === BEST.l && now >= at('hd3', 1) ? C.bad : C.dim} fontWeight={l === BEST.l && now >= at('hd3', 1) ? 700 : 400} fontFamily={C.font}>{`L${l}`}</text>)}
      {Array.from({length: 8}, (_, h) => <text key={`h${h}`} x={90 + h * HC + (HC - 6) / 2} y={8 * HC + 34} textAnchor="middle" fontSize={28}
        fill={C.dim} fontFamily={C.font}>{`H${h}`}</text>)}
    </svg>
    <Text x={1400} y={300} size={30} at={at('hd2', 0)} label="64">8 layers × 8 heads = 64</Text>
    <Text x={1400} y={345} size={28} color={C.dim} at={at('hd2', 1)} label="fp">at the final position</Text>
    <Text x={1400} y={385} size={28} color={C.dim} at={at('hd2', 2)} label="cq">for the colour questions</Text>
    <Text x={1400} y={470} size={34} weight={700} color={C.ink} at={at('hd3', 0)} label="best">{`one head: ${p0(HEADS[BEST.l][BEST.h])} on its own`}</Text>
    <Text x={1400} y={520} size={30} at={at('hd3', 1)} label="seventh">in the seventh layer…</Text>
    <Text x={1400} y={565} size={28} color={C.dim} at={at('hd3', 2)} label="lab">{`…labelled L${BEST.l}`}</Text>
    <Text x={1400} y={605} size={28} color={C.dim} at={at('hd3', 3)} label="zero">(labels count from zero)</Text>
    <Text x={1400} y={670} size={30} color={C.ink} at={at('hd3', 4)} label="most">one head does most of the work</Text>
    <Text x={1400} y={750} size={30} at={at('hd4', 0)} label="retr">trained again,</Text>
    <Text x={1400} y={795} size={28} color={C.dim} at={at('hd4', 1)} label="rw">from new random weights:</Text>
    <Text x={1400} y={840} size={28} color={C.dim} at={at('hd4', 2)} label="diff">a different single head…</Text>
    <Text x={1400} y={885} size={28} color={C.ink} at={at('hd4', 3)} label="late">…always in the same late layers</Text>
    <Pointer moves={[{at: at('hd3', 1), x: HX - 30, y: HY - 10 + (7 - BEST.l) * HC + HC / 2, ring: 36}, {at: at('hd3', 3), hide: true}]}/>
  </>;
};

// ---------- 10 · mistake ----------
const MLP = D.mlp, LEG = D.legacy_mlp_all_positions;
const Mistake: React.FC = () => <>
  <Text x={960} y={180} size={38} weight={700} at={at('mi1', 0)}>a mistake we made</Text>
  <Bars x={640} y={600} w={900} h={520} max={1} format={pct} label="mlp bars" at={at('mi2', 1)} data={[
    {label: 'every position at once', value: LEG[0], at: at('mi2', 3), color: '#9A9A9A'},
    {label: 'only the swapped word', value: MLP.changed[0], at: at('mi4', 1), color: C.blue},
    {label: 'only the final position', value: MLP.final[0], at: at('mi5', 1), color: C.ink}]}/>
  <Text x={640} y={290} size={28} color={C.dim} at={at('mi2', 2)} label="what">restoration from the first layer</Text>
  <Text x={1480} y={270} size={30} at={at('mi2', 0)} label="first">first analysis:</Text>
  <Text x={1480} y={315} size={30} at={at('mi2', 1)} label="every">every position at once</Text>
  <Text x={1480} y={365} size={30} color={C.bad} at={at('mi2', 4)} label="key">looked like the key circuit</Text>
  <Text x={1480} y={440} size={30} at={at('mi3', 0)} label="copies">but patching everything…</Text>
  <Text x={1480} y={485} size={30} at={at('mi3', 1)} label="copies2">…copies in the swapped word</Text>
  <Text x={1480} y={535} size={28} color={C.dim} at={at('mi3', 2)} label="ofc">of course it comes back:</Text>
  <Text x={1480} y={575} size={28} color={C.bad} at={at('mi3', 3)} label="mia">we put “Mia” back in</Text>
  <Text x={1480} y={630} size={30} at={at('mi4', 0)} label="sw">only at the swapped word</Text>
  <Text x={1480} y={680} size={30} at={at('mi5', 0)} label="fin">only at the final position</Text>
  <Text x={1480} y={780} size={34} weight={700} color={C.ink} at={at('mi6', 0)} label="noreason">the first layer doesn't reason</Text>
  <Text x={1480} y={830} size={30} color={C.dim} at={at('mi6', 1)} label="pass">it passes each word along</Text>
</>;

// ---------- 11 · rules ----------
const Rules: React.FC = () => {
  const cards: {k: string; t: string; items: [string, number, string?][]}[] = [
    {k: 'ru2', t: '1 · specific positions', items: [['the swapped word', at('ru2', 1)], ['or the final position', at('ru2', 1) + 0.4], ['never everywhere at once', at('ru2', 2), C.bad]]},
    {k: 'ru3', t: '2 · same length', items: [['same number of tokens', at('ru3', 0)], ['so positions line up', at('ru3', 1)], ['some old pairs differed…', at('ru3', 2), C.dim], ['…quietly misaligned', at('ru3', 3), C.bad]]},
    {k: 'ru4', t: '3 · restore it', items: [['show a part matters', at('ru4', 0)], ['by restoring it', at('ru4', 0) + 0.5], ['not just by looking', at('ru4', 1), C.dim]]},
  ];
  return <>
    <Text x={960} y={200} size={40} weight={700} at={at('ru1', 0)}>rules we now follow</Text>
    {cards.map(({k, t, items}, i) => { const x = 380 + i * 580;
      return <React.Fragment key={k}>
        <Box x={x} y={380} w={520} h={110} title={t} size={38} at={at(k, 0)} color={C.ink}/>
        {items.map(([s, a, col], j) => <Text key={j} x={x} y={500 + j * 60} size={32} color={col ?? C.fg} at={a} label={`${k}${j}`}>{s}</Text>)}
      </React.Fragment>; })}
  </>;
};

// ---------- 12 · summary ----------
const Summary: React.FC = () => {
  const pts: [string, number, number[]][] = [
    ['Patching: run the corrupted prompt, copy in one clean state.', at('sm1', 1), [at('sm1', 2), at('sm1', 3)]],
    ['Pronouns: moved to the answer gradually, mid layers.', at('sm2', 0), [at('sm2', 1)]],
    ['Colours: arrive in the last layer or two, via one head.', at('sm3', 0), [at('sm3', 1), at('sm3', 2)]],
    ['Patching everything at once misled us: patch positions.', at('sm4', 0), [at('sm4', 1), at('sm4', 2)]],
  ];
  return <>
    <Text x={960} y={200} size={44} weight={700} at={at('sm1', 0)}>To sum up</Text>
    {pts.map(([s, a, hot], i) => <Text key={i} x={200} y={340 + i * 120} size={40} align="left" at={a} hot={hot} label={`s${i}`}>{s}</Text>)}
  </>;
};

export const Scenes: React.FC = () => <>
  <Section id="in1"><Intro/></Section>
  <Section id="qu1"><Question/></Section>
  <Section id="tw1"><TwoRuns/></Section>
  <Section id="gr1"><GridIntro/></Section>
  <Section id="ex1"><Experiment/></Section>
  <Section id="pr1"><Pronoun/></Section>
  <Section id="co1"><Colours/></Section>
  <Section id="la1"><Late/></Section>
  <Section id="hd1"><Heads/></Section>
  <Section id="mi1"><Mistake/></Section>
  <Section id="ru1"><Rules/></Section>
  <Section id="sm1"><Summary/></Section>
</>;
