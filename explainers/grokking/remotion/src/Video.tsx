import React from 'react';
import {interpolate} from 'remotion';
import {Bars, Box, C, Pointer, Section, Text, alpha, at, done, ends, ramp, useTime} from './kit';
import {LineChart, Switch, Tag, chartXY} from './common';
import D from './data.json';

// Numbers: data.json = scripts/videos/data/grok.json (modular addition, p = 97, the run in results/grokking).
const P = D.p;
const MET = D.metrics;
const STEP = (s: number) => (s >= 1000 ? `${s / 1000}k` : String(s));
const TRAIN = MET.map(m => [m.step, m.train_acc] as [number, number]);
const VAL = MET.map(m => [m.step, m.val_acc] as [number, number]);
const FOUR = MET.map(m => [m.step, m.fourier_top5_frac] as [number, number]);
const AB = D.ablation;
const TOP5 = [...AB.top5_input_only.freqs].sort((a, b) => a - b);
const pc = (v: number) => `${Math.round(v * 100)}%`;
const BLUE = C.blue, GOLD = C.ink, GREEN = C.good;

// ---------- 1 · intro ----------
const MiniCurve: React.FC<{at: number}> = ({at: a}) => (
  <LineChart x={960} y={600} w={900} h={360} xr={[0, 2000]} yr={[0, 1.05]} at={a} label="mini chart"
    xticks={[0, 1000, 2000]} fx={STEP} yticks={[0, 0.5, 1]} fy={pc} xlabel="training step"
    series={[{points: TRAIN.filter(p => p[0] <= 2000), color: GOLD, at: a + 0.3, dur: 1.2},
      {points: VAL.filter(p => p[0] <= 2000), color: BLUE, at: a + 1.2, dur: 2}]}/>
);
const Intro: React.FC = () => <>
  <Text x={960} y={220} size={44} at={at('in1', 0)}>a model that seems to have…</Text>
  <Text x={680} y={300} size={40} color={GOLD} at={at('in1', 1)}>…only memorised</Text>
  <Text x={1240} y={300} size={40} color={BLUE} at={at('in1', 2)}>…suddenly understands</Text>
  <MiniCurve at={at('in1', 2)}/>
  <Text x={960} y={880} size={60} weight={700} at={at('in2', 0)} hot={[at('in2', 0) + 0.3]}>grokking</Text>
  <Text x={500} y={950} size={30} color={C.dim} at={at('in2', 1)}>watch it happen</Text>
  <Text x={1420} y={950} size={30} color={C.dim} at={at('in2', 2)}>look inside</Text>
</>;

// ---------- 2 · students ----------
const Students: React.FC = () => {
  const card = (x: number, name: string, how: string, a: number, b: number, newOk: boolean) => <>
    <Box x={x} y={340} w={560} h={130} title={name} sub={how} size={44} at={a} hot={[b]}/>
    <Text x={x - 140} y={500} size={30} color={C.dim} at={at('st4', 0)} label={`${name} p`}>practice</Text>
    <Text x={x - 140} y={560} size={52} color={C.good} at={at('st4', 1)} label={`${name} pv`}>✓ 100%</Text>
    <Text x={x + 140} y={500} size={30} color={C.dim} at={at('st5', 0)} label={`${name} n`}>new questions</Text>
    <Text x={x + 140} y={560} size={52} color={newOk ? C.good : C.bad} at={newOk ? at('st5', 2) : at('st5', 1)}
      label={`${name} nv`}>{newOk ? '✓' : '✗'}</Text>
  </>;
  return <>
    <Text x={960} y={190} size={40} at={at('st1', 0)}>two students,</Text>
    <Text x={960} y={240} size={32} color={C.dim} at={at('st1', 1)}>one maths test</Text>
    {card(560, 'Student A', 'memorises the answers', at('st2', 0), at('st2', 1), false)}
    {card(1360, 'Student B', 'learns the method', at('st3', 0), at('st3', 0) + 0.3, true)}
    <Text x={960} y={700} size={36} color={C.dim} at={at('st4', 2)}>on practice: you cannot tell them apart</Text>
    <Text x={960} y={820} size={44} weight={700} color={GOLD} at={at('st5', 3)}>new questions test understanding</Text>
  </>;
};

// ---------- 3 · clock ----------
const Clock: React.FC<{cx: number; cy: number; r: number; n: number; at: number; hand?: number; from?: number; hot?: number;
  labels?: number[]}> = ({cx, cy, r, n, at: a, hand, from, hot, labels}) => {
  const now = useTime();
  const o = ramp(now, a, 0.6);
  if (o <= 0) return null;
  const ang = (k: number) => -Math.PI / 2 + (2 * Math.PI * k) / n;
  const pt = (k: number, rr = r) => [cx + rr * Math.cos(ang(k)), cy + rr * Math.sin(ang(k))];
  const L = labels ?? (n === 12 ? Array.from({length: 12}, (_, i) => i + 1) : [0, 24, 48, 72]);
  return <svg style={{position: 'absolute', left: 0, top: 0, opacity: o}} width={1920} height={1080}>
    <circle cx={cx} cy={cy} r={r} fill="none" stroke={C.fg} strokeWidth={4}/>
    {Array.from({length: n}, (_, k) => { const [x1, y1] = pt(k, r - 10); const [x2, y2] = pt(k, r);
      return <line key={k} x1={x1} y1={y1} x2={x2} y2={y2} stroke={C.fg} strokeWidth={n > 20 ? 1.5 : 3}/>; })}
    {L.map(k => { const [x, y] = pt(k % n, r - 40); return <text key={k} x={x} y={y + 11} textAnchor="middle" fontSize={30}
      fill={C.fg} fontFamily={C.font}>{k}</text>; })}
    {from !== undefined && hand !== undefined && <path d={(() => {
      const steps = Math.max(2, Math.round(Math.abs(hand - from) * 4));
      return Array.from({length: steps + 1}, (_, i) => { const k = from + ((hand - from) * i) / steps; const [x, y] = pt(k, r + 24);
        return `${i ? 'L' : 'M'} ${x} ${y}`; }).join(' ');
    })()} fill="none" stroke={C.accent} strokeWidth={10} strokeLinecap="round"/>}
    {hand !== undefined && (() => { const [x, y] = pt(hand, r * 0.62); return <line x1={cx} y1={cy} x2={x} y2={y} stroke={C.ink}
      strokeWidth={8} strokeLinecap="round"/>; })()}
    {hot !== undefined && (() => { const [x, y] = pt(hot, r - 40); return <circle cx={x} cy={y} r={30} fill="none" stroke={C.ink} strokeWidth={5}/>; })()}
    <circle cx={cx} cy={cy} r={9} fill={C.fg}/>
  </svg>;
};
const ClockTask: React.FC = () => {
  const now = useTime();
  const h12 = interpolate(now, [at('ck2', 1), done('ck2', 3) + 0.6], [9, 14], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  const h97 = interpolate(now, [at('ck4', 2), done('ck4', 3)], [45, 116], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  return <Switch parts={[[0, <>
    <Text x={960} y={200} size={40} at={at('ck1', 0)}>the task: arithmetic…</Text>
    <Text x={960} y={260} size={34} color={C.dim} at={at('ck1', 1)}>…that you know from clocks</Text>
    <Clock cx={640} cy={600} r={260} n={12} at={at('ck1', 1)} hand={now >= at('ck2', 0) ? h12 : undefined}
      from={now >= at('ck2', 1) ? 9 : undefined} hot={now >= at('ck2', 4) ? 2 : undefined}/>
    <Text x={1380} y={430} size={44} at={at('ck2', 0)}>9 o'clock</Text>
    <Text x={1380} y={500} size={44} at={at('ck2', 1)}>+ 5 hours</Text>
    <Text x={1380} y={580} size={40} color={C.bad} at={at('ck2', 2)}><s>14 o'clock</s></Text>
    <Text x={1380} y={660} size={36} color={C.dim} at={at('ck2', 3)}>go round the face…</Text>
    <Text x={1380} y={730} size={52} weight={700} color={GOLD} at={at('ck2', 4)}>2 o'clock</Text>
    <Text x={1380} y={830} size={34} at={at('ck3', 0)}>past 12?</Text>
    <Text x={1380} y={885} size={34} color={GOLD} at={at('ck3', 1)}>wrap around, start again</Text>
  </>], [at('ck4', 0), <>
    <Text x={960} y={200} size={40} at={at('ck4', 0)}>our task: the same idea…</Text>
    <Text x={960} y={260} size={34} color={GOLD} at={at('ck4', 1)}>…with {P} positions instead of 12</Text>
    <Clock cx={560} cy={610} r={290} n={P} at={at('ck4', 1)} hand={now >= at('ck4', 2) ? h97 : undefined}
      from={now >= at('ck4', 2) ? 45 : undefined} hot={now >= at('ck5', 2) ? 19 : undefined} labels={[0, 19, 45, 71]}/>
    <Text x={1380} y={410} size={44} at={at('ck4', 2)}>45 + 71</Text>
    <Text x={1380} y={480} size={44} at={at('ck4', 3)}>= 116</Text>
    <Text x={1380} y={560} size={34} color={C.bad} at={at('ck5', 0)}>past {P}, so wrap around:</Text>
    <Text x={1380} y={630} size={44} at={at('ck5', 1)}>116 − {P}</Text>
    <Text x={1380} y={700} size={52} weight={700} color={GOLD} at={at('ck5', 2)}>= 19</Text>
    <Box x={1380} y={850} w={560} h={110} title="model sees: 45 + 71" size={36} at={at('ck6', 0)}/>
    <Text x={1380} y={950} size={36} color={GOLD} at={at('ck6', 1)}>must answer: 19</Text>
  </>]]}/>;
};

// ---------- 4 · questions ----------
const GRID = 97, CELL = 6.6, GX = 330, GY = 230;
const TRAIN_MASK = (() => { let s = 12345; return Array.from({length: GRID * GRID}, () => { s = (s * 1103515245 + 12345) & 0x7fffffff; return s / 0x7fffffff < D.train_frac; }); })();
const Questions: React.FC = () => {
  const now = useTime();
  const g = ramp(now, at('qs2', 0), 1.2);
  const split = ramp(now, at('qs3', 0), 1.0);
  const hidden = ramp(now, at('qs3', 2), 0.8);
  return <>
    <svg data-box="grid" style={{position: 'absolute', left: GX, top: GY}} width={GRID * CELL} height={GRID * CELL}>
      {g > 0 && TRAIN_MASK.map((tr, k) => {
        const i = k % GRID, j = Math.floor(k / GRID);
        if (j / GRID > g) return null;
        const col = split > 0 ? (tr ? alpha(C.accent, 0.4 + 0.6 * split) : alpha(BLUE, 0.15 + 0.55 * hidden)) : alpha(C.fg, 0.25);
        return <rect key={k} x={i * CELL} y={j * CELL} width={CELL - 0.8} height={CELL - 0.8} fill={col}/>;
      })}
    </svg>
    <Text x={GX + GRID * CELL / 2} y={GY - 40} size={28} color={C.dim} at={at('qs2', 0)}>first number: 0 … 96 →</Text>
    <Text x={1460} y={220} size={40} at={at('qs1', 0)}>how many questions?</Text>
    <Text x={1460} y={320} size={34} at={at('qs2', 1)}>each number: 0 to 96</Text>
    <Text x={1460} y={390} size={40} at={at('qs2', 2)}>97 × 97</Text>
    <Text x={1460} y={460} size={44} weight={700} color={GOLD} at={at('qs2', 3)}>{`= ${D.n_pairs.toLocaleString('en-US')}`}</Text>
    <Box x={1460} y={580} w={560} h={90} title={`35% practice: ${D.n_train.toLocaleString('en-US')}`} size={32} at={at('qs3', 0)}
      fill={alpha(C.accent, 0.5)} hot={[at('qs3', 1)]}/>
    <Box x={1460} y={690} w={560} h={90} title="65% hidden: new questions" size={32} at={at('qs3', 2)} fill={alpha(BLUE, 0.35)}
      hot={[at('qs3', 3)]}/>
    <Text x={1460} y={800} size={34} at={at('qs4', 0)}>the model: tiny</Text>
    <Text x={1460} y={850} size={30} color={C.dim} at={at('qs4', 1)}>{`${D.model.n_layer} layers`}</Text>
    <Text x={1460} y={895} size={30} color={C.dim} at={at('qs4', 2)}>each number is stored as…</Text>
    <Text x={1460} y={945} size={30} color={GOLD} at={at('qs4', 3)} hot={[at('qs4', 4)]}>{`…${D.model.d_model} learned values`}</Text>
    <Tag x={GX + 60} y={GY + GRID * CELL + 30} at={at('qs3', 0)}/>
  </>;
};

// ---------- 5-6 · accuracy chart ----------
const AX = 820, AY = 560, AW = 1180, AH = 560;
const ACC_XR: [number, number] = [0, 10400];
const PA = chartXY(AX, AY, AW, AH, ACC_XR, [0, 1.05]);
const AccChart: React.FC<{start: number; xmax: number; val: number; train: number; four?: number; marks?: {x: number; y: number; at: number; color?: string; text?: string; dx?: number; dy?: number}[]}> =
  ({start, xmax, val, train, four, marks = []}) => {
    const cut = (pts: [number, number][]) => pts.filter(p => p[0] <= xmax);
    return <LineChart x={AX} y={AY} w={AW} h={AH} xr={[0, xmax]} yr={[0, 1.05]} at={start} label="acc chart"
      xticks={xmax > 3000 ? [0, 2000, 4000, 6000, 8000, 10000] : [0, 400, 800, 1200, 1600, 2000]} fx={STEP}
      yticks={[0, 0.25, 0.5, 0.75, 1]} fy={pc} xlabel="training step" ylabel="accuracy"
      series={[{points: cut(TRAIN), color: GOLD, at: train, dur: 1.5}, {points: cut(VAL), color: BLUE, at: val, dur: 2.5},
        ...(four !== undefined ? [{points: cut(FOUR), color: GREEN, at: four, dur: 2, dash: '14 10'}] : [])]}
      marks={marks}/>;
  };
const P2 = chartXY(AX, AY, AW, AH, [0, 2000], [0, 1.05]);
const Legend: React.FC<{a: number; b: number}> = ({a, b}) => <>
  <Text x={1600} y={200} size={30} color={GOLD} at={a} label="leg t">— practice questions</Text>
  <Text x={1600} y={250} size={30} color={BLUE} at={b} label="leg v">— new questions</Text>
</>;
const Memorise: React.FC = () => <>
  <LineChart x={AX} y={AY} w={AW} h={AH} xr={[0, 2000]} yr={[0, 1.05]} at={at('mm1', 0)} label="acc chart"
    xticks={[0, 400, 800, 1200, 1600, 2000]} fx={STEP} yticks={[0, 0.25, 0.5, 0.75, 1]} fy={pc} xlabel="training step" ylabel="accuracy"
    series={[{points: TRAIN.filter(p => p[0] <= 400), color: GOLD, at: at('mm2', 1), dur: 1},
      {points: VAL.filter(p => p[0] <= 400), color: BLUE, at: at('mm3', 0), dur: 1}]}
    marks={[{x: 200, y: 1, at: at('mm2', 2), color: GOLD, text: '100%', dy: -20}, {x: 200, y: VAL[1][1], at: at('mm3', 1), color: BLUE, text: pc(VAL[1][1]), dy: 40}]}/>
  <Legend a={at('mm1', 1)} b={at('mm1', 2)}/>
  <Text x={AX} y={170} size={36} at={at('mm1', 0)} label="what">what happens during training</Text>
  <Text x={1700} y={420} size={36} color={GOLD} at={at('mm2', 0)} label="quick">very quickly…</Text>
  <Text x={1700} y={560} size={32} color={C.dim} at={at('mm3', 2)} label="likeA">like student A:</Text>
  <Text x={1700} y={610} size={32} color={C.dim} at={at('mm3', 3)} label="memo">memorised, no rule</Text>
  <Text x={1700} y={740} size={32} color={C.bad} at={at('mm4', 0)} label="stop">stop here?</Text>
  <Text x={1700} y={800} size={30} color={C.bad} at={at('mm4', 1)} label="cant">“it can't learn this”</Text>
</>;
const Grok: React.FC = () => <>
  <AccChart start={at('gk1', 0)} xmax={2000} train={at('gk1', 0)} val={at('gk2', 0)}
    marks={[{x: 600, y: MET[3].val_acc, at: at('gk2', 0), color: BLUE, text: 'wobble', dx: 18, dy: 34},
      {x: 1000, y: MET[5].val_acc, at: at('gk3', 2), color: BLUE, text: `${(MET[5].val_acc * 100).toFixed(1)}%`, dx: 18, dy: 40},
      {x: 1400, y: 1, at: at('gk4', 1), color: BLUE, text: '100%', dy: 40}]}/>
  <Legend a={at('gk1', 0)} b={at('gk1', 0)}/>
  <Text x={1700} y={420} size={36} weight={700} color={BLUE} at={at('gk1', 0)} label="kept">we kept training</Text>
  <Text x={1700} y={500} size={30} color={C.dim} at={at('gk2', 1)} label="then">then…</Text>
  <Text x={1700} y={600} size={30} at={at('gk4', 0)} label="by1400">by step 1,400:</Text>
  <Text x={1700} y={650} size={30} color={BLUE} at={at('gk4', 1)} label="all">every new question right</Text>
  <Text x={1700} y={760} size={30} color={C.dim} at={at('gk5', 0)} label="noextra">no extra examples</Text>
  <Text x={1700} y={810} size={30} at={at('gk5', 1)} label="unseen">unseen questions: right</Text>
  <Text x={1700} y={900} size={48} weight={700} color={BLUE} at={at('gk5', 2)} label="grok" hot={[at('gk5', 2) + 0.3]}>grokking</Text>
  <Pointer moves={[{at: at('gk3', 0), x: P2(600, 0.2)[0], y: P2(600, 0.2)[1], sweep: P2(1000, 0)[0] - P2(600, 0)[0]},
    {at: at('gk3', 1), x: P2(1000, 0.9)[0], y: P2(1000, 0.9)[1], ring: 40}, {at: at('gk3', 2), hide: true}]}/>
</>;

// ---------- 7 · circles ----------
const CIRC = D.circles;
const norm = (ci: typeof CIRC[number]) => {
  const r = Math.max(...ci.x.map((x, i) => Math.hypot(x, ci.y[i])));
  return ci.x.map((x, i) => [x / r, ci.y[i] / r] as [number, number]);
};
const NC = CIRC.map(norm);
const CirclePlot: React.FC<{cx: number; cy: number; R: number; t: number; labels?: number; at: number; turns?: number}> =
  ({cx, cy, R, t, labels = 0, at: a, turns = 0}) => {
    const now = useTime();
    const o = ramp(now, a, 0.6);
    const i0 = Math.floor(t), i1 = Math.min(NC.length - 1, i0 + 1), f = t - i0;
    const pts = NC[i0].map(([x, y], k) => [x + (NC[i1][k][0] - x) * f, y + (NC[i1][k][1] - y) * f]);
    return <svg data-box="circle plot" style={{position: 'absolute', left: cx - R - 40, top: cy - R - 40, opacity: o}} width={2 * R + 80} height={2 * R + 80}>
      <rect x={0} y={0} width={2 * R + 80} height={2 * R + 80} fill="none" stroke={C.line} strokeWidth={2} rx={12}/>
      {pts.map(([x, y], k) => <circle key={k} cx={R + 40 + x * R} cy={R + 40 - y * R} r={7} fill={C.accent} stroke={C.ink} strokeWidth={1.5}/>)}
      {labels > 0 && [0, 1, 2, 3].map(n => { const q = ramp(now, a + n * 0.4, 0.3) * (labels >= 1 ? 1 : 0);
        const [x, y] = pts[n]; return <g key={n} opacity={q}><circle cx={R + 40 + x * R} cy={R + 40 - y * R} r={14} fill={BLUE}/>
          <text x={R + 40 + x * R * 1.18} y={R + 40 - y * R * 1.18 + 12} textAnchor="middle" fontSize={34} fontWeight={700} fill={BLUE}
            fontFamily={C.font}>{n}</text></g>; })}
      {turns > 0 && (() => { const [x0, y0] = pts[0], [x1, y1] = pts[1];
        const a0 = Math.atan2(y0, x0), a1 = Math.atan2(y1, x1);
        return <path d={`M ${R + 40 + Math.cos(a0) * R * 0.55} ${R + 40 - Math.sin(a0) * R * 0.55} A ${R * 0.55} ${R * 0.55} 0 0 ${a1 > a0 ? 0 : 1} ${R + 40 + Math.cos(a1) * R * 0.55} ${R + 40 - Math.sin(a1) * R * 0.55}`}
          fill="none" stroke={C.bad} strokeWidth={6} opacity={turns}/>; })()}
    </svg>;
  };
const Inside: React.FC = () => {
  const now = useTime();
  const t = interpolate(now, [at('ci4', 3), at('ci5', 0), done('ci5', 2), done('ci6', 1) + 2],
    [0, 2, 3, NC.length - 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  const idx = Math.round(t);
  return <Switch parts={[[0, <>
    <Text x={960} y={260} size={44} weight={700} at={at('ci1', 0)}>what changed inside?</Text>
    <Text x={960} y={420} size={36} at={at('ci2', 0)}>each number is stored as 128 values:</Text>
    <Text x={960} y={500} size={36} mono color={GOLD} at={at('ci2', 1)}>45 → [0.31, −1.20, 0.07, 0.88, … ]</Text>
    <Tag x={1560} y={560} at={at('ci2', 1)}/>
    <Text x={960} y={680} size={36} at={at('ci3', 0)}>look for patterns:</Text>
    <Text x={960} y={740} size={36} color={C.dim} at={at('ci3', 1)}>how are the 97 numbers arranged?</Text>
  </>], [at('ci4', 0), <>
    <CirclePlot cx={560} cy={580} R={330} t={t} at={at('ci4', 0)}/>
    <Text x={560} y={170} size={30} color={C.dim} at={at('ci4', 0)} label="all97">all 97 numbers, one dot each</Text>
    <Text x={1400} y={230} size={56} weight={700} color={GOLD} at={at('ci4', 1)} label="stepno">{`step ${CIRC[idx].step.toLocaleString('en-US')}`}</Text>
    <Text x={1400} y={310} size={30} color={C.dim} at={at('ci4', 2)} label="angle">seen from one particular angle</Text>
    <Text x={1400} y={380} size={34} at={at('ci4', 3)} label="cloud">start: a random cloud</Text>
    <Text x={1400} y={450} size={34} color={BLUE} at={at('ci5', 1)} label="when">step 1,000: accuracy jumps…</Text>
    <Text x={1400} y={510} size={40} weight={700} color={GOLD} at={at('ci5', 2)} label="circ">…and a circle forms</Text>
    <Text x={1400} y={590} size={34} at={at('ci6', 0)} label="stays">it stays</Text>
    <Text x={1400} y={650} size={40} weight={700} at={at('ci6', 1)} label="clock">a clock face</Text>
    <LineChart x={1400} y={830} w={560} h={170} xr={[0, 10400]} yr={[0, 1.05]} at={at('ci7', 0)} label="dips"
      xticks={[0, 5000, 10000]} fx={STEP} yticks={[0, 1]} fy={pc}
      series={[{points: VAL, color: BLUE, at: at('ci7', 0), dur: 1.2}, {points: TRAIN, color: GOLD, at: at('ci8', 0), dur: 1.2, width: 3}]}
      marks={[{x: 3400, y: MET[17].val_acc, at: at('ci7', 1), color: C.bad, r: 9}, {x: 6400, y: MET[32].val_acc, at: at('ci7', 2), color: C.bad, r: 9}]}/>
    <Text x={1400} y={960} size={28} color={C.dim} at={at('ci8', 1)} label="burst">brief unstable bursts</Text>
    <Pointer moves={[{at: at('ci8', 2), x: 1400 - 280 + (3600 / 10400) * 560, y: 830 - 85, ring: 30}, {at: ends('ci8') + 0.3, hide: true}]}/>
  </>]]}/>;
};

// ---------- 8 · why a circle helps ----------
const WhyCircle: React.FC = () => {
  const now = useTime();
  return <>
    <CirclePlot cx={560} cy={580} R={330} t={NC.length - 1} at={at('wh1', 0)} labels={now >= at('wh2', 0) ? 1 : 0}
      turns={ramp(now, at('wh2', 4), 0.5)}/>
    <Text x={1400} y={210} size={40} weight={700} at={at('wh1', 0)}>why does a circle help?</Text>
    <Pointer moves={[{at: at('wh2', 3), x: 560, y: 580, ring: 120}, {at: at('wh2', 4), hide: true}]}/>
    <Text x={1400} y={320} size={34} color={BLUE} at={at('wh2', 0)}>0 → 1 → 2 → 3</Text>
    <Text x={1400} y={380} size={32} at={at('wh2', 1)}>each step of +1…</Text>
    <Text x={1400} y={430} size={32} at={at('wh2', 2)}>…the same turn</Text>
    <Text x={1400} y={490} size={32} color={C.bad} at={at('wh2', 4)}>{`a turn of ${D.k_main} steps…`}</Text>
    <Text x={1400} y={540} size={32} color={C.bad} at={at('wh2', 5)}>{`…out of ${P} in a full circle`}</Text>
    <Text x={1400} y={620} size={34} at={at('wh3', 0)}>adding numbers = adding turns</Text>
    <Text x={1400} y={675} size={32} color={C.dim} at={at('wh3', 1)}>turn by the first number,</Text>
    <Text x={1400} y={725} size={32} color={C.dim} at={at('wh3', 2)}>then by the second</Text>
    <Text x={1400} y={800} size={34} at={at('wh4', 0)}>past 97?</Text>
    <Text x={1400} y={850} size={34} at={at('wh4', 1)}>just go round again</Text>
    <Text x={1400} y={920} size={40} weight={700} color={GOLD} at={at('wh4', 2)}>wrap-around for free</Text>
  </>;
};

// ---------- 9 · frequencies ----------
const SPEC = D.spectrum_trajectory;
const FX = 960, FY = 640, FW = 1500, FH = 420;
const Spectrum: React.FC<{t: number; at: number; hot: number}> = ({t, at: a, hot}) => {
  const now = useTime();
  const o = ramp(now, a, 0.5);
  const i0 = Math.floor(t), i1 = Math.min(SPEC.length - 1, i0 + 1), f = t - i0;
  const vals = SPEC[i0].spectrum.map((v, k) => v + (SPEC[i1].spectrum[k] - v) * f);
  const bw = FW / 48;
  return <div data-box="spectrum" style={{position: 'absolute', left: FX - FW / 2, top: FY - FH / 2, width: FW, height: FH, opacity: o}}>
    <svg width={FW} height={FH} style={{overflow: 'visible'}}>
      <line x1={0} y1={FH} x2={FW} y2={FH} stroke={C.fg} strokeWidth={3}/>
      {vals.map((v, k) => { const freq = k + 1; const top = TOP5.includes(freq); const h = Math.min(1, v / 0.2) * FH;
        return <g key={k}><rect x={k * bw + 3} y={FH - h} width={bw - 6} height={h} fill={top && hot > 0 ? alpha(C.accent, 0.4 + 0.6 * hot) : alpha(C.fg, 0.35)}
          stroke={top && hot > 0 ? C.ink : 'none'} strokeWidth={2}/>
          {(top && hot > 0) && <text x={k * bw + bw / 2} y={FH - h - 14} textAnchor="middle" fontSize={28} fontWeight={700} fill={C.ink}
            fontFamily={C.font} opacity={hot}>{freq}</text>}</g>; })}
      {[1, 12, 24, 36, 48].map(fq => <text key={fq} x={(fq - 0.5) * bw} y={FH + 38} textAnchor="middle" fontSize={28} fill={C.dim} fontFamily={C.font}>{fq}</text>)}
      <text x={FW} y={FH + 80} textAnchor="end" fontSize={28} fill={C.dim} fontFamily={C.font}>frequency: turns around the circle per 97 numbers</text>
      <text x={0} y={-20} fontSize={28} fill={C.dim} fontFamily={C.font}>share of the numbers' storage</text>
    </svg>
  </div>;
};
const Freqs: React.FC = () => {
  const now = useTime();
  const t = interpolate(now, [at('fq4', 0), done('fq4', 4) + 1], [0, SPEC.length - 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  const idx = Math.round(t);
  const hot = ramp(now, at('fq4', 1), 0.6);
  return <Switch parts={[[0, <>
    <Text x={960} y={220} size={40} at={at('fq1', 0)}>not one circle…</Text>
    <Text x={960} y={290} size={40} color={GOLD} at={at('fq1', 1)}>…several,</Text>
    <Text x={960} y={350} size={34} color={C.dim} at={at('fq1', 2)}>each turning at its own speed</Text>
    <Text x={560} y={500} size={40} weight={700} at={at('fq2', 0)}>speed 1</Text>
    <Text x={560} y={560} size={34} at={at('fq2', 1)}>once round, over all 97</Text>
    <Text x={1360} y={500} size={40} weight={700} at={at('fq2', 2)}>speed 11</Text>
    <Text x={1360} y={560} size={34} at={at('fq2', 2) + 0.4}>eleven times round</Text>
    <Text x={960} y={720} size={48} weight={700} color={GOLD} at={at('fq2', 3)} hot={[at('fq2', 3) + 0.3]}>speeds = frequencies</Text>
  </>], [at('fq3', 0), <>
    <Spectrum t={t} at={at('fq3', 0)} hot={hot}/>
    <Text x={960} y={190} size={36} at={at('fq3', 0)} label="sp t">how storage is shared between frequencies</Text>
    <Text x={1550} y={260} size={40} weight={700} color={GOLD} at={at('fq3', 1)} label="sp step">{`step ${SPEC[idx].step.toLocaleString('en-US')}`}</Text>
    <Text x={400} y={260} size={30} color={C.dim} at={at('fq3', 2)} label="even">start: spread evenly</Text>
    <Text x={400} y={310} size={30} color={C.dim} at={at('fq3', 3)} label="nopat">no pattern</Text>
    <Text x={420} y={960} size={34} at={at('fq5', 0)} label="tog0">together, these five:</Text>
    <Text x={960} y={960} size={34} at={at('fq5', 1)} label="tog">{`${pc(MET[0].fourier_top5_frac)} at the start`}</Text>
    <Text x={1460} y={960} size={34} weight={700} color={GOLD} at={at('fq5', 2)} label="tog2">{`→ ${pc(MET[MET.length - 1].fourier_top5_frac)} at the end`}</Text>
    <Pointer moves={TOP5.map((fq, i) => ({at: at('fq4', 2 + i > 6 ? 6 : 2 + i), x: FX - FW / 2 + (fq - 0.5) * (FW / 48), y: FY + FH / 2 + 10, ring: 26}))
      .concat([{at: at('fq5', 0), hide: true}] as any)}/>
  </>]]}/>;
};

// ---------- 10 · ablation ----------
const Ablation: React.FC = () => <>
  <Text x={960} y={190} size={40} weight={700} at={at('ab1', 0)}>are the circles really used?</Text>
  <Text x={960} y={250} size={32} color={C.dim} at={at('ab1', 1)}>test it directly:</Text>
  <Text x={1360} y={250} size={32} color={GOLD} at={at('ab1', 2)}>edit the stored numbers</Text>
  <Bars x={960} y={640} w={1500} h={560} max={1} format={pc} label="ablation bars" at={at('ab2', 0)} data={[
    {label: 'intact', value: AB.baseline_val_acc, at: at('ab2', 1), color: BLUE},
    {label: 'remove the 5 main', value: AB.top5_input_only.remove_key_val_acc, at: at('ab3', 2), color: C.bad},
    {label: 'remove 5 random', value: AB.top5_input_only.remove_random_val_acc_mean, at: at('ab4', 1), color: BLUE},
    {label: 'keep only 8 of 48', value: AB.key80_input_only.keep_only_key_val_acc, at: at('ab5', 2), color: GOLD}]}/>
  <Text x={960} y={320} size={30} color={C.bad} at={at('ab3', 1)}>{`removed from the stored numbers: ${TOP5.join(', ')}`}</Text>
  <Text x={960} y={950} size={30} color={C.dim} at={at('ab3', 3)}>{`guessing: 1 in ${P} ≈ 1%`}</Text>
  <Pointer moves={[{at: at('ab3', 0), x: 772, y: 900, ring: 50}, {at: at('ab3', 2), hide: true},
    {at: at('ab4', 0), x: 1147, y: 900, ring: 50}, {at: at('ab4', 1), hide: true},
    {at: at('ab5', 0), x: 1522, y: 900, ring: 50}, {at: at('ab5', 1), x: 1522, y: 900, ring: 30}, {at: at('ab5', 2), hide: true},
    {at: at('ab5', 3), x: 1522, y: 420, ring: 70}, {at: ends('ab5') + 0.3, hide: true}]}/>
</>;

// ---------- 11 · why sudden ----------
const Sudden: React.FC = () => <>
  <AccChart start={at('sd1', 0)} xmax={2000} train={at('sd1', 0)} val={at('sd1', 0)} four={at('sd3', 0)}
    marks={[{x: 200, y: MET[1].fourier_top5_frac, at: at('sd4', 1), color: GREEN, text: pc(MET[1].fourier_top5_frac), dx: 10, dy: 44},
      {x: 800, y: MET[4].fourier_top5_frac, at: at('sd4', 2), color: GREEN, text: pc(MET[4].fourier_top5_frac), dx: 10, dy: 44},
      {x: 1000, y: MET[5].val_acc, at: at('sd4', 3), color: BLUE}]}/>
  <Text x={1660} y={200} size={34} at={at('sd1', 0)} label="why">why so sudden?</Text>
  <Text x={1660} y={250} size={28} color={C.dim} at={at('sd1', 1)} label="after">after memorising first</Text>
  <Text x={1660} y={340} size={30} at={at('sd2', 0)} label="dunno">we don't fully know…</Text>
  <Text x={1660} y={390} size={30} color={GREEN} at={at('sd2', 1)} label="clue">…but there's a clue</Text>
  <Text x={1660} y={470} size={28} color={GREEN} at={at('sd3', 0)} label="dash">- - the 5 main frequencies'</Text>
  <Text x={1660} y={510} size={28} color={GREEN} at={at('sd3', 1)} label="dash2">share of storage</Text>
  <Text x={1660} y={600} size={28} at={at('sd4', 0)} label="grow">growing while it memorised</Text>
  <Text x={1660} y={650} size={28} color={C.dim} at={at('sd5', 0)} label="during">during training:</Text>
  <Box x={1660} y={735} w={420} h={96} title="weight decay" size={36} at={at('sd5', 1)} hot={[at('sd5', 2), at('sd5', 3)]}/>
  <Text x={1660} y={815} size={28} color={C.dim} at={at('sd5', 4)} label="rthink">researchers think it favours…</Text>
  <Text x={1660} y={855} size={28} color={GOLD} at={at('sd5', 5)} label="favours">…the compact rule</Text>
  <Text x={1660} y={895} size={28} color={C.dim} at={at('sd5', 6)} label="bulky">over a bulky list,</Text>
  <Text x={1660} y={935} size={28} at={at('sd5', 7)} label="takes">until it takes over</Text>
</>;

// ---------- 12 · summary ----------
const Summary: React.FC = () => {
  const pts: [string, number, number[]][] = [
    [`Clock arithmetic with ${P} positions; 35% of questions shown.`, at('sm1', 1), [at('sm1', 2), at('sm1', 3)]],
    ['Step 200: practice questions memorised, new ones failed.', at('sm2', 0), [at('sm2', 1)]],
    ['Steps 600–1,000: new questions suddenly right. Grokking.', at('sm3', 0), [at('sm3', 1), at('sm3', 2)]],
    ['Inside: numbers on circles; adding = turning.', at('sm4', 0), [at('sm4', 1)]],
    ['Remove 5 of 48 frequencies: broken. Keep 8: works.', at('sm5', 0), [at('sm5', 1)]],
  ];
  return <>
    <Text x={960} y={200} size={44} weight={700} at={at('sm1', 0)}>To sum up</Text>
    {pts.map(([s, a, hot], i) => <Text key={i} x={200} y={330 + i * 110} size={40} align="left" at={a} hot={hot} label={`s${i}`}>{s}</Text>)}
  </>;
};

export const Scenes: React.FC = () => <>
  <Section id="in1"><Intro/></Section>
  <Section id="st1"><Students/></Section>
  <Section id="ck1"><ClockTask/></Section>
  <Section id="qs1"><Questions/></Section>
  <Section id="mm1"><Memorise/></Section>
  <Section id="gk1"><Grok/></Section>
  <Section id="ci1"><Inside/></Section>
  <Section id="wh1"><WhyCircle/></Section>
  <Section id="fq1"><Freqs/></Section>
  <Section id="ab1"><Ablation/></Section>
  <Section id="sd1"><Sudden/></Section>
  <Section id="sm1"><Summary/></Section>
</>;
