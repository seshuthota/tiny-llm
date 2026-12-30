import React from 'react';
import {interpolate} from 'remotion';
import {Arrow, Bars, Box, C, Pointer, Section, Text, alpha, at, done, ends, ramp, useTime} from './kit';
import D from './data.json';

// Every number here comes from data.json, extracted from scripts/videos/data/induction.json
// (runs/local-24m-py20-s42, head L4H2; ablation from results/extension/followups.json).

// ---------- shared pieces ----------
const pct = (v: number) => (v >= 0.1 ? `${Math.round(v * 100)}%` : v >= 0.01 ? `${(v * 100).toFixed(1)}%` : `${(v * 100).toFixed(2)}%`);
const show = (t: string) => t.replace(/^ /, '') || '·';

/** x centres and widths of a row of token boxes, centred on cx. */
function rowLayout(tokens: string[], cx: number, size: number, gap = 10) {
  const ws = tokens.map(t => Math.max(size * 1.6, show(t).length * size * 0.62 + 28));
  const total = ws.reduce((a, b) => a + b, 0) + gap * (tokens.length - 1);
  let x = cx - total / 2;
  const xs = ws.map(w => { const c = x + w / 2; x += w + gap; return c; });
  return {xs, ws};
}

const Tok: React.FC<{x: number; y: number; w: number; t: string; size: number; at?: number; hot?: number[];
  color?: string; dim?: number; fill?: string}> = ({x, y, w, t, size, at: a, hot, color, dim, fill}) => (
  <Box x={x} y={y} w={w} h={size * 1.8} size={size} at={a} hot={hot} color={color} dim={dim} fill={fill}
    label={`tok ${t}@${Math.round(x)},${Math.round(y)}`}
    title={<span style={{fontFamily: C.mono, fontWeight: 400}}>{show(t)}</span>}/>
);

const TOK = D.tokens as string[];
const ROW1 = TOK.slice(0, 14), ROW2 = TOK.slice(14);
const TS = 36;
const L1 = rowLayout(ROW1, 960, TS), L2 = rowLayout(ROW2, 960, TS);
const tokX = (i: number) => (i < 14 ? L1.xs[i] : L2.xs[i - 14]);

const Sentence: React.FC<{y1: number; y2: number; at?: number; stagger?: number; hot?: Record<number, number[]>}> =
  ({y1, y2, at: a, stagger = 0.04, hot = {}}) => <>
    {ROW1.map((t, i) => <Tok key={i} x={L1.xs[i]} y={y1} w={L1.ws[i]} t={t} size={TS}
      at={a === undefined ? undefined : a + i * stagger} hot={hot[i]}/>)}
    {ROW2.map((t, i) => <Tok key={i + 14} x={L2.xs[i]} y={y2} w={L2.ws[i]} t={t} size={TS}
      at={a === undefined ? undefined : a + (i + 14) * stagger} hot={hot[i + 14]}/>)}
  </>;

const Tag: React.FC<{x: number; y: number; at?: number}> = ({x, y, at: a}) => (
  <Text x={x} y={y} size={28} color={C.dim} at={a} label="illustration tag"><i>illustration</i></Text>
);

/** A heat map of attention: rows look, columns are looked at. */
const Heat: React.FC<{grid: number[][]; x: number; y: number; cell: number; at?: number; labels?: string[]}> =
  ({grid, x, y, cell, at: a, labels}) => {
    const now = useTime();
    const o = a === undefined ? 1 : ramp(now, a, 0.6);
    const n = grid.length;
    return (
      <div data-box="attention grid" style={{position: 'absolute', left: x - (n * cell) / 2, top: y - (n * cell) / 2,
        width: n * cell, height: n * cell, opacity: o}}>
        <svg width={n * cell} height={n * cell} style={{overflow: 'visible'}}>
          {grid.map((r, i) => r.map((v, j) => (
            <rect key={`${i}-${j}`} x={j * cell} y={i * cell} width={cell - 2} height={cell - 2}
              fill={j > i ? '#F4F4F4' : alpha(C.fg, Math.min(1, Math.sqrt(v)))}/>
          )))}
          {labels && labels.map((t, j) => (
            <text key={j} x={j * cell + cell / 2} y={-10} fontSize={20} fontFamily={C.mono} fill={C.dim}
              transform={`rotate(-55 ${j * cell + cell / 2} -10)`}>{show(t)}</text>
          ))}
        </svg>
      </div>
    );
  };

/** Show one part of a section, then the next, each from its start time. */
function Switch({parts}: {parts: [number, React.ReactNode][]}) {
  const now = useTime();
  let k = 0;
  parts.forEach(([t], i) => { if (now >= t) k = i; });
  const next = parts[k + 1]?.[0];
  const fade = next === undefined ? 1 : 1 - ramp(now, next - 0.35, 0.35);
  return <div style={{position: 'absolute', inset: 0, opacity: fade}}>{parts[k][1]}</div>;
}

// ---------- 1 · intro ----------
const Intro: React.FC = () => <>
  <Text x={960} y={230} size={78} weight={700} at={at('in1', 0)}>What is an induction head?</Text>
  <Text x={960} y={330} size={40} color={C.dim} at={at('in1', 1)}>one of the first tricks a language model learns</Text>
  <Text x={960} y={440} size={42} at={at('in1', 2)} label="example">“… a dog named <b>Fizzlewick</b>. Yesterday I took <b>Fizz…</b>”</Text>
  <Arrow from={[1290, 480]} to={[820, 480]} bend={-0.15} at={at('in1', 2) + 0.7} color={C.ink}/>
  <Box x={960} y={610} w={520} h={110} title="an induction head" size={44} at={at('in2', 0)} hot={[at('in2', 0) + 0.5]}/>
  <Text x={960} y={730} size={32} color={C.dim} at={at('in3', 0)}>step by step:</Text>
  <Box x={460} y={830} w={420} h={100} title="the basics" size={36} at={at('in3', 1)}/>
  <Arrow from={[680, 830]} to={[740, 830]} at={at('in3', 2)}/>
  <Box x={960} y={830} w={420} h={100} title="inside a real model" size={36} at={at('in3', 2)}/>
  <Arrow from={[1180, 830]} to={[1240, 830]} at={at('in3', 3)}/>
  <Box x={1460} y={830} w={420} h={100} title="watch it appear" size={36} at={at('in3', 3)}/>
</>;

// ---------- 2 · next token ----------
const TOP = (D.next_word.top as [string, number][]).slice(0, 6);
const BX = 960, BW = 1300, slot = BW / 6, barX = (i: number) => BX - BW / 2 + slot * i + slot / 2;
const NextToken: React.FC = () => <>
  <Box x={960} y={260} w={420} h={130} title="language model" size={44} at={at('lm1', 0)} hot={[at('lm2', 2) + 0.2]}/>
  <Box x={400} y={260} w={400} h={100} title="some text" size={36} at={at('lm2', 0)}/>
  <Arrow from={[602, 260]} to={[745, 260]} at={at('lm2', 0) + 0.3}/>
  <Arrow from={[1172, 260]} to={[1315, 260]} at={at('lm2', 1)}/>
  <Box x={1520} y={260} w={400} h={100} title="next token?" size={36} at={at('lm2', 1)}/>
  <Text x={960} y={400} size={30} color={C.dim} at={at('lm3', 0)}>real output of our 24M model</Text>
  <Text x={960} y={470} size={46} at={at('lm3', 1)} label="prompt">“Yesterday I walked my dog to the ___”</Text>
  <Bars x={BX} y={720} w={BW} h={340} at={at('lm3', 2)} stagger={0.15} format={pct}
    data={TOP.map(([t, p]) => ({label: show(t), value: p}))}/>
  <Pointer moves={[{at: at('lm4', 0), x: barX(0), y: 620, ring: 70},
    {at: at('lm4', 1), x: (barX(1) + barX(3)) / 2, y: 830, sweep: slot * 2.6},
    {at: at('lm4', 2), x: (barX(4) + barX(5)) / 2, y: 830, sweep: slot * 1.6}]}/>
</>;
const Training: React.FC = () => <>
  <Text x={960} y={360} size={52} at={at('lm5', 0)} weight={700}>hundreds of millions of examples</Text>
  <Text x={960} y={480} size={40} color={C.dim} at={at('lm5', 1)}>after each one: a tiny nudge towards better guesses</Text>
  <Arrow from={[760, 600]} to={[1160, 600]} at={at('lm5', 1) + 0.4} color={C.ink}/>
</>;

// ---------- 3 · tokens ----------
const Tokens: React.FC = () => {
  const ex: [string, string[]][] = [['dog', [' dog']], ['neighbour', [' neighb', 'our']], ['Fizzlewick', [' F', 'izz', 'le', 'w', 'ick']]];
  return <>
    <Text x={960} y={230} size={52} at={at('tk1', 0)}>not whole words, but <b>tokens</b></Text>
    {ex.map(([w, toks], k) => {
      const y = 400 + k * 150;
      const L = rowLayout(toks, 1180, 40);
      const a = at('tk2', k === 0 ? 1 : 2) + (k === 2 ? 0.9 : 0);
      return <React.Fragment key={w}>
        <Text x={560} y={y} size={44} at={at('tk2', 0) + k * 0.25}>{w}</Text>
        <Arrow from={[740, y]} to={[860, y]} at={a}/>
        {toks.map((t, i) => <Tok key={i} x={L.xs[i]} y={y} w={L.ws[i]} t={t} size={40} at={a + i * 0.12}/>)}
      </React.Fragment>;
    })}
    <Text x={1500} y={400} size={30} color={C.dim} at={at('tk2', 1) + 0.5}>common: 1 token</Text>
    <Text x={1580} y={700} size={30} color={C.dim} at={at('tk2', 2) + 1.4}>rare: several</Text>
  </>;
};
const TokenSentence: React.FC = () => {
  const names = [8, 9, 10, 11, 12, 19, 20, 21, 22, 23];
  const hot: Record<number, number[]> = {};
  names.forEach(i => { hot[i] = [at('tk4', 0) + 0.3, at('tk4', 3) + 0.2]; });
  return <>
    <Text x={960} y={230} size={38} color={C.dim} at={at('tk3', 0)}>a test sentence, as our model sees it</Text>
    <Sentence y1={400} y2={560} at={at('tk3', 0)} hot={hot}/>
    <Text x={960} y={700} size={36} at={at('tk4', 1)}>made up: almost surely never seen in training</Text>
    <Text x={960} y={790} size={40} weight={700} color={C.ink} at={at('tk4', 3)}>5 tokens: <span style={{fontFamily: C.mono}}>F | izz | le | w | ick</span></Text>
    <Pointer moves={[{at: at('tk4', 2), x: (tokX(8) + tokX(12)) / 2, y: 445, sweep: tokX(12) - tokX(8) + 60}, {at: at('tk4', 3), hide: true},
      {at: at('tk5', 0), x: 960, y: 445, sweep: 1150}, {at: at('tk5', 0) + 2.0, x: 960, y: 605, sweep: 760},
      {at: ends('tk5') + 0.4, hide: true}]}/>
  </>;
};

// ---------- 4 · puzzle ----------
const P = D.p_true as number[];
const NAME = [' F', 'izz', 'le', 'w', 'ick'];
const NL = rowLayout(NAME, 1200, 54, 16);
const Puzzle: React.FC = () => {
  const rowA = 360, rowB = 650;
  // probability of each piece of the name, given everything before it (positions 8..12 and 19..23)
  const pa = [8, 9, 10, 11, 12].map(i => P[i - 1]), pb = [19, 20, 21, 22, 23].map(i => P[i - 1]);
  return <>
    <Text x={960} y={200} size={44} weight={700} at={at('pz1', 0)}>how likely was each piece of the name?</Text>
    <Text x={180} y={rowA} size={34} align="left" at={at('pz2', 0)} label="ctxA"><b>1st time</b> <span style={{color: C.dim}}>“…a dog named”</span></Text>
    {NAME.map((t, i) => <Tok key={i} x={NL.xs[i]} y={rowA} w={NL.ws[i]} t={t} size={54} at={at('pz2', 0) + 0.3 + i * 0.1}
      hot={i === 1 ? [at('pz2', 4)] : []}/>)}
    {NAME.map((_, i) => <Text key={i} x={NL.xs[i]} y={rowA + 90} size={32} color={i === 0 ? C.dim : C.bad}
      at={i === 1 ? at('pz2', 3) : at('pz2', 1) + i * 0.15} label={`pa${i}`}>{pct(pa[i])}</Text>)}
    <Text x={180} y={rowB} size={34} align="left" at={at('pz3', 0)} label="ctxB"><b>2nd time</b> <span style={{color: C.dim}}>“…Yesterday I took”</span></Text>
    {NAME.map((t, i) => <Tok key={i} x={NL.xs[i]} y={rowB} w={NL.ws[i]} t={t} size={54} at={at('pz3', 0) + 0.3 + i * 0.1}/>)}
    {NAME.map((_, i) => <Text key={i} x={NL.xs[i]} y={rowB + 90} size={36} weight={700} color={i === 0 ? C.dim : C.good}
      at={i === 1 ? at('pz3', 2) : i === 0 ? at('pz3', 1) : at('pz3', 3) + (i - 2) * 0.25}
      hot={i === 1 ? [at('pz3', 2) + 0.4] : []} label={`pb${i}`}>{pct(pb[i])}</Text>)}
    <Pointer moves={[{at: at('pz2', 2), x: NL.xs[0], y: rowA, ring: 60}, {at: at('pz2', 3), x: NL.xs[1], y: rowA + 90, ring: 60},
      {at: at('pz3', 1), x: NL.xs[0], y: rowB, ring: 60}, {at: at('pz3', 2), x: NL.xs[1], y: rowB + 90, ring: 60},
      {at: at('pz3', 4), x: (NL.xs[2] + NL.xs[4]) / 2, y: rowB + 110, sweep: NL.xs[4] - NL.xs[2] + 80}, {at: at('pz4', 0), hide: true}]}/>
    <Text x={960} y={830} size={42} at={at('pz4', 0)} weight={700} color={C.ink}>a name seen earlier can be copied</Text>
    <Text x={960} y={900} size={40} at={at('pz4', 1)} hot={[at('pz4', 1) + 0.5]}>but how?</Text>
  </>;
};

// ---------- 5 · attention ----------
const Attention: React.FC = () => {
  const now = useTime();
  const cur = 19;
  const targets: [number, number][] = [[18, 5], [17, 3], [9, 12], [6, 4], [0, 3]];
  const grow = ramp(now, at('at2', 2), 1.0);
  return <>
    <Text x={960} y={200} size={56} weight={700} at={at('at1', 1)}>attention</Text>
    <Sentence y1={400} y2={640} at={at('at1', 0)} stagger={0.02} hot={{[cur]: [at('at2', 0) + 0.3]}}/>
    {targets.map(([j, w], k) => {
      const row = j < 14 ? 0 : 1;
      return <Arrow key={j} from={[tokX(cur), 605]} to={[tokX(j), row === 0 ? 437 : 605]} bend={row === 0 ? 0.1 : 0.45}
        width={2 + (w - 2) * grow} color={C.ink} at={at('at2', 1) + k * 0.25}/>;
    })}
    <Tag x={1700} y={200} at={at('at2', 1)}/>
    <Text x={960} y={800} size={36} color={C.dim} at={at('at3', 1)}>thicker arrow = more attention</Text>
    <Pointer moves={[{at: at('at3', 0), x: tokX(cur), y: 640, ring: 50}, {at: at('at3', 1), x: (tokX(cur) + tokX(9)) / 2, y: 470, ring: 50},
      {at: ends('at3'), hide: true}]}/>
  </>;
};
const Heads: React.FC = () => {
  const now = useTime();
  const hx = (h: number) => 1060 + h * 92, hy = (l: number) => 250 + l * 64;
  return <>
    <Text x={420} y={330} size={40} at={at('at4', 0)}>attention <b>heads</b></Text>
    <Text x={420} y={420} size={34} color={C.dim} at={at('at4', 1)}>side by side</Text>
    <Text x={420} y={510} size={34} color={C.dim} at={at('at4', 2)} label="habit">each with its own habit</Text>
    <Text x={420} y={650} size={38} at={at('at4', 3)}>10 layers × 8 heads</Text>
    <Text x={420} y={740} size={48} weight={700} color={C.ink} at={at('at4', 4)}>= 80 heads</Text>
    {Array.from({length: 80}, (_, k) => {
      const l = Math.floor(k / 8), h = k % 8;
      const a = l === 0 ? (h === 0 ? at('at4', 0) : at('at4', 1) + h * 0.06) : at('at4', 3) + l * 0.1;
      const o = ramp(now, a, 0.4);
      const habit = ramp(now, at('at4', 2), 0.5) * (l === 0 ? 1 : 0);
      const glow = Math.max(0, Math.sin(Math.PI * Math.min(1, Math.max(0, (now - at('at4', 4)) / 0.9))));
      return <div key={k} data-box={`head ${k}`} style={{position: 'absolute', left: hx(h) - 38, top: hy(l) - 24, width: 76, height: 48,
        boxSizing: 'border-box', borderRadius: 8, border: `3px solid ${C.line}`, opacity: o,
        background: glow > 0.05 ? alpha(C.accent, glow) : C.panel}}>
        {habit > 0 && <svg width={70} height={42} style={{opacity: habit}}>
          <line x1={8} y1={34} x2={20 + h * 6} y2={8} stroke={C.ink} strokeWidth={3}/></svg>}
      </div>;
    })}
  </>;
};

// ---------- 6 · induction rule ----------
const Rule: React.FC = () => {
  const toks = ['…', 'A', 'B', '…', '…', 'A', '?'];
  const xs = toks.map((_, i) => 420 + i * 180);
  const y = 500;
  return <>
    <Text x={960} y={200} size={48} weight={700} at={at('ir1', 0)}>an induction head</Text>
    <Text x={960} y={270} size={36} color={C.dim} at={at('ir1', 1)}>one particular habit</Text>
    {toks.map((t, i) => <Box key={i} x={xs[i]} y={y} w={130} h={100} size={46} title={t}
      color={t === 'A' ? C.ink : C.line} at={at('ir1', 1) + i * 0.08}
      hot={t === 'A' ? [at('ir2', 0) + 0.4] : t === 'B' ? [at('ir3', 0) + 0.6] : []}/>)}
    <Arrow from={[xs[5], y + 55]} to={[xs[1], y + 55]} bend={-0.2} color={C.dim} width={4} at={at('ir2', 0)}/>
    <Text x={(xs[1] + xs[5]) / 2} y={y + 200} size={30} color={C.dim} at={at('ir2', 0) + 0.5}>1. find the earlier A</Text>
    <Arrow from={[xs[5], y - 55]} to={[xs[2], y - 55]} bend={0.25} color={C.ink} width={8} at={at('ir3', 0)}/>
    <Text x={(xs[1] + xs[5]) / 2} y={y + 255} size={30} color={C.ink} at={at('ir3', 0) + 0.5}>2. look at what came after it</Text>
    <Text x={xs[6]} y={y + 100} size={36} weight={700} color={C.ink} at={at('ir4', 0)}>→ B</Text>
    <Pointer moves={[{at: at('ir4', 1), x: xs[6], y: y, ring: 75}, {at: at('ir4', 2), hide: true}]}/>
    <Text x={960} y={880} size={52} weight={700} at={at('ir4', 2)} hot={[at('ir4', 2) + 1.0]}>A B … A  →  guess B</Text>
  </>;
};
const RealHead: React.FC = () => {
  const now = useTime();
  const row = D.attn_row as number[];
  return <>
    <Text x={960} y={200} size={40} at={at('ir5', 0)}>real attention of one head, at the second “F”</Text>
    <Text x={960} y={265} size={36} weight={700} color={C.ink} at={at('ir5', 1)} hot={[at('ir5', 1) + 0.3]}>layer 4, head 2</Text>
    <Sentence y1={540} y2={760} at={at('ir5', 0)} stagger={0.02} hot={{19: [at('ir5', 2) + 0.2], 9: [at('ir5', 3) + 0.6], 8: [at('ir5', 4) + 0.3]}}/>
    {ROW1.map((_, i) => {
      const h = 150 * row[i] * ramp(now, at('ir5', 3), 0.8);
      return h > 1 ? <div key={i} data-box={`bar ${i}`} style={{position: 'absolute', left: L1.xs[i] - 22, top: 500 - h,
        width: 44, height: h, background: C.accent, borderRadius: 4}}/> : null;
    })}
    <Arrow from={[tokX(19), 725]} to={[tokX(9), 575]} bend={0.15} width={10} color={C.ink} at={at('ir5', 3)}/>
    <Text x={tokX(9) + 220} y={380} size={44} weight={700} color={C.ink} at={at('ir5', 3) + 0.5}>{pct(row[9])} → “izz”</Text>
    <Text x={960} y={880} size={42} at={at('ir5', 5)} hot={[at('ir5', 5) + 0.4]}>exactly the induction rule</Text>
  </>;
};

// ---------- 7 · gibberish ----------
const RAND = D.random as string[];
const RL = rowLayout(RAND.slice(0, 8), 1050, 32, 14);
const Gibberish: React.FC = () => <>
  <Text x={960} y={200} size={46} weight={700} at={at('rg1', 0)}>is it really copying?</Text>
  <Text x={960} y={290} size={36} color={C.dim} at={at('rg2', 0)} out={at('rg2', 1)}>real words: meaning or spelling could help</Text>
  <Text x={960} y={290} size={36} weight={700} color={C.ink} at={at('rg2', 1) + 0.3}>a cleaner test: random tokens</Text>
  {RAND.slice(0, 8).map((t, i) => <Tok key={i} x={RL.xs[i]} y={450} w={RL.ws[i]} t={t} size={32} at={at('rg3', 0) + i * 0.1}/>)}
  {RAND.slice(8).map((t, i) => <Tok key={i + 8} x={RL.xs[i]} y={690} w={RL.ws[i]} t={t} size={32} at={at('rg4', 0) + i * 0.1}/>)}
  <Text x={60} y={450} size={30} align="left" at={at('rg4', 1)} label="first">1st time</Text>
  <Text x={60} y={500} size={28} align="left" color={C.bad} at={at('rg4', 2)} label="unpred">unpredictable</Text>
  <Text x={60} y={690} size={30} align="left" at={at('rg5', 0)} label="second">2nd time</Text>
  <Text x={60} y={740} size={28} align="left" color={C.good} at={at('rg5', 1)} label="pred">predictable</Text>
  {RAND.slice(8, 15).map((_, i) => <Arrow key={i} from={[RL.xs[i], 655]} to={[RL.xs[i + 1], 487]}
    color={C.ink} width={4} at={at('rg5', 2) + i * 0.15}/>)}
  <Pointer moves={[{at: at('rg3', 1), x: 1050, y: 495, sweep: 1500}, {at: at('rg4', 1), x: 130, y: 450, ring: 70},
    {at: at('rg5', 3), x: 1050, y: 735, sweep: 1500}, {at: at('rg5', 4), hide: true}]}/>
  <Text x={960} y={860} size={40} at={at('rg5', 4)} hot={[at('rg5', 4) + 0.4]}>success here can only come from copying</Text>
</>;

// ---------- 8 · the head on gibberish ----------
const TLN = D.timeline as {tokens: number; score: number; top1: number; attn: number[][]}[];
const CELL = 38, GX = 560, GY = 580;
const cellXY = (i: number, j: number): [number, number] => [GX - 8 * CELL + j * CELL + CELL / 2, GY - 8 * CELL + i * CELL + CELL / 2];
const HeadGrid: React.FC = () => {
  const now = useTime();
  const g = TLN[TLN.length - 1].attn;
  const stripe = Array.from({length: 8}, (_, k) => [8 + k, 1 + k]);
  const TX = 1060;
  return <>
    <Heat grid={g} x={GX} y={GY} cell={CELL} at={at('gh1', 0)} labels={RAND}/>
    <Text x={TX} y={250} size={36} align="left" weight={700} at={at('gh1', 0)}>layer 4, head 2 · end of training</Text>
    <Text x={TX} y={380} size={32} align="left" at={at('gh2', 0)}>each row: a position looking back</Text>
    <Text x={TX} y={440} size={32} align="left" at={at('gh2', 1)}>each column: a position being looked at</Text>
    <Text x={TX} y={500} size={32} align="left" at={at('gh2', 2)}>darker = more attention</Text>
    <svg style={{position: 'absolute', left: 0, top: 0}} width={1920} height={1080}>
      <g opacity={ramp(now, at('gh3', 0), 0.6)}>{stripe.map(([i, j]) => { const [x, y] = cellXY(i, j); return <rect key={i}
        x={x - CELL / 2} y={y - CELL / 2} width={CELL - 2} height={CELL - 2} fill="none" stroke={C.accent} strokeWidth={5}/>; })}</g>
      <g opacity={ramp(now, at('gh3', 2), 0.5)}>{(() => { const [x, y] = cellXY(12, 4); return <rect x={x - CELL / 2} y={y - CELL / 2}
        width={CELL - 2} height={CELL - 2} fill="none" stroke={C.blue} strokeWidth={5}/>; })()}</g>
    </svg>
    <Text x={TX} y={620} size={34} align="left" weight={700} color={C.ink} at={at('gh3', 0)}>the diagonal stripe</Text>
    <Text x={TX} y={670} size={28} align="left" color={C.blue} at={at('gh3', 2)}>blue: the same token, the first time</Text>
    <Text x={TX} y={730} size={30} align="left" at={at('gh3', 4)} label="stripe expl">each token looks at what followed its earlier copy</Text>
    <Text x={TX} y={820} size={30} align="left" color={C.dim} at={at('gh4', 1)}>first column: a common “resting place”</Text>
    <Text x={TX} y={870} size={30} align="left" color={C.dim} at={at('gh4', 2)}>(harmless)</Text>
    <Pointer moves={[{at: at('gh1', 1), x: GX, y: GY - 8 * CELL - 50, sweep: 16 * CELL},
      {at: at('gh2', 0), x: GX, y: cellXY(12, 0)[1], sweep: 13 * CELL},
      {at: at('gh2', 1), x: cellXY(0, 5)[0], y: GY, ring: 40},
      {at: at('gh2', 2), x: cellXY(9, 2)[0], y: cellXY(9, 2)[1], ring: 30},
      {at: at('gh3', 1), x: cellXY(12, 5)[0], y: cellXY(12, 5)[1], ring: 30},
      {at: at('gh3', 2), x: cellXY(12, 4)[0], y: cellXY(12, 4)[1], ring: 30},
      {at: at('gh3', 3), x: cellXY(11, 4)[0], y: cellXY(11, 4)[1], sweep: 5 * CELL},
      {at: at('gh4', 0), x: cellXY(5, 0)[0], y: cellXY(5, 0)[1], ring: 30},
      {at: ends('gh4'), hide: true}]}/>
  </>;
};

// ---------- 9 · training ----------
const PX = 1100, PY = 330, PW = 680, PH = 420;
const PXf = (t: number) => PX + (t / 360e6) * PW, PYf = (v: number) => PY + PH - v * PH;
const Formation: React.FC = () => {
  const now = useTime();
  const ks = [at('tr2', 1), at('tr3', 0), at('tr3', 0) + 1.0, at('tr4', 0), done('tr4', 1), at('tr5', 0), done('tr5', 1)];
  const vs = [0, 0, 1, 1, 3, 3, TLN.length - 1];
  const f = interpolate(now, ks, vs, {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  const i0 = Math.floor(f), i1 = Math.min(TLN.length - 1, i0 + 1), w = f - i0;
  const g = TLN[i0].attn.map((r, i) => r.map((v, j) => v * (1 - w) + TLN[i1].attn[i][j] * w));
  const tokM = TLN[i0].tokens * (1 - w) + TLN[i1].tokens * w;
  const pts = TLN.slice(0, i0 + 1).map(r => [PXf(r.tokens), PYf(r.score)]);
  if (i1 > i0 && w > 0) pts.push([PXf(tokM), PYf(TLN[i0].score * (1 - w) + TLN[i1].score * w)]);
  const po = ramp(now, at('tr2', 0), 0.6);
  return <>
    <Heat grid={g} x={520} y={560} cell={30} at={at('tr1', 0)}/>
    <Text x={520} y={260} size={40} weight={700} at={at('tr1', 0)} label="tok counter">{`after ${Math.round(tokM / 1e6)} million tokens`}</Text>
    <Text x={520} y={850} size={30} color={C.dim} at={at('tr2', 0)}>a saved copy every 30 million tokens</Text>
    <svg style={{position: 'absolute', left: 0, top: 0, opacity: po}} width={1920} height={1080}>
      <line x1={PX} y1={PY + PH} x2={PX + PW} y2={PY + PH} stroke={C.fg} strokeWidth={3}/>
      <line x1={PX} y1={PY} x2={PX} y2={PY + PH} stroke={C.fg} strokeWidth={3}/>
      {[0, 0.5, 1].map(v => <text key={v} x={PX - 14} y={PYf(v) + 10} textAnchor="end" fontSize={28} fill={C.dim} fontFamily={C.font}>{v * 100}%</text>)}
      {[0, 120, 240, 360].map(t => <text key={t} x={PXf(t * 1e6)} y={PY + PH + 40} textAnchor="middle" fontSize={28} fill={C.dim} fontFamily={C.font}>{t}M</text>)}
      <polyline points={pts.map(q => q.join(',')).join(' ')} fill="none" stroke={C.ink} strokeWidth={6}/>
      {pts.map(([x, y], k) => <circle key={k} cx={x} cy={y} r={7} fill={C.ink}/>)}
    </svg>
    <Text x={PX} y={PY - 80} size={30} align="left" at={at('tr6', 0)} label="plot title 1">attention the head pays</Text>
    <Text x={PX} y={PY - 38} size={30} align="left" at={at('tr6', 1)} label="plot title 2">to the right earlier token</Text>
    <Pointer moves={[{at: at('tr2', 2), x: 520, y: 560, ring: 120},
      {at: at('tr3', 1), x: 520, y: 600, ring: 120},
      {at: at('tr4', 1), x: 580, y: 640, sweep: 240},
      {at: at('tr5', 0), hide: true},
      {at: at('tr6', 2), x: PXf(0), y: PYf(TLN[0].score), ring: 30},
      {at: at('tr6', 3), x: PXf(TLN[2].tokens), y: PYf(TLN[2].score), ring: 30},
      {at: at('tr6', 4), x: PXf(TLN[12].tokens), y: PYf(TLN[12].score), ring: 30}, {at: ends('tr6') + 0.5, hide: true}]}/>
    <Text x={PXf(0) + 60} y={PYf(TLN[0].score) - 40} size={30} at={at('tr6', 2)}>2%</Text>
    <Text x={PXf(TLN[2].tokens) + 70} y={PYf(TLN[2].score) + 10} size={30} at={at('tr6', 3)}>43%</Text>
    <Text x={PXf(TLN[12].tokens) - 20} y={PYf(TLN[12].score) + 55} size={30} at={at('tr6', 4)}>82%</Text>
    <Box x={1440} y={880} w={600} h={80} size={30} title="the stripe forms: 30M → 90M tokens" at={at('tr4', 1)}/>
    <Text x={520} y={920} size={30} color={C.dim} at={at('tr5', 1)}>…then slowly sharpens</Text>
  </>;
};

// ---------- 10 · caveat ----------
const Caveat: React.FC = () => {
  const last = TLN[TLN.length - 1];
  return <>
    <Text x={960} y={200} size={48} weight={700} at={at('lc1', 0)}>looking is not the same as copying</Text>
    <Bars x={600} y={580} w={900} h={520} max={1} format={pct} label="caveat bars" data={[
      {label: 'head looks right', value: last.score, at: at('lc2', 0)},
      {label: 'top guess right', value: last.top1, at: at('lc2', 2), color: C.blue},
      {label: 'pure chance', value: 1 / 16000, at: at('lc4', 1), color: C.dim},
    ]}/>
    <Text x={1150} y={330} size={36} align="left" color={C.blue} at={at('lc2', 1)} label="lc2">copying it is harder</Text>
    <Text x={1150} y={440} size={32} align="left" w={700} at={at('lc3', 0)} hot={[at('lc3', 1)]} label="lc3a">random tokens: much harder to copy than real words</Text>
    <Text x={1150} y={580} size={30} align="left" w={700} color={C.dim} at={at('lc3', 2)} label="lc3b">many are rare pieces the model almost never writes</Text>
    <Text x={1150} y={730} size={36} align="left" w={700} weight={700} color={C.ink} at={at('lc4', 0)} label="lc4">15% is far above chance: 1 in 16,000</Text>
    <Pointer moves={[{at: at('lc2', 3), x: 600, y: 700, ring: 60}, {at: at('lc2', 4), x: 600 - 300, y: 420, ring: 60}, {at: at('lc3', 0), hide: true}]}/>
  </>;
};

// ---------- 11 · ablation ----------
const HEADS: Record<string, string> = {L4H2: 'ind', L4H4: 'ind', L9H1: 'ind', L6H6: 'rnd', L7H3: 'rnd', L0H5: 'rnd'};
const Ablate: React.FC = () => {
  const now = useTime();
  return <>
    <Text x={960} y={200} size={38} at={at('ab1', 0)}>the head looks at the right place…</Text>
    <Text x={960} y={270} size={44} weight={700} at={at('ab1', 1)} color={C.ink}>…but does the model depend on it?</Text>
    <Box x={300} y={480} w={260} h={100} title="a head" size={36} at={at('ab2', 0)}/>
    <Arrow from={[432, 480]} to={[560, 480]} at={at('ab2', 0) + 0.3}/>
    <Box x={720} y={480} w={300} h={100} title="its output" size={34} at={at('ab2', 0) + 0.3} out={at('ab2', 2)}/>
    <Text x={510} y={590} size={30} color={C.dim} at={at('ab2', 1)}>… and see what breaks</Text>
    <Box x={720} y={480} w={300} h={110} title="its average" sub="the same for every text" size={34} color={C.ink} at={at('ab2', 2) + 0.6}/>
    <Text x={510} y={720} size={30} at={at('ab2', 3)} label="ablate expl">it can no longer pass on anything about the text</Text>
    {Array.from({length: 80}, (_, k) => {
      const l = Math.floor(k / 8), h = k % 8, name = `L${l}H${h}`;
      const kind = HEADS[name];
      const a = kind === 'ind' ? at('ab3', 0) : kind === 'rnd' ? at('ab4', 0) : undefined;
      const on = a === undefined ? 0 : ramp(now, a + 0.3, 0.4);
      return <div key={k} data-box={`h${k}`} style={{position: 'absolute', left: 1180 + h * 76, top: 340 + l * 48, width: 68, height: 40,
        boxSizing: 'border-box', borderRadius: 6, border: `2px solid ${C.line}`, opacity: ramp(now, at('ab2', 0), 0.5),
        background: on > 0 ? alpha(kind === 'ind' ? C.bad : C.blue, on) : C.panel,
        color: on > 0.5 ? '#FFFFFF' : C.dim, fontSize: 20, display: 'flex', alignItems: 'center', justifyContent: 'center', fontFamily: C.mono}}>
        {kind && on > 0 ? name : ''}</div>;
    })}
    <Text x={1480} y={860} size={30} color={C.bad} at={at('ab3', 0)}>the 3 strongest induction heads</Text>
    <Text x={1480} y={910} size={30} color={C.blue} at={at('ab4', 0)}>3 random heads (fair comparison)</Text>
  </>;
};
const AB_X = 520, AB_W = 760, abBar = (i: number) => AB_X - AB_W / 2 + (AB_W / 3) * i + AB_W / 6;
const AblateResult: React.FC = () => {
  const A = D.ablation;
  const lost = (k: 'cosmopedia' | 'fineweb' | 'python') => 1 - A.top3.order_gain[k] / A.none.order_gain[k];
  return <>
    <Text x={AB_X} y={200} size={32} at={at('ab5', 0)}>random tokens: top guess right on the 2nd copy</Text>
    <Bars x={AB_X} y={560} w={AB_W} h={520} max={0.16} format={pct} label="ablation bars" data={[
      {label: 'all heads', value: A.none.random_copy_top1, at: at('ab5', 0), color: C.dim},
      {label: 'induction off', value: A.top3.random_copy_top1, at: at('ab5', 3), color: C.bad},
      {label: 'random off', value: A.random3.random_copy_top1, at: at('ab5', 5), color: C.blue},
    ]}/>
    <Pointer moves={[{at: at('ab5', 1), x: AB_X, y: 200, sweep: 700}, {at: at('ab5', 2), x: abBar(0), y: 420, ring: 60}, {at: at('ab5', 4), x: abBar(1), y: 740, ring: 60},
      {at: at('ab5', 6), x: abBar(2), y: 380, ring: 60}, {at: at('ab6', 0), hide: true},
      {at: at('ab7', 3), x: 1420, y: 600, ring: 70}, {at: at('ab7', 4), x: 1420, y: 840, sweep: 640}, {at: ends('ab7') + 0.4, hide: true}]}/>
    <Text x={1420} y={200} size={34} weight={700} at={at('ab6', 0)}>ordinary text: same story</Text>
    <Text x={1420} y={260} size={30} color={C.dim} at={at('ab7', 0)}>benefit of a repeated passage lost,</Text>
    <Text x={1420} y={300} size={30} color={C.dim} at={at('ab7', 1)}>with the 3 induction heads off</Text>
    <Bars x={1420} y={600} w={760} h={480} max={1} format={pct} label="text bars" at={at('ab6', 0)} data={[
      {label: 'textbook-style', value: lost('cosmopedia'), at: at('ab7', 2), color: C.bad},
      {label: 'web', value: lost('fineweb'), at: at('ab7', 2) + 0.3, color: C.bad},
      {label: 'Python', value: lost('python'), at: at('ab7', 2) + 0.6, color: C.bad},
    ]}/>
    <Text x={1420} y={910} size={34} weight={700} color={C.ink} at={at('ab7', 3)}>68% to 77% of it is gone</Text>
  </>;
};

// ---------- 12 · summary ----------
const Summary: React.FC = () => {
  const pts: [string, number, string, number][] = [
    ['A language model', at('su1', 1), 'guesses the next token.', at('su1', 1) + 0.6],
    ['Attention lets it look back;', at('su2', 0), 'each head has its own habit.', at('su2', 1)],
    ['An induction head finds the earlier copy,', at('su3', 1), 'and looks at what came next.', at('su3', 2)],
    ['In our 24M model it forms quickly:', at('su4', 0), 'between about 30M and 90M tokens.', at('su4', 1)],
    ['Switch off 3 such heads,', at('su5', 0), 'and most copying is gone.', at('su5', 1)],
  ];
  return <>
    <Text x={960} y={190} size={44} weight={700} at={at('su1', 0)}>To sum up</Text>
    <Text x={960} y={250} size={30} color={C.dim} at={at('su3', 0)}>an induction head: one specific habit</Text>
    {pts.map(([a, ta, b, tb], i) => <React.Fragment key={i}>
      <Text x={140} y={340 + i * 105} size={38} align="left" at={ta} label={`s${i}a`}>{`${i + 1}.  ${a}`}</Text>
      <Text x={1000} y={340 + i * 105} size={38} align="left" color={C.ink} at={tb} label={`s${i}b`}>{b}</Text>
    </React.Fragment>)}
    <Text x={960} y={900} size={34} color={C.dim} at={at('su5', 2)} hot={[at('su5', 3), at('su5', 4)]}>a building block of how larger models use long passages</Text>
  </>;
};

export const Scenes: React.FC = () => <>
  <Section id="in1"><Intro/></Section>
  <Section id="lm1"><Switch parts={[[0, <NextToken/>], [at('lm5', 0), <Training/>]]}/></Section>
  <Section id="tk1"><Switch parts={[[0, <Tokens/>], [at('tk3', 0), <TokenSentence/>]]}/></Section>
  <Section id="pz1"><Puzzle/></Section>
  <Section id="at1"><Switch parts={[[0, <Attention/>], [at('at4', 0), <Heads/>]]}/></Section>
  <Section id="ir1"><Switch parts={[[0, <Rule/>], [at('ir5', 0), <RealHead/>]]}/></Section>
  <Section id="rg1"><Gibberish/></Section>
  <Section id="gh1"><HeadGrid/></Section>
  <Section id="tr1"><Formation/></Section>
  <Section id="lc1"><Caveat/></Section>
  <Section id="ab1"><Switch parts={[[0, <Ablate/>], [at('ab5', 0), <AblateResult/>]]}/></Section>
  <Section id="su1"><Summary/></Section>
</>;
