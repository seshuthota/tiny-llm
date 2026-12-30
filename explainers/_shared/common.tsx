// Shared helpers for the Maritime TinyLM explainers (copied into each video's remotion/src/ by
// explainers/_shared/sync.sh). Built on the skill's kit.tsx; all times come from the narration.
import React from 'react';
import {Box, C, Text, alpha, ramp, useTime} from './kit';

export const pct = (v: number) =>
  (Math.abs(v) >= 0.1 ? `${Math.round(v * 100)}%` : Math.abs(v) >= 0.01 ? `${(v * 100).toFixed(1)}%` : v === 0 ? '0%' : `${(v * 100).toFixed(2)}%`);
export const show = (t: string) => t.replace(/^ /, '') || '·';

/** Show one part of a section, then the next, each from its start time. */
export function Switch({parts}: {parts: [number, React.ReactNode][]}) {
  const now = useTime();
  let k = 0;
  parts.forEach(([t], i) => { if (now >= t) k = i; });
  const next = parts[k + 1]?.[0];
  const fade = next === undefined ? 1 : 1 - ramp(now, next - 0.35, 0.35);
  return <div style={{position: 'absolute', inset: 0, opacity: fade}}>{parts[k][1]}</div>;
}

/** "illustration": marks a schematic picture, as opposed to real data. */
export const Tag: React.FC<{x: number; y: number; at?: number}> = ({x, y, at: a}) => (
  <Text x={x} y={y} size={28} color={C.dim} at={a} label="illustration tag"><i>illustration</i></Text>
);

/** x centres and widths of a row of token boxes, centred on cx. */
export function rowLayout(tokens: string[], cx: number, size: number, gap = 10) {
  const ws = tokens.map(t => Math.max(size * 1.6, show(t).length * size * 0.62 + 28));
  const total = ws.reduce((a, b) => a + b, 0) + gap * (tokens.length - 1);
  let x = cx - total / 2;
  const xs = ws.map(w => { const c = x + w / 2; x += w + gap; return c; });
  return {xs, ws};
}

export const Tok: React.FC<{x: number; y: number; w: number; t: string; size: number; at?: number; hot?: number[];
  color?: string; dim?: number; fill?: string; out?: number}> = ({x, y, w, t, size, at: a, hot, color, dim, fill, out}) => (
  <Box x={x} y={y} w={w} h={size * 1.8} size={size} at={a} hot={hot} color={color} dim={dim} fill={fill} out={out}
    label={`tok ${t}@${Math.round(x)},${Math.round(y)}`}
    title={<span style={{fontFamily: C.mono, fontWeight: 400}}>{show(t)}</span>}/>
);

export type Series = {points: [number, number][]; color?: string; at: number; dur?: number; dash?: string; width?: number;
  name?: string; dots?: boolean};

/** A line chart drawn in SVG: axes and ticks appear at `at`, each series traces from its own at. */
export const LineChart: React.FC<{
  x: number; y: number; w: number; h: number; xr: [number, number]; yr: [number, number]; at: number;
  series: Series[]; xticks?: number[]; yticks?: number[]; fx?: (v: number) => string; fy?: (v: number) => string;
  xlabel?: string; ylabel?: string; hline?: {y: number; at: number; label?: string}; label?: string;
  marks?: {x: number; y: number; at: number; color?: string; r?: number; text?: string; dx?: number; dy?: number}[]; logx?: boolean;
}> = ({x, y, w, h, xr, yr, at: a, series, xticks = [], yticks = [], fx = String, fy = String, xlabel, ylabel, hline, label,
  marks = [], logx}) => {
  const now = useTime();
  const o = ramp(now, a, 0.5);
  if (o <= 0.001) return null;
  const tx = (v: number) => (logx ? Math.log10(v) : v);
  const X = (v: number) => ((tx(v) - tx(xr[0])) / (tx(xr[1]) - tx(xr[0]))) * w;
  const Y = (v: number) => h - ((Math.max(yr[0], Math.min(yr[1], v)) - yr[0]) / (yr[1] - yr[0])) * h;
  return (
    <div data-box={label ?? 'line chart'} style={{position: 'absolute', left: x - w / 2, top: y - h / 2, width: w, height: h, opacity: o}}>
      <svg width={w} height={h} style={{overflow: 'visible'}}>
        <line x1={0} y1={h} x2={w} y2={h} stroke={C.fg} strokeWidth={3}/>
        <line x1={0} y1={0} x2={0} y2={h} stroke={C.fg} strokeWidth={3}/>
        {xticks.map(v => <text key={`x${v}`} x={X(v)} y={h + 38} textAnchor="middle" fontSize={28} fill={C.dim} fontFamily={C.font}>{fx(v)}</text>)}
        {yticks.map(v => <g key={`y${v}`}><line x1={-8} y1={Y(v)} x2={0} y2={Y(v)} stroke={C.fg} strokeWidth={2}/>
          <text x={-16} y={Y(v) + 9} textAnchor="end" fontSize={28} fill={C.dim} fontFamily={C.font}>{fy(v)}</text></g>)}
        {xlabel && <text x={w} y={h + 80} textAnchor="end" fontSize={28} fill={C.dim} fontFamily={C.font}>{xlabel}</text>}
        {ylabel && <text x={0} y={-24} fontSize={28} fill={C.dim} fontFamily={C.font}>{ylabel}</text>}
        {hline && <g opacity={ramp(now, hline.at, 0.5)}>
          <line x1={0} y1={Y(hline.y)} x2={w} y2={Y(hline.y)} stroke={C.dim} strokeWidth={3} strokeDasharray="10 8"/>
          {hline.label && <text x={w - 6} y={Y(hline.y) - 12} textAnchor="end" fontSize={28} fill={C.dim} fontFamily={C.font}>{hline.label}</text>}
        </g>}
        {series.map((s, i) => {
          const d = s.points.map(([u, v], k) => `${k ? 'L' : 'M'} ${X(u).toFixed(1)} ${Y(v).toFixed(1)}`).join(' ');
          const p = ramp(now, s.at, s.dur ?? 1.5);
          if (p <= 0) return null;
          const [lu, lv] = s.points[s.points.length - 1];
          return <g key={i}>
            <path d={d} fill="none" stroke={s.color ?? C.ink} strokeWidth={s.width ?? 5} pathLength={1}
              strokeDasharray={s.dash ? undefined : '1'} strokeDashoffset={s.dash ? undefined : 1 - p}
              style={s.dash ? {strokeDasharray: s.dash, opacity: p} : undefined} strokeLinejoin="round"/>
            {s.name && <text x={X(lu) + 12} y={Y(lv) + 9} fill={s.color ?? C.ink} fontSize={28} opacity={p > 0.95 ? 1 : 0}
              fontFamily={C.font}>{s.name}</text>}
          </g>;
        })}
        {marks.map((m, i) => {
          const q = ramp(now, m.at, 0.4);
          return q > 0 ? <g key={i}><circle cx={X(m.x)} cy={Y(m.y)} r={(m.r ?? 12) * q} fill={m.color ?? C.ink} stroke="#FFFFFF" strokeWidth={3}/>
            {m.text && <text x={X(m.x) + (m.dx ?? 20)} y={Y(m.y) + (m.dy ?? -18)} fontSize={32} fontWeight={700} fill={m.color ?? C.ink}
              opacity={q} fontFamily={C.font}>{m.text}</text>}</g> : null;
        })}
      </svg>
    </div>
  );
};

/** Chart coordinates -> frame pixels, for pointing at a point of a LineChart with the same geometry. */
export function chartXY(x: number, y: number, w: number, h: number, xr: [number, number], yr: [number, number], logx = false) {
  const tx = (v: number) => (logx ? Math.log10(v) : v);
  return (u: number, v: number): [number, number] => [
    x - w / 2 + ((tx(u) - tx(xr[0])) / (tx(xr[1]) - tx(xr[0]))) * w,
    y - h / 2 + h - ((v - yr[0]) / (yr[1] - yr[0])) * h,
  ];
}

/** A horizontal stacked bar (shares that add to 1), growing from the left. */
export const Stack: React.FC<{x: number; y: number; w: number; h: number; at: number; parts: {v: number; color: string; label: string}[]}> =
  ({x, y, w, h, at: a, parts}) => {
    const now = useTime();
    const p = ramp(now, a, 0.8);
    if (p <= 0) return null;
    let acc = 0;
    return <div data-box="stack" style={{position: 'absolute', left: x - w / 2, top: y - h / 2, width: w, height: h, display: 'flex',
      borderRadius: 10, overflow: 'hidden', border: `2px solid ${C.line}`}}>
      {parts.map((s, i) => { acc += s.v; return <div key={i} style={{width: `${s.v * 100 * p}%`, background: s.color,
        color: s.color === C.accent ? C.on_accent : '#FFFFFF', fontSize: 26, display: 'flex', alignItems: 'center', justifyContent: 'center',
        whiteSpace: 'nowrap', overflow: 'hidden'}}>{s.v > 0 && p > 0.9 ? s.label : ''}</div>; })}
    </div>;
  };

export {alpha};
