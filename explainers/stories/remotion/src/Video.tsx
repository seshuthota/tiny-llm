import React from 'react';
import {Bars, Box, C, Pointer, Section, Text, alpha, at, ends, ramp, useTime} from './kit';
import {LineChart, chartXY} from './common';
import D from './data.json';

// Numbers: data.json = scripts/videos/data/story.json (baseline-9m-s42; 50 prompts; two judges; 50 real stories).
// Name re-mention loss 3.72 -> 1.59 and the loss/judge ranking come from REPORT.md (sec. 5).
type Key = 'baseline-9m-s42@4M' | 'baseline-9m-s42@12M' | 'baseline-9m-s42@50M' | 'baseline-9m-s42';
const STAGES: Key[] = ['baseline-9m-s42@4M', 'baseline-9m-s42@12M', 'baseline-9m-s42@50M', 'baseline-9m-s42'];
const EX = D.example as Record<Key, {story: string; prompt: string; grades: Record<string, number>; mean: number}>;
const J1 = D.judged as Record<Key, {tokens: number; overall: number; grammar: number; coherence: number; consistency: number; creativity: number}>;
const J2 = D.judged2 as Record<Key, number>;
const REF = D.reference;
const CURVE = D.curve.filter(c => c.tokens > 0);
const M = (v: number) => (v >= 1e6 ? `${Math.round(v / 1e6)}M` : `${Math.round(v / 1e3)}k`);
const p0 = (v: number) => `${Math.round(v * 100)}%`;
const QUAL = ['grammar', 'coherence', 'consistency', 'creativity'] as const;

// ---------- 1 · intro ----------
const Intro: React.FC = () => <>
  <LineChart x={760} y={560} w={1000} h={440} xr={[5e5, 1e8]} yr={[0.4, 1]} logx at={at('in1', 0)} label="intro chart"
    xticks={[1e6, 1e7, 1e8]} fx={M} yticks={[0.5, 0.75, 1]} fy={p0} xlabel="training tokens" ylabel="test accuracy"
    series={[{points: CURVE.map(c => [c.tokens, c.diag_acc] as [number, number]), color: C.ink, at: at('in1', 0), dur: 1.5}]}/>
  <Text x={1560} y={420} size={40} weight={700} at={at('in1', 1)}>stopped learning?</Text>
  <Text x={1560} y={560} size={32} at={at('in2', 0)}>follow one small model</Text>
  <Text x={1560} y={620} size={32} color={C.ink} at={at('in2', 1)}>read its stories at 4 stages</Text>
  <Text x={1560} y={680} size={32} color={C.dim} at={at('in2', 2)}>and find out</Text>
</>;

// ---------- 2 · model ----------
const Model: React.FC = () => {
  const now = useTime();
  const tl = ramp(now, at('mo4', 0), 0.6);
  const X = (t: number) => 260 + (Math.log10(t) - 5.5) / 2.6 * 1400;
  return <>
    <Text x={960} y={200} size={40} at={at('mo1', 0)}>the model</Text>
    <Box x={560} y={360} w={560} h={130} title="9 million parameters" size={40} at={at('mo2', 0)}/>
    <Text x={560} y={470} size={30} color={C.dim} at={at('mo2', 1)}>tiny by modern standards</Text>
    <Box x={1360} y={360} w={560} h={130} title="TinyStories" size={44} at={at('mo3', 0)}/>
    <Text x={1360} y={470} size={30} at={at('mo3', 1)}>simple children's stories</Text>
    <Text x={1360} y={515} size={28} color={C.dim} at={at('mo3', 2)}>written to train very small models</Text>
    <svg style={{position: 'absolute', left: 0, top: 0, opacity: tl}} width={1920} height={1080}>
      <line x1={260} y1={760} x2={1660} y2={760} stroke={C.fg} strokeWidth={3}/>
      {CURVE.map((c, i) => <circle key={i} cx={X(c.tokens)} cy={760} r={11} fill={C.accent} stroke={C.ink} strokeWidth={2}
        opacity={ramp(now, at('mo4', 1) + i * 0.08, 0.3)}/>)}
      {[1e6, 1e7, 1e8].map(t => <text key={t} x={X(t)} y={810} textAnchor="middle" fontSize={28} fill={C.dim} fontFamily={C.font}>{M(t)}</text>)}
    </svg>
    <Text x={960} y={690} size={30} at={at('mo4', 1)}>saved copies during training</Text>
    <Text x={960} y={870} size={30} color={C.ink} at={at('mo4', 2)}>go back to any of them</Text>
  </>;
};

// ---------- 3 · puzzle ----------
const PAx = 560, PAy = 620, PW = 720, PH = 400;
const PA = chartXY(PAx, PAy, PW, PH, [5e5, 1e8], [0.4, 1], true);
const A12 = D.at['baseline-9m-s42@12M'], A100 = D.at['baseline-9m-s42'];
const Puzzle: React.FC = () => <>
  <Box x={560} y={210} w={560} h={90} title="a test: 200 short questions" size={34} at={at('pz1', 0)} hot={[at('pz1', 1)]}/>
  <Text x={1220} y={190} size={30} color={C.dim} at={at('pz1', 2)}>who does “she” refer to?</Text>
  <Text x={1220} y={240} size={30} color={C.dim} at={at('pz1', 3)}>what happens after an event?</Text>
  <LineChart x={PAx} y={PAy} w={PW} h={PH} xr={[5e5, 1e8]} yr={[0.4, 1]} logx at={at('pz2', 0)} label="acc chart"
    xticks={[1e6, 1e7, 1e8]} fx={M} yticks={[0.5, 0.75, 1]} fy={p0} xlabel="training tokens" ylabel="test accuracy"
    series={[{points: CURVE.map(c => [c.tokens, c.diag_acc] as [number, number]), color: C.ink, at: at('pz2', 0), dur: 1.5}]}
    marks={[{x: A12.tokens, y: A12.diag_acc, at: at('pz2', 1), color: C.bad, text: p0(A12.diag_acc), dx: -40, dy: -24},
      {x: A100.tokens, y: A100.diag_acc, at: at('pz2', 3), color: C.bad, text: p0(A100.diag_acc), dx: -50, dy: 44}]}/>
  <Text x={PAx} y={950} size={30} color={C.bad} at={at('pz2', 2)} label="creep">12M → 100M: only creeps</Text>
  <LineChart x={1380} y={PAy} w={PW} h={PH} xr={[5e5, 1e8]} yr={[1.5, 8]} logx at={at('pz3', 0)} label="loss chart"
    xticks={[1e6, 1e7, 1e8]} fx={M} yticks={[2, 4, 6, 8]} xlabel="training tokens" ylabel="loss (lower is better)"
    series={[{points: CURVE.map(c => [c.tokens, c.val_loss] as [number, number]), color: C.blue, at: at('pz3', 2), dur: 2}]}/>
  <Text x={1380} y={950} size={30} color={C.blue} at={at('pz3', 1)} label="own">the model's own measure</Text>
  <Text x={960} y={298} size={34} weight={700} at={at('pz4', 0)} label="q1">learning what, in the flat stretch?</Text>
  <Text x={960} y={342} size={30} color={C.dim} at={at('pz4', 1)} label="q2">or has it really stopped?</Text>
  <Pointer moves={[{at: at('pz2', 2), x: PA(2e7, 0.86)[0], y: PA(2e7, 0.86)[1], sweep: PA(1e8, 0)[0] - PA(2e7, 0)[0]}, {at: at('pz3', 0), hide: true}]}/>
</>;

// ---------- 4 · judge ----------
const Judge: React.FC = () => <>
  <Text x={960} y={190} size={36} at={at('jd1', 0)}>the model writes stories…</Text>
  <Text x={960} y={240} size={32} color={C.ink} at={at('jd1', 1)}>…and they get graded</Text>
  <Box x={330} y={400} w={400} h={110} title="50 story openings" size={34} at={at('jd2', 0)}/>
  <Text x={330} y={490} size={28} color={C.dim} at={at('jd2', 1)}>× 4 stages of training</Text>
  <Box x={800} y={400} w={400} h={110} title="+ 6 other models" size={34} at={at('jd3', 0)}/>
  <Box x={1270} y={400} w={400} h={110} title="+ 50 real stories" size={34} at={at('jd3', 1)}/>
  <Text x={1270} y={490} size={28} color={C.dim} at={at('jd3', 2)}>as a reference</Text>
  <Box x={1660} y={400} w={300} h={110} title="shuffled" size={34} at={at('jd4', 0)}/>
  <Text x={1660} y={490} size={28} color={C.dim} at={at('jd4', 1)}>authors hidden</Text>
  <Box x={700} y={660} w={600} h={110} title="AI judge: 1 to 5" size={38} at={at('jd5', 0)} color={C.ink}/>
  <Text x={1390} y={760} size={28} color={C.dim} at={at('jd5', 4)}>consistency: characters, facts stay the same</Text>
  {QUAL.map((q, i) => <Text key={q} x={1240 + (i % 2) * 300} y={630 + Math.floor(i / 2) * 60} size={32} at={at('jd5', i < 3 ? 1 + i : 5)}
    label={q}>{q}</Text>)}
  <Box x={700} y={850} w={600} h={100} title="a second AI judge" sub="scores them all again" size={34} at={at('jd6', 0)}/>
  <Text x={1390} y={850} size={32} color={C.ink} at={at('jd6', 1)}>as a check</Text>
</>;

// ---------- 5-8 · the example story at each stage ----------
const HL: Record<Key, [string, string, number][]> = {
  'baseline-9m-s42@4M': [['The caterpillar', 's043', 3], ['The bear', 's043', 3]],
  'baseline-9m-s42@12M': [['in the park', 's122', 2], ['a new friend', 's122', 3], ['the dog and the dog', 's123', 1], ['gave the dog a new name', 's123', 2]],
  'baseline-9m-s42@50M': [['The cat was very curious', 's503', 1], ['the cat and the cat', 's503', 2]],
  'baseline-9m-s42': [['saw the broken door', 'sa12', 1], ['saw a girl', 'sa12', 2], ['with some glue and a brand new knob', 'sa12', 3], ['He thanked the girl', 'sa12', 4]],
};
const LIMIT = 560;
const cut = (s: string) => { if (s.length <= LIMIT) return s; const k = s.lastIndexOf('.', LIMIT); return s.slice(0, k + 1) + ' …'; };
const StoryPanel: React.FC<{k: Key; line: string; show: number; prompt: number}> = ({k, line, show, prompt}) => {
  const now = useTime();
  const e = EX[k];
  const body = cut(e.story.slice(e.prompt.length));
  const o = ramp(now, show, 0.8);
  const po = ramp(now, prompt, 0.5);
  if (now < prompt) return null;
  // highlight spans
  const marks = HL[k].map(([s, ln, i]) => ({s, t: at(ln, i)}));
  const parts: React.ReactNode[] = [];
  let rest = body, key = 0;
  while (rest.length) {
    let best: {i: number; s: string; t: number} | null = null;
    for (const m of marks) { const i = rest.indexOf(m.s); if (i >= 0 && (!best || i < best.i)) best = {i, s: m.s, t: m.t}; }
    if (!best) { parts.push(rest); break; }
    parts.push(rest.slice(0, best.i));
    const g = ramp(now, best.t, 0.4);
    parts.push(<span key={key++} style={{background: alpha(C.accent, 0.85 * g), borderRadius: 4, fontWeight: g > 0.5 ? 700 : 400}}>{best.s}</span>);
    rest = rest.slice(best.i + best.s.length);
  }
  return <div data-box={`story ${line}`} style={{position: 'absolute', left: 120, top: 200, width: 1080, height: 720, fontFamily: C.font,
    fontSize: 30, lineHeight: 1.42, color: C.fg, whiteSpace: 'pre-wrap'}}>
    <span style={{opacity: po, color: C.ink, fontWeight: 700}}>{e.prompt}</span>
    <span style={{opacity: o}}>{parts}</span>
  </div>;
};
const Grades: React.FC<{k: Key; at: number; title: string; titleAt: number; meanText: string}> = ({k, at: a, title, titleAt, meanText}) => <>
  <Text x={1560} y={230} size={48} weight={700} color={C.ink} at={titleAt} label="stage">{title}</Text>
  {QUAL.map((q, i) => <React.Fragment key={q}>
    <Text x={1500} y={370 + i * 70} size={32} color={C.dim} at={a + i * 0.12} label={`q ${q}`} align="left" w={220}>{q}</Text>
    <Text x={1780} y={370 + i * 70} size={36} weight={700} at={a + i * 0.12} label={`v ${q}`}>{String(EX[k].grades[q])}</Text>
  </React.Fragment>)}
  <Text x={1560} y={680} size={36} weight={700} color={C.ink} at={a + 0.6} label="mean">{meanText}</Text>
</>;
const Badge: React.FC<{at: number}> = ({at: a}) => (
  <Text x={1560} y={160} size={28} color={C.bad} at={a} label="badge"><i>example picked for clarity, not typical</i></Text>
);
const Stage4: React.FC = () => <>
  <Text x={660} y={200} size={36} at={at('s041', 0)} out={at('s042', 0)}>one story opening…</Text>
  <Text x={660} y={260} size={32} color={C.dim} at={at('s041', 1)} out={at('s042', 0)}>…written at each stage</Text>
  <Text x={660} y={380} size={32} at={at('s041', 2)} out={at('s042', 0)}>picked because the change is easy to see</Text>
  <Text x={660} y={440} size={32} color={C.bad} at={at('s041', 3)} out={at('s042', 0)}>one of the clearest examples…</Text>
  <Text x={660} y={500} size={32} color={C.bad} weight={700} at={at('s041', 4)} out={at('s042', 0)}>…not a typical one</Text>
  <StoryPanel k={STAGES[0]} line="s04" show={at('s042', 3)} prompt={at('s042', 0)}/>
  <Grades k={STAGES[0]} at={at('s043', 5)} title="4M tokens" titleAt={at('s042', 2)} meanText="1 out of 5"/>
  <Text x={1560} y={330} size={28} color={C.dim} at={at('s042', 1)} label="open">opening: “…the dog”</Text>
  <Text x={1560} y={760} size={28} at={at('s043', 0)} label="words">knows words,</Text>
  <Text x={1560} y={800} size={28} at={at('s043', 1)} label="gram">some grammar</Text>
  <Text x={1560} y={840} size={28} color={C.bad} at={at('s043', 2)} label="sense">makes no sense</Text>
  <Text x={1560} y={880} size={28} color={C.bad} at={at('s043', 4)} label="nowhere">characters from nowhere</Text>
  <Badge at={at('s041', 3)}/>
</>;
const Stage: React.FC<{i: number; l1: string; l3: string; title: string; gradesAt: number; notes: [string, number, string?][]; meanText: string}> =
  ({i, l1, l3, title, gradesAt, notes, meanText}) => <>
    <StoryPanel k={STAGES[i]} line={l1} show={at(l1, 0) + 0.3} prompt={at(l1, 0)}/>
    <Grades k={STAGES[i]} at={gradesAt} title={title} titleAt={at(l1, 0)} meanText={meanText}/>
    {notes.map(([s2, a2, col], j) => <Text key={j} x={1560} y={740 + j * 38} size={28} color={col ?? C.fg} at={a2} label={`note${j}`}>{s2}</Text>)}
    <Badge at={at(l1, 0)}/>
  </>;

// ---------- 9 · averages ----------
const TOK = STAGES.map(k => J1[k].tokens);
const AVX = 720, AVY = 580, AVW = 1000, AVH = 500;
const PAV = chartXY(AVX, AVY, AVW, AVH, [3e6, 1.3e8], [0, 5], true);
const Averages: React.FC = () => <>
  <Text x={720} y={190} size={34} at={at('av1', 0)}>that was one example…</Text>
  <Text x={1300} y={190} size={34} weight={700} color={C.ink} at={at('av1', 1)}>…averages over all 50</Text>
  <LineChart x={AVX} y={AVY} w={AVW} h={AVH} xr={[3e6, 1.3e8]} yr={[0, 5]} logx at={at('av1', 1)} label="judge chart"
    xticks={TOK} fx={M} yticks={[1, 2, 3, 4, 5]} xlabel="training tokens" ylabel="average judged score (1 to 5)"
    hline={{y: REF.overall, at: at('av4', 1), label: `real stories: ${REF.overall.toFixed(1)}`}}
    series={[{points: STAGES.map(k => [J1[k].tokens, J1[k].overall] as [number, number]), color: C.ink, at: at('av2', 0), dur: 4},
      {points: STAGES.map(k => [J1[k].tokens, J2[k]] as [number, number]), color: C.blue, at: at('av3', 0), dur: 1.5, dash: '12 8'}]}
    marks={STAGES.map((k, i) => ({x: J1[k].tokens, y: J1[k].overall, at: at('av2', i === 0 ? 1 : 2 + i), color: C.ink, text: J1[k].overall.toFixed(1),
      dx: -20, dy: i === 0 ? -24 : 46}))}/>
  <Text x={1560} y={330} size={30} color={C.ink} at={at('av2', 0)} label="j1">— first judge</Text>
  <Text x={1560} y={380} size={30} color={C.blue} at={at('av3', 0)} label="j2">- - second judge</Text>
  <Text x={1560} y={430} size={28} color={C.dim} at={at('av3', 1)} label="blind">without seeing the first</Text>
  <Text x={1560} y={470} size={28} color={C.blue} at={at('av3', 2)} label="same">almost the same numbers</Text>
  <Text x={1560} y={520} size={30} at={at('av4', 0)} label="cmp">for comparison:</Text>
  <Text x={1560} y={565} size={30} color={C.bad} at={at('av4', 2)} label="gap">still a big gap</Text>
  <Text x={1560} y={660} size={30} at={at('av5', 0)} label="acc">test accuracy:</Text>
  <Text x={1560} y={705} size={30} weight={700} at={at('av5', 1)} label="accv">{`${p0(A12.diag_acc)} → ${p0(A100.diag_acc)} after 12M`}</Text>
  <Text x={1560} y={790} size={30} color={C.ink} at={at('av5', 2)} label="better">the stories kept improving…</Text>
  <Text x={1560} y={835} size={30} color={C.ink} at={at('av5', 3)} label="flat">…long after the test went flat</Text>
  <Pointer moves={[{at: at('av2', 2), x: PAV(TOK[0], 0.2)[0], y: PAV(TOK[0], 0.2)[1], ring: 40}, {at: at('av2', 3), hide: true},
    {at: at('av4', 2), x: PAV(5e7, 3.8)[0], y: PAV(5e7, 3.8)[1], ring: 60}, {at: at('av5', 0), hide: true}]}/>
</>;

// ---------- 10 · why flat ----------
const WhyFlat: React.FC = () => <>
  <Text x={960} y={190} size={38} weight={700} at={at('wf1', 0)}>why did the test go flat?</Text>
  <Box x={520} y={360} w={640} h={100} title="the test checks a few skills" size={34} at={at('wf2', 0)}/>
  <Text x={520} y={460} size={30} at={at('wf2', 1)}>✓ who “she” refers to</Text>
  <Text x={520} y={510} size={30} at={at('wf2', 2)}>✓ what happens next</Text>
  <Text x={520} y={600} size={30} color={C.good} at={at('wf3', 0)}>skills learned…</Text>
  <Text x={520} y={650} size={30} color={C.bad} at={at('wf3', 1)}>…nothing more to measure</Text>
  <Box x={1380} y={360} w={640} h={100} title="still improving, not tested" size={34} at={at('wf4', 0)} color={C.ink}/>
  <Text x={1380} y={460} size={30} at={at('wf4', 1)}>rare words</Text>
  <Text x={1380} y={510} size={30} at={at('wf4', 2)}>remembering characters</Text>
  <Text x={1380} y={560} size={30} at={at('wf4', 3)}>keeping a story on track</Text>
  <Text x={960} y={730} size={30} at={at('wf5', 0)}>a character's name comes back later:</Text>
  <Text x={960} y={780} size={28} color={C.dim} at={at('wf5', 1)}>the model's surprise at that name (loss)</Text>
  <Text x={760} y={870} size={52} weight={700} color={C.bad} at={at('wf5', 2)}>3.72</Text>
  <Text x={960} y={870} size={52} at={at('wf5', 3)}>→</Text>
  <Text x={1160} y={870} size={52} weight={700} color={C.good} at={at('wf5', 3)}>1.59</Text>
  <Text x={960} y={940} size={28} color={C.dim} at={at('wf5', 4)}>from 12M to 100M tokens</Text>
</>;

// ---------- 11 · gaps ----------
const FIN = J1['baseline-9m-s42'];
const Gaps: React.FC = () => <>
  <Text x={960} y={190} size={38} weight={700} at={at('gp1', 0)}>where is it still weak?</Text>
  <Bars x={560} y={560} w={760} h={480} max={5} format={v => v.toFixed(1)} label="model bars" at={at('gp2', 0)}
    data={QUAL.map((q, i) => ({label: q, value: FIN[q], at: at('gp2', 1) + i * 0.2, color: C.ink}))}/>
  <Text x={560} y={290} size={30} color={C.ink} at={at('gp2', 0)}>our model, end of training</Text>
  <Bars x={1400} y={560} w={760} h={480} max={5} format={v => v.toFixed(1)} label="ref bars" at={at('gp3', 0)}
    data={QUAL.map((q, i) => ({label: q, value: REF[q], at: at('gp3', 0) + i * 0.2, color: C.blue}))}/>
  <Text x={1400} y={290} size={30} color={C.blue} at={at('gp3', 0)}>real TinyStories stories</Text>
  <Text x={960} y={870} size={30} at={at('gp4', 3)}>correct sentences come easier…</Text>
  <Text x={960} y={912} size={30} color={C.dim} at={at('gp4', 4)}>…than a story that hangs together,</Text>
  <Text x={960} y={954} size={30} color={C.dim} at={at('gp4', 5)}>or one that surprises</Text>
  <Pointer moves={[{at: at('gp4', 0), x: 560 - 285, y: 750, ring: 50}, {at: at('gp4', 1), x: 560 - 95, y: 750, ring: 50},
    {at: at('gp4', 1) + 0.8, x: 560 + 285, y: 750, ring: 50}, {at: at('gp4', 2), x: 560 + 95, y: 750, ring: 50}, {at: at('gp4', 3), hide: true}]}/>
</>;

// ---------- 12 · lesson ----------
const Lesson: React.FC = () => <>
  <Text x={960} y={190} size={40} weight={700} at={at('ls1', 0)}>the lesson</Text>
  <Text x={760} y={300} size={36} at={at('ls2', 0)}>a flat test score</Text>
  <Text x={1180} y={300} size={36} weight={700} at={at('ls2', 1)}>≠ stopped learning</Text>
  <Text x={960} y={360} size={32} color={C.dim} at={at('ls2', 2)}>the test may have run out of things to measure</Text>
  <Box x={520} y={530} w={640} h={110} title="narrow tests" sub="find specific skills" size={40} at={at('ls3', 0)}/>
  <Box x={1400} y={530} w={640} h={110} title="overall progress" sub="measure broadly" size={40} at={at('ls3', 1)} hot={[at('ls3', 2)]}/>
  <Text x={1400} y={650} size={30} color={C.ink} at={at('ls3', 3)}>e.g. read and judge the stories</Text>
  <Text x={960} y={780} size={34} weight={700} at={at('ls4', 0)}>plain loss: a good guide</Text>
  <Text x={960} y={840} size={30} at={at('ls4', 1)}>ranked our 7 final models…</Text>
  <Text x={960} y={890} size={30} color={C.dim} at={at('ls4', 2)}>…in nearly the judges' order</Text>
</>;

// ---------- 13 · summary ----------
const Summary: React.FC = () => {
  const pts: [string, number, number[]][] = [
    ['The diagnostic test stopped improving after ~12M tokens.', at('sm1', 1), [at('sm1', 2)]],
    ['The same opening: nonsense → muddled → coherent story.', at('sm2', 0), [at('sm2', 1), at('sm2', 2)]],
    ['Two AI judges: average quality rose from ~1 to ~3 of 5.', at('sm3', 0), [at('sm3', 1)]],
    ['The test saturated; the model kept learning.', at('sm4', 0), [at('sm4', 1)]],
  ];
  return <>
    <Text x={960} y={200} size={44} weight={700} at={at('sm1', 0)}>To sum up</Text>
    {pts.map(([s, a, hot], i) => <Text key={i} x={200} y={340 + i * 120} size={40} align="left" at={a} hot={hot} label={`s${i}`}>{s}</Text>)}
  </>;
};

export const Scenes: React.FC = () => <>
  <Section id="in1"><Intro/></Section>
  <Section id="mo1"><Model/></Section>
  <Section id="pz1"><Puzzle/></Section>
  <Section id="jd1"><Judge/></Section>
  <Section id="s041"><Stage4/></Section>
  <Section id="s121"><Stage i={1} l1="s121" l3="s123" title="12M tokens" meanText="average 2.25" gradesAt={at('s123', 4)}
    notes={[['where the test went flat', at('s121', 1), C.dim], ['proper sentences', at('s122', 0)],
      ['a dog, a park, a friend', at('s122', 1)], ['but muddled', at('s123', 0), C.bad], ['who is who?', at('s123', 3), C.bad]]}/></Section>
  <Section id="s501"><Stage i={2} l1="s501" l3="s503" title="50M tokens" meanText="average 3" gradesAt={at('s503', 3)}
    notes={[['a real story shape:', at('s502', 0)], ['an adventure,', at('s502', 1)], ['a walk in the woods,', at('s502', 2)],
      ['dialogue', at('s502', 3)], ['characters slip', at('s503', 0), C.bad]]}/></Section>
  <Section id="sa11"><Stage i={3} l1="sa11" l3="sa12" title="100M tokens" meanText="average 4.25" gradesAt={at('sa13', 4)}
    notes={[['end of training', at('sa11', 1), C.dim], ['coherent', at('sa12', 0), C.good], ['a problem,', at('sa13', 0)],
      ['a helper,', at('sa13', 1)], ['a solution', at('sa13', 2)], ['characters stay the same', at('sa13', 3), C.good]]}/></Section>
  <Section id="av1"><Averages/></Section>
  <Section id="wf1"><WhyFlat/></Section>
  <Section id="gp1"><Gaps/></Section>
  <Section id="ls1"><Lesson/></Section>
  <Section id="sm1"><Summary/></Section>
</>;
