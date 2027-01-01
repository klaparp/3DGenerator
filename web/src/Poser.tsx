import { type KeyboardEvent, type PointerEvent, type ReactNode, useRef, useState } from "react";
import type { T } from "./i18n.ts";
import { Icon, PoseIcon } from "./icons.tsx";
import { BONES, CLOTHES, type Figure, HUMAN, type Joint, mirror, move, type Preset, PRESETS, PROPORTIONS, type Proportion, resize, type Skeleton, STANCES, type Stance, type XY } from "./pose.ts";
import { Button, Input, Label, Select } from "./ui.tsx";

const W = 300, H = 400;
const STEPS: Record<string, XY> = { ArrowLeft: [-0.015, 0], ArrowRight: [0.015, 0], ArrowUp: [0, -0.012], ArrowDown: [0, 0.012] };
const colour = (n: Joint) => (n.startsWith("r_") ? "#38bdf8" : n.startsWith("l_") ? "#fbbf24" : "#e2e8f0");

/** The drawing area: the figure that is drawn in it, and a handle on each joint that can be dragged or moved with the arrow keys. */
export function Stick<J extends string>({ skeleton, joints: j, onJoints, names, fill, label, width, height, className, children }: {
  skeleton: Skeleton<J>; joints: Record<J, XY>; onJoints: (j: Record<J, XY>) => void; names: Partial<Record<J, string>>;
  fill: (n: J) => string; label: string; width: number; height: number; className: string; children: ReactNode;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const [held, setHeld] = useState<J>();
  const drag = (e: PointerEvent) => {
    if (!held || !svg.current) return;
    const r = svg.current.getBoundingClientRect();
    onJoints(move(skeleton, j, held, [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]));
  };
  const key = (e: KeyboardEvent, n: J) => {
    const s = STEPS[e.key];
    if (!s) return;
    e.preventDefault();
    onJoints(move(skeleton, j, n, [j[n][0] + s[0], j[n][1] + s[1]]));
  };
  return (
    <svg ref={svg} viewBox={`0 0 ${width} ${height}`} role="group" aria-label={label} onPointerMove={drag} onPointerUp={() => setHeld(undefined)} onPointerCancel={() => setHeld(undefined)}
      className={`mx-auto w-full touch-none rounded-lg border border-slate-700 bg-slate-950 select-none ${className}`}>
      {children}
      {skeleton.handles.map((n) => (
        <g key={n} role="button" tabIndex={0} aria-label={names[n]} data-joint={n} onKeyDown={(e) => key(e, n)}
          onPointerDown={(e) => { svg.current?.setPointerCapture(e.pointerId); setHeld(n); }} className="cursor-grab focus:outline-none [&:focus-visible>circle:last-child]:stroke-white">
          <circle cx={j[n][0] * width} cy={j[n][1] * height} r="17" fill="transparent" />
          <circle cx={j[n][0] * width} cy={j[n][1] * height} r={held === n ? 11 : 8} fill={fill(n)} stroke="#0f172a" strokeWidth="3" />
        </g>
      ))}
    </svg>
  );
}

/** The ready poses and the mirror button. */
export function Ready<P extends string>({ names, onChoose, onMirror, icon, labels, tips, t }: {
  names: P[]; onChoose: (n: P) => void; onMirror: () => void; icon: (n: P) => ReactNode; labels: Record<P, string>; tips: { preset: string; mirror: string }; t: T;
}) {
  return (
    <fieldset className="space-y-2">
      <legend className="pb-1 text-xs font-medium text-slate-400">{t.pose.ready}</legend>
      <div className={`grid gap-2 ${names.length % 4 ? "grid-cols-3" : "grid-cols-2 min-[26rem]:grid-cols-4"}`}>
        {names.map((n) => <Button key={n} variant="ghost" className="flex-col gap-1! px-1! text-xs!" title={tips.preset} onClick={() => onChoose(n)}>{icon(n)}{labels[n]}</Button>)}
      </div>
      <Button variant="ghost" className="w-full" title={tips.mirror} onClick={onMirror}><Icon name="mirror" />{t.pose.mirror}</Button>
    </fieldset>
  );
}

/** Drag the joints of a stick figure and choose body and clothes. */
export function Poser({ value, onChange, t }: { value: Figure; onChange: (f: Figure) => void; t: T }) {
  const j = value.joints;
  const set = (x: Partial<Figure>) => onChange({ ...value, ...x });
  const choose = (name: Preset) => set({ stance: PRESETS[name].stance, joints: resize(HUMAN, PRESETS[name].joints, "natural", value.proportions) });
  const [hx, hy] = j.head, r = HUMAN.radius(j, value.proportions) * H;
  const bone = ([a, b]: [Joint, Joint]) => <line key={a + b} x1={j[a][0] * W} y1={j[a][1] * H} x2={j[b][0] * W} y2={j[b][1] * H} stroke={colour(b)} strokeWidth="7" strokeLinecap="round" opacity=".75" />;
  return (
    <div className="grid gap-4 sm:grid-cols-[minmax(0,15rem)_1fr]">
      <div className="space-y-2">
        <Stick skeleton={HUMAN} joints={j} onJoints={(joints) => set({ joints })} names={t.pose.joints as Partial<Record<Joint, string>>} fill={colour} label={t.pose.figure} width={W} height={H} className="max-w-60">
          <line x1="20" x2={W - 20} y1={H * 0.95} y2={H * 0.95} stroke="#334155" strokeDasharray="4 6" />
          {BONES.filter(([, b]) => b === "head").map(bone)}
          <circle cx={hx * W} cy={hy * H} r={r} fill="#1e293b" stroke="#e2e8f0" strokeWidth="4" />
          {BONES.filter(([, b]) => b !== "head").map(bone)}
        </Stick>
        <p className="text-xs text-slate-400">{t.pose.hint}</p>
      </div>
      <div className="min-w-0 space-y-3">
        <Ready names={Object.keys(PRESETS) as Preset[]} onChoose={choose} onMirror={() => set({ joints: mirror(HUMAN, j) })} icon={(n) => <PoseIcon name={n} />} labels={t.pose.presets} tips={t.tips} t={t} />
        <Label text={t.pose.stance}><Select value={value.stance} onChange={(e) => set({ stance: e.target.value as Stance })}>{STANCES.map((s) => <option key={s} value={s}>{t.pose.stances[s]}</option>)}</Select></Label>
        <Label text={t.pose.body}><Select value={value.proportions} onChange={(e) => { const p = e.target.value as Proportion; set({ proportions: p, joints: resize(HUMAN, j, value.proportions, p) }); }}>{PROPORTIONS.map((s) => <option key={s} value={s}>{t.pose.bodies[s]}</option>)}</Select></Label>
        <Label text={t.pose.clothes}><Select value={value.clothes} onChange={(e) => set({ clothes: e.target.value as Figure["clothes"] })}>{CLOTHES.map((s) => <option key={s} value={s}>{t.pose.wardrobe[s]}</option>)}</Select></Label>
        {value.clothes === "custom" && <Label text={t.pose.clothesText}><Input value={value.clothes_text} maxLength={200} placeholder={t.pose.clothesPh} onChange={(e) => set({ clothes_text: e.target.value })} /></Label>}
      </div>
    </div>
  );
}
