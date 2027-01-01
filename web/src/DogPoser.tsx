import { dog, DOG_BUILDS, DOG_CLOTHES, DOG_PRESETS, DOG_STANCES, type DogBuild, type DogFigure, type DogJoint, type DogStance, isFar, pose, shape } from "./dog.ts";
import type { T } from "./i18n.ts";
import { DogIcon } from "./icons.tsx";
import { mirror, PROPORTIONS, type Proportion, resize } from "./pose.ts";
import { Ready, Stick } from "./Poser.tsx";
import { Input, Label, Select } from "./ui.tsx";

const colour = (n: DogJoint) => (isFar(n) ? "#64748b" : "#e2e8f0");

/** The same for a dog seen from the side. The picture is drawn as server/app/dog.py draws it: thin bones and a disc. */
export function DogPoser({ value, onChange, t }: { value: DogFigure; onChange: (f: DogFigure) => void; t: T }) {
  const { joints: j, stance, build, proportions } = value;
  const set = (x: Partial<DogFigure>) => onChange({ ...value, ...x });
  const skeleton = dog(stance), height = stance === "begging" ? 400 : 300, width = height * skeleton.ratio;
  const choose = (name: DogStance) => set({ stance: name, joints: pose(name, build, proportions) });
  // Another frame (begging is upright) would stretch the bones: then the pose is taken anew.
  const pick = (s: DogStance) => (dog(s) === skeleton ? set({ stance: s }) : choose(s));
  const x = (n: DogJoint) => j[n][0] * width, y = (n: DogJoint) => j[n][1] * height;
  const bone = ([a, b]: [DogJoint, DogJoint]) => <line key={a + b} x1={x(a)} y1={y(a)} x2={x(b)} y2={y(b)} stroke={b === "nose" ? "#475569" : colour(b)} strokeWidth="5" strokeLinecap="round" />;
  return (
    <div className="space-y-4">
      <div className="space-y-2">
        <Stick skeleton={skeleton} joints={j} onJoints={(joints) => set({ joints })} names={t.dog.joints as Partial<Record<DogJoint, string>>} fill={colour} label={t.dog.figure}
          width={width} height={height} className={stance === "begging" ? "max-w-72" : "max-w-lg"}>
          <line x1="20" x2={width - 20} y1={height * 0.92} y2={height * 0.92} stroke="#334155" strokeDasharray="4 6" />
          {skeleton.bones.filter(([, b]) => b !== "nose").map(bone)}
          <circle cx={x("head")} cy={y("head")} r={skeleton.radius(j, proportions) * height} fill="#cbd5e1" />
          {skeleton.bones.filter(([, b]) => b === "nose").map(bone)}
        </Stick>
        <p className="text-xs text-slate-400">{t.dog.hint}</p>
      </div>
      <div className="min-w-0 space-y-3">
        <Ready names={Object.keys(DOG_PRESETS) as DogStance[]} onChoose={choose} onMirror={() => set({ joints: mirror(skeleton, j) })} icon={(n) => <DogIcon name={n} />} labels={t.dog.presets} tips={{ preset: t.tips.dogPreset, mirror: t.tips.dogMirror }} t={t} />
        <div className="grid gap-3 sm:grid-cols-2">
          <Label text={t.pose.stance}><Select value={stance} onChange={(e) => pick(e.target.value as DogStance)}>{DOG_STANCES.map((s) => <option key={s} value={s}>{t.dog.stances[s]}</option>)}</Select></Label>
          <Label text={t.dog.build}><Select value={build} onChange={(e) => { const b = e.target.value as DogBuild; set({ build: b, joints: shape(j, stance, build, b, proportions) }); }}>{DOG_BUILDS.map((s) => <option key={s} value={s}>{t.dog.builds[s]}</option>)}</Select></Label>
          <Label text={t.pose.body}><Select value={proportions} onChange={(e) => { const p = e.target.value as Proportion; set({ proportions: p, joints: resize(skeleton, j, proportions, p) }); }}>{PROPORTIONS.map((s) => <option key={s} value={s}>{t.pose.bodies[s]}</option>)}</Select></Label>
          <Label text={t.dog.clothes}><Select value={value.clothes} onChange={(e) => set({ clothes: e.target.value as DogFigure["clothes"] })}>{DOG_CLOTHES.map((s) => <option key={s} value={s}>{t.dog.wardrobe[s]}</option>)}</Select></Label>
          {value.clothes === "custom" && <Label text={t.dog.clothesText}><Input value={value.clothes_text} maxLength={200} placeholder={t.dog.clothesPh} onChange={(e) => set({ clothes_text: e.target.value })} /></Label>}
        </div>
      </div>
    </div>
  );
}
