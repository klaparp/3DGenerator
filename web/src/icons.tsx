import type { ReactNode } from "react";
import { DOG_PRESETS, dog, isFar } from "./dog.ts";
import { BONES, distance, type Preset, PRESETS } from "./pose.ts";

/** Decorative inline icons. They inherit the text colour and are hidden from screen readers: the text beside them is the name. */
const Svg = ({ className = "size-4", box = "0 0 24 24", width = 1.8, children }: { className?: string; box?: string; width?: number; children: ReactNode }) => (
  <svg aria-hidden="true" focusable="false" viewBox={box} fill="none" stroke="currentColor" strokeWidth={width} strokeLinecap="round" strokeLinejoin="round" className={`inline-block shrink-0 ${className}`}>{children}</svg>
);

const PATHS = {
  back: "M19 12H5M11 6l-6 6 6 6",
  settings: "M4 7h9M19 7h1M4 17h1M11 17h9M13 7a3 3 0 1 0 6 0a3 3 0 1 0-6 0M5 17a3 3 0 1 0 6 0a3 3 0 1 0-6 0",
  language: "M3 12a9 9 0 1 0 18 0a9 9 0 1 0-18 0M3 12h18M12 3c3 3.5 3 14.5 0 18M12 3c-3 3.5-3 14.5 0 18",
  upload: "M12 15V4M7 9l5-5 5 5M5 15v4a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-4",
  download: "M12 4v11M7 10l5 5 5-5M5 15v4a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-4",
  trash: "M4 7h16M10 7V4h4v3M6 7l1 13h10l1-13M10 11v5M14 11v5",
  picture: "M4 5h16v14H4zM4 16l5-5 4 4 3-3 4 4M14 9h.01",
  wand: "M4 20L15 9M13 7l4 4M18 3v3M16.500 4.500h3M6 5v3M4.500 6.500h3M20 13v2M19 14h2",
  cube: "M12 3l8 4.500v9L12 21l-8-4.500v-9zM4 7.500l8 4.500 8-4.500M12 12v9",
  figure: "M12 3.500a2 2 0 1 0 0 4a2 2 0 1 0 0-4M12 8v7M6 11l6-2 6 2M8 21l4-6 4 6",
  relief: "M3 19h18M5 19v-5h4v-4h5v-4h3v9h2v4",
  cloud: "M7 18a4 4 0 0 1-.5-8a6 6 0 0 1 11.500 1.500a3.300 3.300 0 0 1-.5 6.500z",
  chip: "M7 7h10v10H7zM10 10h4v4h-4zM9 7V4M15 7V4M9 20v-3M15 20v-3M4 9h3M4 15h3M17 9h3M17 15h3",
  refresh: "M20 12a8 8 0 1 1-2.500-5.800M20 4v5h-5",
  mirror: "M12 3v18M8 8l-5 4 5 4zM16 8l5 4-5 4z",
  check: "M5 13l4 4L19 7",
  brush: "M20 4l-9 9M9.500 12.500l2 2c0 3-2.500 5-7.500 5 1.500-1 1-2.500 1.500-4.500a3 3 0 0 1 4-2.500z",
  fill: "M11 3l8 8-7 7a2 2 0 0 1-3 0l-5-5a2 2 0 0 1 0-3zM4.500 11.500h14M20.500 15c1 1.500 1.500 2.300 1.500 3a1.500 1.500 0 0 1-3 0c0-.7.500-1.500 1.500-3z",
  eraser: "M8 20l-4.500-4.500a1.500 1.500 0 0 1 0-2L13 4l7 7-9 9zM8.500 8.500l7 7M8 20h12",
  pipette: "M14 6l4 4M12.500 7.500L4.500 15.500V19.500H8.500L16.500 11.500M15 7l3-3a2 2 0 0 1 3 3l-3 3",
  undo: "M9 6L4 11l5 5M4 11h10a5 5 0 0 1 0 10h-3",
  redo: "M15 6l5 5-5 5M20 11H10a5 5 0 0 0 0 10h3",
} as const;
export type IconName = keyof typeof PATHS;

export const Icon = ({ name, className }: { name: IconName; className?: string }) => <Svg className={className}><path d={PATHS[name]} /></Svg>;

/** Seen from the front these three look almost like standing, so they are drawn from the side. */
const SIDE: Partial<Record<Preset, { head: [number, number]; body: string; seat?: string }>> = {
  walk: { head: [32, 13], body: "M31 22L29 45M30 28l12 12M30 28L18 40M29 45l11 14 6 16M29 45l-7 15-11 13" },
  sit: { head: [23, 19], body: "M23 28v25h20l1 22M23 34l8 13 12 2", seat: "M12 34v43M12 59h28v18" },
  kneel: { head: [30, 24], body: "M30 33l-1 22 8 20H13M30 38l9 10 3 10" },
};

/** A preset drawn small, from the same joints as the button applies, or from the side. */
export function PoseIcon({ name, className = "h-12 w-9" }: { name: Preset; className?: string }) {
  const j = PRESETS[name].joints, side = SIDE[name];
  const x = (v: number) => +(v * 60).toFixed(1), y = (v: number) => +(v * 80).toFixed(1);
  const r = side ? 8 : +(distance(j.neck, j.head) * 0.72 * 80).toFixed(1);
  return (
    <Svg className={className} box="0 0 60 80" width={5}>
      {side ? <path d={side.body} /> : BONES.map(([a, b]) => <line key={a + b} x1={x(j[a][0])} y1={y(j[a][1])} x2={x(j[b][0])} y2={y(j[b][1])} />)}
      <circle cx={side ? side.head[0] : x(j.head[0])} cy={side ? side.head[1] : y(j.head[1])} r={r} />
      <path d="M4 78h52" strokeWidth="2" opacity=".5" />
      {side?.seat && <path d={side.seat} strokeWidth="2.500" opacity=".7" />}
    </Svg>
  );
}

/** A dog preset drawn small, from the same joints as the button applies. The far legs are faint. */
export function DogIcon({ name, className = "h-9 w-12" }: { name: keyof typeof DOG_PRESETS; className?: string }) {
  const { stance, joints: j } = DOG_PRESETS[name], s = dog(stance), height = 60, width = height * s.ratio;
  const x = (v: number) => +(v * width).toFixed(1), y = (v: number) => +(v * height).toFixed(1);
  return (
    <Svg className={className} box={`0 0 ${width} ${height}`} width={3.5}>
      {s.bones.map(([a, b]) => <line key={a + b} x1={x(j[a][0])} y1={y(j[a][1])} x2={x(j[b][0])} y2={y(j[b][1])} opacity={isFar(b) ? 0.4 : 1} />)}
      <circle cx={x(j.head[0])} cy={y(j.head[1])} r={y(s.radius(j, "natural") * 0.7)} fill="currentColor" stroke="none" />
    </Svg>
  );
}

const BASES = {
  none: <path d="M5 21h.01M9.500 21h.01M14.500 21h.01M19 21h.01" />,
  round: <><ellipse cx="12" cy="17" rx="9" ry="2.800" /><path d="M3 17v2.200c0 1.500 4 2.800 9 2.800s9-1.300 9-2.800V17" /></>,
  square: <path d="M2.500 17l5-2.500h14L17 17zM2.500 17v3.500H17V17M17 20.500l4.500-2.500v-3.500" />,
};

/** A small figure standing on the chosen base. */
export const BaseIcon = ({ base, className = "size-8" }: { base: keyof typeof BASES; className?: string }) => (
  <Svg className={className} width={1.5}>
    <path d="M12 2.500a2 2 0 1 0 0 4a2 2 0 1 0 0-4M12 7v5M8.500 9.500L12 8l3.500 1.500M10 17l2-5 2 5" />
    {BASES[base]}
  </Svg>
);
