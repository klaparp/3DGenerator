import { useState } from "react";
import type { T } from "./i18n.ts";
import { Label, Select } from "./ui.tsx";

/** Print settings that travel with the 3MF. "" = not written, the slicer's own value applies. The names are the query parameters. */
const OPTIONS = {
  walls: ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"],
  infill: ["0", "5", "10", "15", "20", "25", "30", "40", "50", "75", "100"],
  layer: ["0.08", "0.12", "0.16", "0.20", "0.24", "0.28"],
  supports: ["1", "0"],
};
export type Slicer = Record<keyof typeof OPTIONS, string>;
const KEY = "slicer";

/** Missing, broken or blocked storage, or a value that is not offered, gives the slicer's own. */
export function loadSlicer(): Slicer {
  let saved: Partial<Slicer> | null = null;
  try {
    saved = JSON.parse(localStorage.getItem(KEY) ?? "null") as Partial<Slicer> | null;
  } catch { /* nothing remembered */ }
  return Object.fromEntries(Object.entries(OPTIONS).map(([k, allowed]) => {
    const v = saved?.[k as keyof Slicer];
    return [k, v && allowed.includes(v) ? v : ""];
  })) as Slicer;
}

export function slicerQuery(s: Slicer) {
  const q = new URLSearchParams(Object.entries(s).filter(([, v]) => v)).toString();
  return q && `?${q}`;
}

export function useSlicer() {
  const [value, setValue] = useState(loadSlicer);
  const save = (next: Slicer) => {
    setValue(next);
    try {
      localStorage.setItem(KEY, JSON.stringify(next));
    } catch { /* blocked or full: kept until the page is left */ }
  };
  return [value, save] as const;
}

export function SlicerSettings({ value, onChange, t }: { value: Slicer; onChange: (s: Slicer) => void; t: T }) {
  const s = t.slicer;
  const text = (key: keyof Slicer, v: string) => (key === "supports" ? (v === "1" ? s.on : s.off) : v);
  return (
    <fieldset className="space-y-2">
      <legend className="pb-2 text-sm font-semibold">{s.title}</legend>
      <div className="grid grid-cols-2 gap-2">
        {(Object.keys(OPTIONS) as (keyof Slicer)[]).map((key) => (
          <Label key={key} text={s[key]}>
            <Select value={value[key]} onChange={(e) => onChange({ ...value, [key]: e.target.value })}>
              <option value="">{s.own}</option>
              {OPTIONS[key].map((v) => <option key={v} value={v}>{text(key, v)}</option>)}
            </Select>
          </Label>
        ))}
      </div>
      <p className="text-xs text-slate-400">{s.help}</p>
    </fieldset>
  );
}
