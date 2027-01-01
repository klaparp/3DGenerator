import type { T } from "./i18n.ts";
import { Label, Select } from "./ui.tsx";

/** Face and body choices; the same names as LOOKS in server/app/styles.py. "keep" = as in the picture. */
export const LOOKS = {
  sex: ["keep", "male", "female"],
  beard: ["keep", "none", "stubble", "moustache", "full"],
  hair: ["keep", "short", "long", "curly", "ponytail", "bald"],
  glasses: ["keep", "yes", "no"],
  eyes: ["keep", "big", "small"],
  nose: ["keep", "big", "small"],
  ears: ["keep", "big"],
  mood: ["keep", "happy", "serious", "angry", "surprised"],
  age: ["keep", "child", "adult", "old"],
  build: ["keep", "slim", "muscular", "round", "stocky", "tall"],
} as const;
/** The same for a dog; `styles.DOG_LOOKS`. Its body is chosen with the stick dog, since short legs change the drawing. */
export const DOG_LOOKS = {
  ears: ["keep", "floppy", "erect"],
  tail: ["keep", "short", "long", "curly"],
  coat: ["keep", "short", "long", "curly"],
  eyes: ["keep", "big", "small"],
  mood: ["keep", "happy", "serious", "angry", "surprised"],
  age: ["keep", "adult", "old"],
} as const;
export type Look = keyof typeof LOOKS | keyof typeof DOG_LOOKS;
/** Only what differs from the picture. */
export type Chosen = Partial<Record<Look, string>>;

export const choose = (chosen: Chosen, look: Look, value: string): Chosen => {
  const { [look]: _, ...rest } = chosen;
  return value === "keep" ? rest : { ...rest, [look]: value };
};

export function Looks({ value, onChange, t, dog }: { value: Chosen; onChange: (c: Chosen) => void; t: T; dog?: boolean }) {
  const choices: Partial<Record<Look, readonly string[]>> = dog ? DOG_LOOKS : LOOKS;
  const main: Look[] = dog ? ["ears", "tail", "coat"] : ["sex", "build"];
  const text = dog ? t.dog.looks : t.looks;
  const pick = (k: Look) => (
    <Label key={k} text={(text.names as Record<string, string>)[k]!}>
      <Select value={value[k] ?? "keep"} onChange={(e) => onChange(choose(value, k, e.target.value))}>
        {choices[k]!.map((v) => <option key={v} value={v}>{(text.options as Record<string, Record<string, string>>)[k]![v]}</option>)}
      </Select>
    </Label>
  );
  const grid = "grid grid-cols-1 gap-3 sm:grid-cols-2";
  return (
    <div className="space-y-3">
      <div className={grid}>{main.map(pick)}</div>
      <details>
        <summary className="min-h-10 cursor-pointer py-2 text-sm text-sky-300">{text.more}</summary>
        <div className={`${grid} pt-1`}>{(Object.keys(choices) as Look[]).filter((k) => !main.includes(k)).map(pick)}</div>
      </details>
    </div>
  );
}
