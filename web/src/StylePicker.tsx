import { useEffect, useId, useRef, useState, type KeyboardEvent } from "react";
import type { T } from "./i18n.ts";
import { field } from "./ui.tsx";

const files = import.meta.glob<string>("./styles/*.webp", { eager: true, query: "?url", import: "default" });
/** Example picture per style. A style without a file (knitted, custom) simply has none. */
export const PREVIEWS: Record<string, string | undefined> = Object.fromEntries(Object.entries(files).map(([path, url]) => [path.slice("./styles/".length, -".webp".length), url]));

/** The list position a key leads to, or undefined when the key does not move in the list. */
export function move(key: string, at: number, names: string[]): number | undefined {
  const last = names.length - 1;
  if (key === "ArrowDown") return Math.min(at + 1, last);
  if (key === "ArrowUp") return Math.max(at - 1, 0);
  if (key === "Home") return 0;
  if (key === "End") return last;
  if (key.length !== 1 || key === " ") return undefined;
  const hit = [...names.slice(at + 1), ...names.slice(0, at + 1)].findIndex((n) => n.toLowerCase().startsWith(key.toLowerCase()));
  return hit < 0 ? undefined : (at + 1 + hit) % names.length;
}

/** Style list with an example picture beside the pointed-at row. A native <select> cannot tell which row the mouse is on. */
export function StylePicker({ styles, value, onChange, t }: { styles: string[]; value: string; onChange: (style: string) => void; t: T }) {
  const id = useId();
  const panel = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const [at, setAt] = useState(0);
  const names = styles.map((s) => t.styles[s as keyof T["styles"]] ?? s);
  const shown = styles[at];
  const preview = shown && PREVIEWS[shown];

  useEffect(() => { if (open) panel.current?.scrollIntoView({ block: "nearest" }); }, [open]);

  const show = () => { setAt(Math.max(0, styles.indexOf(value))); setOpen(true); };
  const pick = (i: number) => { if (styles[i]) onChange(styles[i]); setOpen(false); };
  const onKeyDown = (e: KeyboardEvent) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (!open) {
      if (["ArrowDown", "ArrowUp", "Enter", " "].includes(e.key)) { e.preventDefault(); show(); }
      return;
    }
    if (e.key === "Escape") { e.preventDefault(); setOpen(false); return; }
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(at); return; }
    const next = move(e.key, at, names);
    if (next !== undefined) { e.preventDefault(); setAt(next); }
  };

  return (
    <div className="relative">
      <div><span id={`${id}-label`} className="text-xs font-medium text-slate-400">{t.style}</span></div>
      <button type="button" role="combobox" aria-labelledby={`${id}-label`} aria-haspopup="listbox" aria-expanded={open} aria-controls={open ? `${id}-list` : undefined}
        aria-activedescendant={open ? `${id}-${at}` : undefined} onClick={() => (open ? setOpen(false) : show())} onKeyDown={onKeyDown} onBlur={() => setOpen(false)}
        className={`${field} flex items-center justify-between gap-2 text-left`}>
        {names[styles.indexOf(value)]}<span aria-hidden className="text-slate-400">▾</span>
      </button>
      {open && (
        // preventDefault keeps the focus on the button, so a click in the panel does not close it before it counts
        <div ref={panel} onMouseDown={(e) => e.preventDefault()} className="absolute inset-x-0 top-full z-20 mt-1 flex items-start gap-2 sm:right-auto sm:w-max">
          <ul id={`${id}-list`} role="listbox" aria-labelledby={`${id}-label`} className="min-w-0 flex-1 rounded-md border border-slate-700 bg-slate-950 py-1 shadow-xl sm:w-52 sm:flex-none">
            {styles.map((s, i) => (
              <li key={s} id={`${id}-${i}`} role="option" aria-selected={s === value} onMouseMove={() => setAt(i)} onClick={() => pick(i)}
                className={`flex cursor-pointer items-center gap-2 px-2 py-0.5 text-sm ${i === at ? "bg-sky-700 text-white" : "text-slate-200"}`}>
                <span aria-hidden className="h-9 w-7 shrink-0 overflow-hidden rounded-sm bg-slate-800">{PREVIEWS[s] && <img src={PREVIEWS[s]} alt="" className="size-full object-cover" />}</span>
                {names[i]}
              </li>
            ))}
          </ul>
          {preview && (
            <div aria-hidden data-preview={shown} className="w-32 shrink-0 overflow-hidden rounded-md border border-slate-600 bg-slate-950 shadow-xl sm:w-60">
              <img src={preview} alt="" className="aspect-3/4 w-full object-cover" />
              <p className="px-2 py-1 text-center text-xs text-slate-300">{names[at]}</p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
