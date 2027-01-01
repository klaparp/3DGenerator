import type { ComponentProps, ReactNode } from "react";
import { Icon, type IconName } from "./icons.tsx";

export const Card = ({ title, icon, action, children }: { title?: string; icon?: IconName; action?: ReactNode; children: ReactNode }) => (
  <section aria-label={title} className="min-w-0 rounded-xl border border-slate-800 bg-slate-900/60">
    {title && (
      <header className="flex items-center justify-between gap-3 border-b border-slate-800 px-4 py-3">
        <h2 className="flex items-center gap-2 text-sm font-semibold tracking-wide text-slate-200">{icon && <Icon name={icon} className="size-4 text-sky-300" />}{title}</h2>
        {action}
      </header>
    )}
    <div className="space-y-4 p-4">{children}</div>
  </section>
);

export function Button({ variant = "primary", className = "", ...p }: ComponentProps<"button"> & { variant?: "primary" | "ghost" | "danger" }) {
  const v = { primary: "bg-sky-600 hover:bg-sky-500 text-white", ghost: "bg-slate-800 hover:bg-slate-700 text-slate-200", danger: "bg-rose-800 hover:bg-rose-700 text-white" }[variant];
  return <button type="button" {...p} className={`inline-flex min-h-10 items-center justify-center gap-2 rounded-md px-4 py-2 text-sm font-medium transition disabled:cursor-not-allowed disabled:opacity-50 ${v} ${className}`} />;
}
export const field = "w-full min-h-10 rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 placeholder:text-slate-500";
export const Input = (p: ComponentProps<"input">) => <input {...p} className={field} />;
export const Select = (p: ComponentProps<"select">) => <select {...p} className={field} />;
export const Label = ({ text, children }: { text: string; children: ReactNode }) => (
  <label className="block space-y-1"><span className="text-xs font-medium text-slate-400">{text}</span>{children}</label>
);
export const Note = ({ children, tone = "info" }: { children: ReactNode; tone?: "info" | "warn" }) => (
  <p className={`rounded-md border px-3 py-2 text-sm ${tone === "warn" ? "border-amber-700/60 bg-amber-950/40 text-amber-200" : "border-slate-700 bg-slate-800/40 text-slate-300"}`}>{children}</p>
);
export const Spinner = () => <span aria-hidden className="inline-block size-4 shrink-0 animate-spin rounded-full border-2 border-sky-400 border-t-transparent" />;

export function Choice({ name, checked, onChange, title, hint, icon, disabled }: { name: string; checked: boolean; onChange: () => void; title: string; hint: string; icon: IconName; disabled?: boolean }) {
  return (
    <label className={`flex gap-3 rounded-lg border p-3 ${checked ? "border-sky-500 bg-sky-950/40" : "border-slate-700"} ${disabled ? "opacity-50" : "cursor-pointer hover:border-slate-500"}`}>
      <input type="radio" name={name} checked={checked} onChange={onChange} disabled={disabled} className="mt-1 accent-sky-500" />
      <span><span className="flex items-center gap-2 text-sm font-medium text-slate-100"><Icon name={icon} className="size-5 text-sky-300" />{title}</span><span className="block text-xs text-slate-400">{hint}</span></span>
    </label>
  );
}
