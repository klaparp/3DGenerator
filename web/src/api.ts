export type Config = {
  version: string;
  openrouter: boolean; key_source: "gui" | "env" | null; key_hint: string | null; local_image: string | null; local_3d: boolean; updates: boolean; local_cartoon: boolean; cartoon_low: boolean; triposg: boolean; image_models: string[]; model_3d: string; price_3d_usd: number | null;
  styles: string[]; models_today: number; models_limit: number; images_today: number; images_limit: number;
  telemetry: { enabled: boolean; app: string; key: string; url: string } | null;
  prefetch: PrefetchState; localhost_only: boolean;
  services: Record<"openrouter" | "xai" | "cloudflare" | "huggingface", { source: "gui" | "env" | null; hint: string | null }>;
  /** Cloud services with a key: service -> model -> can it read a stick figure as a second picture. */
  image_services: Partial<Record<CloudService, Record<string, boolean>>>;
  vision_models: string[]; spaces: Space[];
};
export type CloudService = "openrouter" | "xai" | "cloudflare";
export type Space = "trellis" | "trellis2" | "triposg" | "triposr";
export type PrefetchState = { available: boolean; running: boolean; stage: "cutout" | "model3d" | "cartoon" | null; percent: number; error: string | null; done: boolean };
export type Update = { current: string; version: string | null; notes: string; checked_at: number | null; stage: "downloading" | "installing" | null; percent: number; error: string | null };
export type ProjectRow = { id: string; name: string; created_at: number; image_id: string | null; models: number; active: number };
export type Img = { id: string; kind: "original" | "cartoon"; style: string | null; width: number; height: number };
export type Model = { id: string; image_id: string | null; engine: "ai" | "local" | "triposr" | "triposg" | "relief" | `hf-${Space}`; created_at: number };
export type PrintParams = { size_mm: number; base: "none" | "round" | "square"; base_mm: number; base_colour: boolean; label: string; post: boolean; level: boolean; max_faces: number; solid: "auto" | "always" | "off";
  drop_loose: boolean; colours: number; smooth: "low" | "normal" | "high"; palette: "clean" | "exact"; replace: (string | null)[]; paint: string | null;
};
/** Older versions lack the fields that were added later. */
export const printParams = (p: Partial<PrintParams>): PrintParams =>
  ({ size_mm: 100, base: "none", base_mm: 3, base_colour: true, label: "", post: false, level: true, max_faces: 200_000, solid: "auto", drop_loose: false, colours: 0, smooth: "normal", palette: "exact", replace: [], paint: null, ...p });
export type Colour = { auto: string; hex: string; share: number; painted?: boolean };
export type Print = {
  id: string; model_id: string; created_at: number; params: PrintParams;
  stats: { size_mm: [number, number, number]; faces: number; solid: boolean; rebuilt: boolean; parts: number; pla_grams_max: number | null; removed_parts?: number; colours?: Colour[] | null };
};
export type Job = {
  id: string; type: "cartoon" | "model" | "print"; status: "queued" | "running" | "done" | "failed"; stage: string | null;
  error_code: string | null; error_detail: string | null; result_id: string | null; cost_usd: number | null; created_at: number; started_at: number | null; finished_at: number | null;
};
export type Project = ProjectRow & { images: Img[]; models: Model[]; prints: Print[]; jobs: Job[] };

export class ApiError extends Error {
  constructor(public code: string, public detail = "") { super(code); }
}

export async function api<R>(path: string, init?: RequestInit): Promise<R> {
  let r: Response;
  try { r = await fetch(`/api${path}`, init); } catch { throw new ApiError("network"); }
  const body = await r.json().catch(() => null);
  if (!r.ok) throw new ApiError(body?.code ?? "internal", body?.detail);
  return body as R;
}
export const post = <R,>(path: string, body: unknown) =>
  api<R>(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

/** crypto.randomUUID does not exist on plain-HTTP LAN addresses; getRandomValues does. */
export const requestId = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");

export const active = (p?: Pick<Project, "jobs">) => !!p?.jobs.some((j) => j.status === "queued" || j.status === "running");

export function elapsed(from: number, to: number) {
  const s = Math.max(0, Math.round((to - from) / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}
