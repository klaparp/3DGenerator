import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { active, api, ApiError, type Config, elapsed, type Job, post, printParams, type Print, type PrintParams, type Project, requestId, type Space } from "./api.ts";
import { errorText, type T } from "./i18n.ts";
import { BaseIcon, Icon } from "./icons.tsx";
import { type Chosen, Looks } from "./Looks.tsx";
import { Poser } from "./Poser.tsx";
import { DogPoser } from "./DogPoser.tsx";
import { startDog } from "./dog.ts";
import { start } from "./pose.ts";
import { SlicerSettings, slicerQuery, useSlicer } from "./SlicerSettings.tsx";
import { StylePicker } from "./StylePicker.tsx";
import { Button, Card, Choice, Input, Label, Note, Select, Spinner } from "./ui.tsx";

const Viewer = lazy(() => import("./Viewer.tsx"));

/** One request id per intention: kept after a network error so that a retry can never order twice.
 *  `what` identifies the content when it can change between the tries. */
export function useOrder<B extends object>(path: string, pid: string, what?: unknown) {
  const qc = useQueryClient();
  const id = useRef<string>(undefined);
  const last = useRef(what);
  if (last.current !== what) { last.current = what; id.current = undefined; } // something else is asked for now
  return useMutation({
    mutationFn: async (body: B) => {
      id.current ??= requestId();
      try {
        const job = await post<Job>(path, { ...body, request_id: id.current });
        id.current = undefined;
        return job;
      } catch (e) {
        if (e instanceof ApiError && e.code !== "network") id.current = undefined;
        throw e;
      }
    },
    onSettled: () => Promise.all([qc.invalidateQueries({ queryKey: ["project", pid] }), qc.invalidateQueries({ queryKey: ["config"] })]),
  });
}

export const Failure = ({ error, t }: { error: unknown; t: T }) =>
  error ? <p role="alert" className="text-sm text-rose-300">{errorText(t, (error as ApiError).code, (error as ApiError).detail)}</p> : null;

/** "generating:34" from the local engine, plain "generating" from the provider. */
function stageText(job: Job, t: T) {
  if (!job.stage) return t.st[job.status];
  const [name, percent] = job.stage.split(":");
  return `${t.stage[name as keyof T["stage"]] ?? name}${percent && percent !== "0" ? ` ${percent} %` : ""}`;
}

export function JobLine({ job, t }: { job: Job; t: T }) {
  const [now, setNow] = useState(Date.now());
  const busy = job.status === "queued" || job.status === "running";
  useEffect(() => { if (!busy) return; const h = setInterval(() => setNow(Date.now()), 1000); return () => clearInterval(h); }, [busy]);
  if (busy) return (
    <p role="status" className="flex items-center gap-2 text-sm text-sky-200"><Spinner />{t.jobs[job.type]}: {stageText(job, t)}
      {job.started_at && <span className="tabular-nums text-slate-400">{elapsed(job.started_at, now)}</span>}</p>
  );
  if (job.status === "failed") return <p role="alert" className="text-sm text-rose-300">{t.jobs[job.type]}: {errorText(t, job.error_code ?? "internal", job.error_detail)}</p>;
  return null;
}
const latest = (p: Project, type: Job["type"]) => p.jobs.find((j) => j.type === type);

export function ProjectPage({ id, t, config }: { id: string; t: T; config: Config }) {
  const { data: p, error } = useQuery({
    queryKey: ["project", id], queryFn: () => api<Project>(`/projects/${id}`),
    refetchInterval: (q) => (active(q.state.data) ? 1500 : false),
    retry: (n, e) => (e as ApiError).code !== "not_found" && n < 3,
  });
  const [picked, setPicked] = useState<string>();
  const seen = useRef(0);
  const count = p?.images.length ?? 0;
  useEffect(() => { // a new variant is selected as soon as it is ready
    if (p && count > seen.current) setPicked(p.images.at(-1)!.id);
    seen.current = count;
  }, [count, p]);
  if (error && !p) return <Failure error={error} t={t} />;
  if (!p) return <Spinner />;
  const image = p.images.find((i) => i.id === picked) ?? p.images.at(-1)!;
  return (
    <div className="space-y-6">
      <h1 className="text-xl font-semibold break-words text-slate-100">{p.name}</h1>
      <div className="grid gap-6 lg:grid-cols-2">
        <Card title={t.s1} icon="picture">
          <img src={`/api/images/${image.id}`} alt="" className="mx-auto max-h-80 rounded-lg bg-white object-contain" />
          <p className="text-xs text-slate-400">{t.s1hint}</p>
          <div className="flex gap-3 overflow-x-auto p-1">
            {p.images.map((i) => {
              const name = i.kind === "original" ? t.original : t.styles[i.style as keyof T["styles"]] ?? "";
              return (
                <button key={i.id} type="button" aria-pressed={i.id === image.id} onClick={() => setPicked(i.id)} className={`w-24 shrink-0 rounded-lg border-2 p-1 text-xs ${i.id === image.id ? "border-sky-500" : "border-transparent hover:border-slate-600"}`}>
                  <img src={`/api/images/${i.id}?thumb=1`} alt="" className="h-20 w-full rounded bg-white object-contain" /><span className="block truncate pt-1">{name}</span>
                </button>
              );
            })}
          </div>
        </Card>
        <div className="space-y-6">
          <CartoonCard p={p} imageId={image.id} t={t} config={config} />
          <ModelCard p={p} imageId={image.id} t={t} config={config} />
        </div>
      </div>
      <ResultCard p={p} t={t} />
    </div>
  );
}

const CLOUD = ["openrouter", "xai", "cloudflare"] as const;

type Part = { p: Project; imageId: string; t: T; config: Config };

function CartoonCard({ p, imageId, t, config }: Part) {
  const [style, setStyle] = useState("cartoon3d");
  const [extra, setExtra] = useState("");
  const providers = [config.local_cartoon && ["gpu", t.gpu], ...CLOUD.map((s) => config.image_services[s] && [s, t.cloud.names[s]]), config.local_image && ["local", `${t.local} (${config.local_image})`]].filter((x) => !!x) as [string, string][];
  const [chosen, setProvider] = useState("");
  const provider = providers.find(([id]) => id === chosen)?.[0] ?? providers[0]?.[0]; // undefined: no image service
  const service = CLOUD.find((s) => s === provider); // undefined: drawn on this computer or on the LAN
  const poses = (service && config.image_services[service]) ?? {}; // model -> reads a stick figure
  const canPose = provider === "gpu" || Object.values(poses).some(Boolean);
  const [chosenModel, setModel] = useState("");
  const [describe, setDescribe] = useState("");
  const [whole, setWhole] = useState(false);
  const [figure, setFigure] = useState(start);
  const [looks, setLooks] = useState<Chosen>({});
  // Human and dog keep their own choices, so that switching back and forth loses nothing.
  const [kind, setKind] = useState<"human" | "dog">("human");
  const [dogFigure, setDogFigure] = useState(startDog);
  const [dogLooks, setDogLooks] = useState<Chosen>({});
  const order = useOrder(`/projects/${p.id}/cartoon`, p.id);
  const job = latest(p, "cartoon");
  const busy = order.isPending || job?.status === "queued" || job?.status === "running";
  const paid = !!service;
  const left = config.images_limit - config.images_today;
  const posed = whole && canPose;
  const models = Object.keys(poses).filter((m) => !posed || poses[m]);
  const model = models.includes(chosenModel) ? chosenModel : models[0];
  const dogs = posed && kind === "dog";
  const body = dogs ? dogFigure : figure, chosenLooks = dogs ? dogLooks : looks;
  return (
    <Card title={t.s2} icon="wand">
      {canPose && (
        <fieldset className="grid gap-3 sm:grid-cols-2">
          <legend className="sr-only">{t.mode}</legend>
          <Choice name="mode" checked={!whole} onChange={() => setWhole(false)} icon="wand" title={t.modeRedraw} hint={t.modeRedrawHint} />
          <Choice name="mode" checked={whole} onChange={() => setWhole(true)} icon="figure" title={t.modeFigure} hint={t.modeFigureHint} />
        </fieldset>
      )}
      {!provider && <Note>{config.local_3d && `${t.smallCard} `}{t.noImageAi}{" "}<a href="#/settings" className="text-sky-300 underline">{t.addKey}</a></Note>}
      {posed && (
        <fieldset className="flex flex-wrap items-center gap-x-4" title={t.tips.kind}>
          <legend className="float-left mr-4 py-2 text-sm font-medium text-slate-300">{t.kind}</legend>
          {(["human", "dog"] as const).map((k) => <label key={k} className="flex min-h-10 cursor-pointer items-center gap-2 text-sm text-slate-100"><input type="radio" name="kind" checked={kind === k} onChange={() => setKind(k)} className="accent-sky-500" />{t.kinds[k]}</label>)}
        </fieldset>
      )}
      {posed && (dogs ? <DogPoser value={dogFigure} onChange={setDogFigure} t={t} /> : <Poser value={figure} onChange={setFigure} t={t} />)}
      <div className="grid gap-3 sm:grid-cols-2">
        <StylePicker styles={config.styles} value={style} onChange={setStyle} t={t} />
        <Label text={style === "custom" ? t.extraCustom : t.extra}><Input value={extra} maxLength={400} placeholder={t.extraPh} onChange={(e) => setExtra(e.target.value)} /></Label>
        {providers.length > 1 && (
          <Label text={t.provider}><Select value={provider} onChange={(e) => setProvider(e.target.value)}>{providers.map(([id, name]) => <option key={id} value={id}>{name}</option>)}</Select></Label>
        )}
        {models.length > 1 && (
          <Label text={t.model}><Select value={model} onChange={(e) => setModel(e.target.value)}>{models.map((m) => <option key={m}>{m}</option>)}</Select></Label>
        )}
        {paid && config.vision_models.length > 0 && (
          <Label text={t.cloud.describe}><Select title={t.cloud.describeHint} value={describe} onChange={(e) => setDescribe(e.target.value)}>
            <option value="">{t.cloud.describeOff}</option>{config.vision_models.map((m) => <option key={m} value={m}>{m.replace(/^.*\/|:free$/g, "")} ({t.cloud.free})</option>)}
          </Select></Label>
        )}
      </div>
      <Looks value={chosenLooks} onChange={dogs ? setDogLooks : setLooks} t={t} dog={dogs} />
      <div className="flex flex-wrap items-center gap-3">
        <Button title={dogs ? t.tips.dogFigure : posed ? t.tips.figure : t.tips.cartoon} disabled={!provider || busy || (paid && left <= 0) || (style === "custom" && !extra.trim()) || (posed && body.clothes === "custom" && !body.clothes_text.trim())} onClick={() => order.mutate({ image_id: imageId, style, extra, provider, ...(paid && { model, ...(describe && { describe }) }), ...(posed && { figure: body }), ...(Object.keys(chosenLooks).length > 0 && { looks: chosenLooks }) })}><Icon name={posed ? "figure" : "wand"} />{posed ? t.makeFigure : p.images.length > 1 ? t.again : t.makeCartoon}</Button>
        {paid && <span className="text-xs text-slate-400">{t.imagesLeft}: {Math.max(0, left)}</span>}
      </div>
      {service && <p className="text-xs text-slate-400">{[t.cloud.sends[service], t.cloud.cost[model as keyof typeof t.cloud.cost], describe && t.cloud.describeSends].filter(Boolean).join(" ")}</p>}
      {service && posed && <Note>{t.cloud.trial}</Note>}
      {provider === "gpu" && <p className="text-xs text-slate-400">{t.gpuHint}</p>}
      {provider === "gpu" && config.cartoon_low && <Note tone="warn">{t.lowCard}</Note>}
      {/* without an image service an old failure cannot be retried: the note above says what is needed instead */}
      {job && (provider || busy) && <JobLine job={job} t={t} />}<Failure error={order.error} t={t} />
    </Card>
  );
}

function ModelCard({ p, imageId, t, config }: Part) {
  const [engine, setEngine] = useState<"ai" | "local" | "hf" | "relief">(config.local_3d ? "local" : config.openrouter ? "ai" : "relief");
  const [depth, setDepth] = useState(8);
  const [invert, setInvert] = useState(false);
  const [colour, setColour] = useState(true);
  const [back, setBack] = useState(true);
  const [quality, setQuality] = useState("normal");
  const [shape, setShape] = useState("triposr");
  const [seed, setSeed] = useState(1);
  const token = !!config.services.huggingface.source;
  const spaces = useQuery({ queryKey: ["spaces"], queryFn: () => api<Record<Space, boolean | null>>("/spaces"), enabled: engine === "hf", staleTime: 300_000 }).data;
  const [space, setSpace] = useState<Space>(config.spaces[0]!);
  const [hfSeed, setHfSeed] = useState(1);
  const order = useOrder(`/projects/${p.id}/model`, p.id);
  const job = latest(p, "model");
  const busy = order.isPending || job?.status === "queued" || job?.status === "running";
  const left = config.models_limit - config.models_today;
  const price = config.price_3d_usd === null ? t.noPrice : `${t.about} ${config.price_3d_usd.toFixed(2)} USD`;
  const go = () => {
    if (engine === "ai" && !confirm(`${t.costAsk} ${price}`)) return;
    order.mutate({ image_id: imageId, engine, depth: depth / 100, invert, colour, back: back && colour && config.local_cartoon, quality, seed: engine === "hf" ? hfSeed : shape === "triposg" ? seed : 1, local_model: shape, ...(engine === "hf" && { cloud_model: space }) });
  };
  return (
    <Card title={t.s3} icon="cube">
      <fieldset className="grid gap-3 sm:grid-cols-2">
        {config.local_3d && <Choice name="engine" checked={engine === "local"} onChange={() => setEngine("local")} icon="chip" title={t.engineLocal} hint={t.engineLocalHint} />}
        <Choice name="engine" checked={engine === "ai"} onChange={() => setEngine("ai")} disabled={!config.openrouter} icon="cloud" title={t.engineAi} hint={t.engineAiHint} />
        <Choice name="engine" checked={engine === "hf"} onChange={() => setEngine("hf")} disabled={!token} icon="cloud" title={t.cloud.hf} hint={token ? t.cloud.hfHint : t.cloud.hfNoToken} />
        <Choice name="engine" checked={engine === "relief"} onChange={() => setEngine("relief")} icon="relief" title={t.engineRelief} hint={t.engineReliefHint} />
      </fieldset>
      {!config.openrouter && !config.local_3d && <Note>{t.noKey}{" "}<a href="#/settings" className="text-sky-300 underline">{t.addKey}</a></Note>}
      {engine === "local" && (
        <div className="grid items-end gap-3 sm:grid-cols-2">
          {config.triposg && <Label text={t.shapeModel}><Select value={shape} onChange={(e) => setShape(e.target.value)}><option value="triposr">{t.shapeFast}</option><option value="triposg">{t.shapeFine}</option></Select></Label>}
          <Label text={t.quality}><Select value={quality} onChange={(e) => setQuality(e.target.value)}><option value="normal">{t.qualityNormal}</option><option value="fast">{t.qualityFast}</option></Select></Label>
          {shape === "triposg" && <Label text={t.variant}><Input type="number" min={1} max={999999} value={seed || ""} onChange={(e) => setSeed(+e.target.value)} /></Label>}
          <label className="flex min-h-10 items-center gap-2 text-sm sm:col-span-2"><input type="checkbox" checked={colour} onChange={(e) => setColour(e.target.checked)} className="size-4 accent-sky-500" />{t.paintModel}</label>
          {colour && config.local_cartoon && <label className="flex min-h-10 items-center gap-2 text-sm sm:col-span-2"><input type="checkbox" checked={back} onChange={(e) => setBack(e.target.checked)} className="size-4 accent-sky-500" />{t.paintBack}</label>}
        </div>
      )}
      {engine === "hf" && (
        <div className="grid items-end gap-3 sm:grid-cols-2">
          <Label text={t.model}><Select value={space} onChange={(e) => setSpace(e.target.value as Space)}>{config.spaces.map((s) => <option key={s} value={s} disabled={spaces?.[s] === false}>{t.cloud.spaces[s]}{spaces?.[s] === false ? ` – ${t.cloud.down}` : ""}</option>)}</Select></Label>
          {space !== "triposr" && <Label text={t.variant}><Input type="number" min={1} max={999999} value={hfSeed || ""} onChange={(e) => setHfSeed(+e.target.value)} /></Label>}
        </div>
      )}
      {engine === "relief" && (
        <div className="grid items-end gap-3 sm:grid-cols-2">
          <Label text={`${t.depth}: ${depth} %`}><input type="range" min={2} max={30} value={depth} onChange={(e) => setDepth(+e.target.value)} className="h-10 w-full accent-sky-500" /></Label>
          <label className="flex min-h-10 items-center gap-2 text-sm"><input type="checkbox" checked={invert} onChange={(e) => setInvert(e.target.checked)} className="size-4 accent-sky-500" />{t.invert}</label>
        </div>
      )}
      <div className="flex flex-wrap items-center gap-3">
        <Button disabled={busy || (engine === "ai" && left <= 0) || (engine === "hf" && (!token || spaces?.[space] === false || !(hfSeed >= 1 && hfSeed <= 999999))) || (engine === "local" && shape === "triposg" && !(seed >= 1 && seed <= 999999))} title={t.tips.model} onClick={go}><Icon name="cube" />{t.make3d}</Button>
        {engine === "ai" && <span className="text-xs text-slate-400">{price} · {t.imagesLeft}: {Math.max(0, left)}</span>}
      </div>
      {engine === "ai" && <p className="text-xs text-slate-400">{t.ai3dSends}</p>}
      {engine === "hf" && <p className="text-xs text-slate-400">{t.cloud.hfSends}</p>}
      {job && <JobLine job={job} t={t} />}<Failure error={order.error} t={t} />
    </Card>
  );
}

const FORMATS = [["3mf", "f3mf"], ["stl", "fstl"], ["obj", "fobj"], ["glb", "fglb"]] as const;

function ResultCard({ p, t }: { p: Project; t: T }) {
  const [chosen, setChosen] = useState<string>();
  const seen = useRef(p.prints.length);
  useEffect(() => { if (p.prints.length > seen.current) setChosen(undefined); seen.current = p.prints.length; }, [p.prints.length]);
  const print = p.prints.find((x) => x.id === chosen) ?? p.prints[0];
  const job = latest(p, "print");
  const [slicer, setSlicer] = useSlicer();
  if (!print) return job ? <Card title={t.s4} icon="download"><JobLine job={job} t={t} /></Card> : null;
  const s = print.stats;
  const label = (x: Print) => {
    const m = p.models.find((y) => y.id === x.model_id);
    const name = { relief: t.engineRelief, ai: t.engineAi, local: t.engineLocal, triposr: `${t.engineLocal}, TripoSR`, triposg: `${t.engineLocal}, TripoSG`, "hf-trellis": "Hugging Face, TRELLIS", "hf-trellis2": "Hugging Face, TRELLIS.2", "hf-triposg": "Hugging Face, TripoSG", "hf-triposr": "Hugging Face, TripoSR" }[m?.engine ?? "ai"];
    return `${name} · ${x.params.size_mm} mm · ${new Date(x.created_at).toLocaleTimeString("sv-SE")}`;
  };
  return (
    <Card title={t.s4} icon="download">
      <div className="grid gap-6 lg:grid-cols-[1fr_20rem]">
        <div className="min-w-0 space-y-4">
          <Suspense fallback={<p className="text-sm text-slate-400">{t.loading3d}</p>}><Viewer url={`/api/prints/${print.id}/glb`} t={t} /></Suspense>
          <a href={`#/paint/${p.id}/${print.id}`} title={t.paint.openHint} className="inline-flex min-h-10 items-center gap-2 rounded-md bg-slate-800 px-4 py-2 text-sm font-medium text-slate-200 hover:bg-slate-700"><Icon name="brush" />{t.paint.open}</a>
          <dl className="grid grid-cols-2 gap-3 text-sm sm:grid-cols-3">
            <div><dt className="text-xs text-slate-400">{t.dims}</dt><dd>{s.size_mm.map((x) => x.toFixed(1)).join(" × ")} mm</dd></div>
            <div><dt className="text-xs text-slate-400">{t.triangles}</dt><dd>{s.faces.toLocaleString("sv-SE")}</dd></div>
            {s.pla_grams_max !== null && <div><dt className="text-xs text-slate-400">{t.weight}</dt><dd>{s.pla_grams_max} g</dd></div>}
          </dl>
          <p className={`text-sm ${s.solid ? "text-emerald-300" : "text-amber-300"}`}>{s.solid ? `✓ ${t.isSolid}` : `⚠ ${t.notSolid}`}</p>
          {s.rebuilt && <Note tone="warn">{t.rebuilt}</Note>}
          {!!s.removed_parts && <p className="text-sm text-slate-300">{t.removed}: {s.removed_parts}</p>}
          {s.parts > 1 && <Note tone="warn">{t.parts}: {s.parts}. {t.partsHint}</Note>}
        </div>
        <div className="min-w-0 space-y-6">
          {p.prints.length > 1 && <Label text={t.version}><Select value={print.id} onChange={(e) => setChosen(e.target.value)}>{p.prints.map((x) => <option key={x.id} value={x.id}>{label(x)}</option>)}</Select></Label>}
          <SlicerSettings value={slicer} onChange={setSlicer} t={t} />
          <div className="space-y-2">
            <h3 className="flex items-center gap-2 text-sm font-semibold"><Icon name="download" />{t.download}</h3>
            {FORMATS.map(([f, hint], i) => (
              <a key={f} href={`/api/prints/${print.id}/${f}${f === "3mf" ? slicerQuery(slicer) : ""}`} download className={`flex min-h-11 items-center gap-3 rounded-md px-3 py-2 text-sm ${i ? "bg-slate-800 hover:bg-slate-700" : "bg-sky-600 text-white hover:bg-sky-500"}`}>
                <Icon name="download" /><strong className="w-10">{f.toUpperCase()}</strong><span className={`text-xs ${i ? "text-slate-300" : "text-sky-50"}`}>{f === "3mf" && s.colours ? t.f3mfColour : t[hint]}</span>
              </a>
            ))}
          </div>
          <PrintForm key={print.id} print={print} p={p} t={t} />
        </div>
      </div>
    </Card>
  );
}

function BaseChooser({ value, onChange, t }: { value: PrintParams["base"]; onChange: (base: PrintParams["base"]) => void; t: T }) {
  const bases = [["none", t.baseNone], ["round", t.baseRound], ["square", t.baseSquare]] as const;
  return (
    <fieldset>
      <legend className="pb-1 text-xs font-medium text-slate-400">{t.base}</legend>
      <div className="grid grid-cols-3 gap-2">
        {bases.map(([base, name]) => (
          <label key={base} title={t.tips.bases[base]} className={`relative flex flex-col items-center gap-1 rounded-lg border p-2 text-center text-xs has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-sky-400 ${value === base ? "border-sky-500 bg-sky-950/40 text-slate-100" : "border-slate-700 text-slate-300 hover:border-slate-500"}`}>
            <input type="radio" name="base" value={base} checked={value === base} onChange={() => onChange(base)} className="absolute inset-0 cursor-pointer opacity-0" />
            <BaseIcon base={base} />{name}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

function PrintForm({ print, p, t }: { print: Print; p: Project; t: T }) {
  const [v, setV] = useState<PrintParams>(printParams(print.params));
  const order = useOrder(`/models/${print.model_id}/print`, p.id);
  const job = latest(p, "print");
  const busy = order.isPending || job?.status === "queued" || job?.status === "running";
  const set = (x: Partial<PrintParams>) => setV({ ...v, ...x });
  const shown = print.stats.colours;
  const made = printParams(print.params);
  const swatches = shown && v.colours === made.colours && v.palette === made.palette ? shown : null;
  const replace = (i: number, hex: string | null) => set({ replace: (shown ?? []).map((_, j) => (j === i ? hex : v.replace[j] ?? null)) });
  return (
    <form className="space-y-3" onSubmit={(e) => { e.preventDefault(); order.mutate(v); }}>
      <Label text={t.colours}><Select value={v.colours} onChange={(e) => set({ colours: +e.target.value, replace: [] })}><option value={0}>{t.coloursOff}</option>{[2, 3, 4, 5, 6, 7, 8].map((n) => <option key={n} value={n}>{n}</option>)}</Select></Label>
      {v.colours > 0 && !swatches && <p className="text-xs text-slate-400">{t.coloursLater}</p>}
      {swatches && (
        <fieldset className="space-y-2">
          <legend className="pb-1 text-xs text-slate-400">{t.coloursHint}</legend>
          {swatches.map((c, i) => {
            const hex = c.painted ? c.hex : v.replace[i] ?? c.auto;
            return (
              <div key={i} className="flex min-h-9 items-center gap-3 text-sm">
                <input type="color" disabled={c.painted} aria-label={`${t.colour} ${i + 1}`} value={hex.toLowerCase()} onChange={(e) => replace(i, e.target.value.toUpperCase())} className="h-9 w-12 shrink-0 cursor-pointer rounded border border-slate-600 bg-slate-900 disabled:cursor-default" />
                <span className="font-mono text-xs">{hex}</span>
                <span className="text-xs tabular-nums text-slate-400">{c.share > 0 && c.share < 0.01 ? "<1" : Math.round(c.share * 100)} %</span>
                {c.painted && <span className="ml-auto text-xs text-slate-400">{t.paint.byHand}</span>}
                {!c.painted && v.replace[i] && <button type="button" onClick={() => replace(i, null)} className="ml-auto text-xs text-sky-300 underline">{t.colourReset}</button>}
              </div>
            );
          })}
        </fieldset>
      )}
      {made.paint && <label className="flex min-h-10 items-center gap-2 text-sm"><input type="checkbox" checked={!!v.paint} onChange={(e) => set({ paint: e.target.checked ? made.paint : null })} className="size-4 accent-sky-500" />{t.paint.keep}</label>}
      {v.colours > 0 && <Label text={t.palette}><Select value={v.palette} onChange={(e) => set({ palette: e.target.value as PrintParams["palette"], replace: [] })}><option value="clean">{t.paletteClean}</option><option value="exact">{t.paletteExact}</option></Select></Label>}
      {v.colours > 0 && <Label text={t.smooth}><Select value={v.smooth} onChange={(e) => set({ smooth: e.target.value as PrintParams["smooth"] })}><option value="low">{t.smoothLow}</option><option value="normal">{t.smoothNormal}</option><option value="high">{t.smoothHigh}</option></Select></Label>}
      <label className="flex min-h-10 items-center gap-2 text-sm"><input type="checkbox" checked={v.drop_loose} onChange={(e) => set({ drop_loose: e.target.checked })} className="size-4 accent-sky-500" />{t.dropLoose}</label>
      <Label text={t.size}><Input type="number" min={10} max={1000} step="any" required value={v.size_mm || ""} onChange={(e) => set({ size_mm: +e.target.value })} /></Label>
      <div>
        <label className="flex min-h-10 items-center gap-2 text-sm"><input type="checkbox" checked={v.level} onChange={(e) => set({ level: e.target.checked })} className="size-4 accent-sky-500" />{t.level}</label>
        <p className="text-xs text-slate-400">{t.levelHint}</p>
      </div>
      <BaseChooser value={v.base} onChange={(base) => set({ base })} t={t} />
      {v.base !== "none" && <Label text={t.baseMm}><Input type="number" min={1} max={20} step="any" required value={v.base_mm || ""} onChange={(e) => set({ base_mm: +e.target.value })} /></Label>}
      {v.base !== "none" && (
        <div>
          <label className="flex min-h-10 items-center gap-2 text-sm"><input type="checkbox" checked={v.post} onChange={(e) => set({ post: e.target.checked })} className="size-4 accent-sky-500" />{t.post}</label>
          <p className="text-xs text-slate-400">{t.postHint}</p>
        </div>
      )}
      {v.base !== "none" && (
        <Label text={t.baseLabel}>
          <Input type="text" maxLength={40} value={v.label} placeholder={t.baseLabelPlaceholder} onChange={(e) => set({ label: e.target.value })} />
          <p className="pt-1 text-xs text-slate-400">{t.baseLabelHint}</p>
        </Label>
      )}
      <Label text={t.faces}><Select value={v.max_faces} onChange={(e) => set({ max_faces: +e.target.value })}>{[20_000, 50_000, 100_000, 200_000, 500_000].map((n) => <option key={n} value={n}>{n.toLocaleString("sv-SE")}</option>)}</Select></Label>
      <Label text={t.solid}><Select value={v.solid} onChange={(e) => set({ solid: e.target.value as PrintParams["solid"] })}><option value="auto">{t.solidAuto}</option><option value="always">{t.solidAlways}</option><option value="off">{t.solidOff}</option></Select></Label>
      <Button type="submit" variant="ghost" className="w-full" title={t.tips.apply} disabled={busy}><Icon name="refresh" />{t.apply}</Button>
      {job && <JobLine job={job} t={t} />}<Failure error={order.error} t={t} />
    </form>
  );
}
