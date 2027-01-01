import { QueryClient, QueryClientProvider, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { lazy, StrictMode, Suspense, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { api, type ApiError, type Config, type ProjectRow } from "./api.ts";
import { dicts, errorText, type Lang, type T } from "./i18n.ts";
import { Icon } from "./icons.tsx";
import { unsaved } from "./leave.ts";
import { ProjectPage } from "./ProjectPage.tsx";
import { Settings } from "./Settings.tsx";
import "./style.css";
import { UpdateBanner } from "./Update.tsx";
import { Button, Card, Spinner } from "./ui.tsx";

const PaintPage = lazy(() => import("./PaintPage.tsx"));
const route = () => (location.hash === "#/settings" ? "settings" : /^#\/p\/([0-9a-f]{24})$/.exec(location.hash)?.[1]);
const painting = () => /^#\/paint\/([0-9a-f]{24})\/([0-9a-f]{24})$/.exec(location.hash);

function App() {
  const [lang, setLang] = useState<Lang>(() => (localStorage.getItem("lang") === "en" ? "en" : "sv"));
  const [id, setId] = useState(route);
  const [paint, setPaint] = useState(painting);
  const at = useRef(location.hash);
  useEffect(() => {
    const h = () => {
      if (location.hash === at.current) return;
      if (unsaved.text && !confirm(unsaved.text)) { history.pushState(null, "", at.current); return; }
      at.current = location.hash;
      setId(route());
      setPaint(painting());
    };
    addEventListener("hashchange", h);
    return () => removeEventListener("hashchange", h);
  }, []);
  useEffect(() => { document.documentElement.lang = lang; localStorage.setItem("lang", lang); }, [lang]);
  const t = dicts[lang];
  const { data: config, error } = useQuery({ queryKey: ["config"], queryFn: () => api<Config>("/config"), refetchInterval: 60_000 });
  return (
    <div className="mx-auto min-h-screen max-w-6xl px-4 py-6">
      <header className="mb-6 flex flex-wrap items-center gap-x-4 gap-y-2">
        <a href="#/" className="flex items-center gap-3"><img src="/icon.png" alt="" className="size-9 rounded" /><span><span className="block font-semibold text-slate-100">3D Generator</span><span className="block text-xs text-slate-400">{t.tagline}</span></span></a>
        <nav className="ml-auto flex flex-wrap items-center justify-end gap-2 whitespace-nowrap sm:gap-3">
          {(id || paint) && <a href="#/" className="inline-flex min-h-10 items-center gap-1.5 text-sm text-sky-300 hover:underline"><Icon name="back" />{t.back}</a>}
          {id !== "settings" && <a href="#/settings" title={t.tips.settings} className="inline-flex min-h-10 items-center gap-1.5 text-sm text-sky-300 hover:underline"><Icon name="settings" />{t.settings}</a>}
          <Button variant="ghost" lang={lang === "sv" ? "en" : "sv"} title={t.tips.language} onClick={() => setLang(lang === "sv" ? "en" : "sv")}><Icon name="language" className="size-4 max-sm:hidden" />{lang === "sv" ? "English" : "Svenska"}</Button>
        </nav>
      </header>
      {config?.updates && <UpdateBanner t={t} />}
      <main>
        {config ? (paint ? <Suspense fallback={<Spinner />}><PaintPage key={paint[0]} pid={paint[1]!} printId={paint[2]!} t={t} /></Suspense> : id === "settings" ? <Settings t={t} lang={lang} config={config} /> : id ? <ProjectPage key={id} id={id} t={t} config={config} /> : <Home t={t} />)
          : error ? <p role="alert" className="text-rose-300">{errorText(t, (error as ApiError).code)}</p> : <Spinner />}
      </main>
      <footer className="mt-10 text-xs text-slate-500">{config?.version && <span className="mr-2 text-slate-400">3D Generator v{config.version}</span>}{config?.local_3d ? t.openLocal : t.open}</footer>
    </div>
  );
}

function Home({ t }: { t: T }) {
  const qc = useQueryClient();
  const [over, setOver] = useState(false);
  const { data } = useQuery({ queryKey: ["projects"], queryFn: () => api<ProjectRow[]>("/projects"), refetchInterval: 10_000 });
  const upload = useMutation({
    mutationFn: (file: File) => {
      const body = new FormData();
      body.set("file", file);
      return api<{ id: string }>("/projects", { method: "POST", body });
    },
    onSuccess: (r) => { void qc.invalidateQueries({ queryKey: ["projects"] }); location.hash = `#/p/${r.id}`; },
  });
  const remove = useMutation({
    mutationFn: (id: string) => api(`/projects/${id}`, { method: "DELETE" }),
    onSettled: () => qc.invalidateQueries({ queryKey: ["projects"] }),
  });
  const err = (upload.error ?? remove.error) as ApiError | null;
  const send = (f?: File | null) => { if (f && !upload.isPending) upload.mutate(f); };
  return (
    <div className="space-y-6">
      <label
        onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); send(e.dataTransfer.files[0]); }}
        className={`flex min-h-48 cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed p-6 text-center focus-within:border-sky-400 ${over ? "border-sky-400 bg-sky-950/40" : "border-slate-700 hover:border-slate-500"}`}
      >
        <input type="file" accept="image/jpeg,image/png,image/webp" className="sr-only" aria-label={t.newProject} disabled={upload.isPending} onChange={(e) => { send(e.target.files?.[0]); e.target.value = ""; }} />
        {upload.isPending ? <span className="flex items-center gap-2"><Spinner />{t.uploading}</span> : <><Icon name="upload" className="size-10 text-sky-300" /><span className="text-base font-medium text-slate-100">{t.drop}</span><span className="max-w-md text-sm text-slate-400">{t.dropHint}</span></>}
      </label>
      {err && <p role="alert" className="text-sm text-rose-300">{errorText(t, err.code, err.detail)}</p>}
      <Card title={t.projects} icon="picture">
        {data?.length === 0 && <p className="py-4 text-center text-sm text-slate-400">{t.noProjects}</p>}
        <ul className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-4">
          {data?.map((p) => (
            <li key={p.id} className="min-w-0 overflow-hidden rounded-lg border border-slate-800 bg-slate-950/50">
              <a href={`#/p/${p.id}`} className="block hover:bg-slate-900">
                {p.image_id && <img src={`/api/images/${p.image_id}?thumb=1`} alt="" loading="lazy" className="h-36 w-full bg-white object-contain" />}
                <span className="block truncate px-3 pt-2 text-sm font-medium">{p.name}</span>
              </a>
              <div className="flex items-center justify-between gap-2 px-3 py-1 text-xs text-slate-400">
                <span className="flex items-center gap-1">{p.active ? <><Spinner />{t.working}</> : `${p.models} ${t.models}`}</span>
                <button type="button" aria-label={`${t.remove} ${p.name}`} className="inline-flex min-h-10 items-center gap-1 px-1 text-rose-300 hover:underline" onClick={() => { if (confirm(t.removeAsk)) remove.mutate(p.id); }}><Icon name="trash" />{t.remove}</button>
              </div>
            </li>
          ))}
        </ul>
      </Card>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode><QueryClientProvider client={new QueryClient()}><App /></QueryClientProvider></StrictMode>,
);
