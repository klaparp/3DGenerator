import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { api, type ApiError, type Config, post, type PrefetchState } from "./api.ts";
import { errorText, type T } from "./i18n.ts";
import { Icon } from "./icons.tsx";
import { ServiceKeys } from "./ServiceKeys.tsx";
import { UpdateCard } from "./Update.tsx";
import { Button, Card, Input, Label, Note } from "./ui.tsx";

const PATH = "/settings/openrouter-key";

export function Settings({ t, lang, config }: { t: T; lang: string; config: Config }) {
  const qc = useQueryClient();
  const [key, setKey] = useState("");
  const done = () => qc.invalidateQueries({ queryKey: ["config"] });
  const save = useMutation({
    mutationFn: () => api(PATH, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key: key.trim() }) }),
    onSuccess: () => { setKey(""); return done(); },
  });
  const remove = useMutation({ mutationFn: () => api(PATH, { method: "DELETE" }), onMutate: () => save.reset(), onSuccess: done });
  const error = (save.error ?? remove.error) as ApiError | null;
  const busy = save.isPending || remove.isPending;

  const pf = useQuery({
    queryKey: ["prefetch"], queryFn: () => api<PrefetchState>("/prefetch"), initialData: config.prefetch,
    refetchInterval: (q) => (q.state.data?.running ? 1200 : false),
  }).data;
  const startPrefetch = useMutation({ mutationFn: () => post<PrefetchState>("/prefetch", {}), onSuccess: (d) => qc.setQueryData(["prefetch"], d) });
  const pfStage = { cutout: t.prefetchCutout, model3d: t.prefetchModel3d, cartoon: t.prefetchCartoon };
  const lan = useMutation({
    mutationFn: (localhost_only: boolean) => api("/settings/lan", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ localhost_only }) }),
    onSuccess: done,
  });
  return (
    <div className="mx-auto max-w-2xl space-y-6">
      <h1 className="text-xl font-semibold text-slate-100">{t.settings}</h1>
      {config.updates && <UpdateCard t={t} lang={lang} />}
      <Card title={t.keyTitle}>
        <p className="text-sm text-slate-300">{t.keyIntro}</p>
        <p className={`text-sm font-medium ${config.openrouter ? "text-emerald-300" : "text-amber-300"}`}>
          {config.openrouter ? <>✓ {t.keyOn}: <span className="font-mono">{config.key_hint}</span>{config.key_source === "env" && ` (${t.keyEnv})`}</> : t.keyOff}
        </p>
        <form className="space-y-3" onSubmit={(e) => { e.preventDefault(); remove.reset(); save.mutate(); }}>
          <Label text={t.keyNew}><Input type="password" autoComplete="off" spellCheck={false} placeholder="sk-or-v1-…" value={key} onChange={(e) => setKey(e.target.value)} /></Label>
          <div className="flex flex-wrap gap-3">
            <Button type="submit" disabled={busy || key.trim().length < 10}><Icon name="check" />{t.keySave}</Button>
            {config.key_source === "gui" && <Button variant="danger" disabled={busy} onClick={() => { if (confirm(t.keyRemoveAsk)) remove.mutate(); }}><Icon name="trash" />{t.keyRemove}</Button>}
          </div>
        </form>
        {save.isSuccess && <p role="status" className="text-sm text-emerald-300">{t.keySaved}</p>}
        {error && <p role="alert" className="text-sm text-rose-300">{errorText(t, error.code, error.detail)}</p>}
        <Note tone="warn">{t.keySafe}</Note>
      </Card>
      <ServiceKeys t={t} config={config} />
      <Card title={t.usage}>
        <p className="text-sm">{config.images_today} / {config.images_limit} {t.usageImages} · {config.models_today} / {config.models_limit} {t.usageModels}</p>
      </Card>
      {config.prefetch.available && (
        <Card title={t.prefetchTitle}>
          <p className="text-sm text-slate-300">{t.prefetchIntro}</p>
          {pf.running ? (
            <div className="space-y-1.5">
              <p className="text-sm text-slate-200">{pf.stage ? pfStage[pf.stage] : t.prefetchRunning} — {pf.percent}%</p>
              <div className="h-2 w-full overflow-hidden rounded bg-slate-800"><div className="h-full bg-sky-500 transition-[width]" style={{ width: `${pf.percent}%` }} /></div>
            </div>
          ) : pf.done ? <p className="text-sm font-medium text-emerald-300">{t.prefetchDone}</p> : null}
          <div className="flex flex-wrap gap-3">
            <Button disabled={pf.running} onClick={() => startPrefetch.mutate()}><Icon name="download" />{pf.running ? t.prefetchRunning : t.prefetchStart}</Button>
          </div>
          {startPrefetch.error && <p role="alert" className="text-sm text-rose-300">{errorText(t, (startPrefetch.error as ApiError).code, (startPrefetch.error as ApiError).detail)}</p>}
          {pf.error && !pf.running && <p role="alert" className="text-sm text-rose-300">{errorText(t, pf.error)}</p>}
          <Note>{t.prefetchNote}</Note>
        </Card>
      )}
      {config.updates && (
        <Card title={t.lanTitle}>
          <p className="text-sm text-slate-300">{t.lanIntro}</p>
          <p className={`text-sm font-medium ${config.localhost_only ? "text-amber-300" : "text-emerald-300"}`}>{config.localhost_only ? t.lanRestricted : t.lanOn}</p>
          <div className="flex flex-wrap gap-3">
            <Button variant={config.localhost_only ? "primary" : "ghost"} disabled={lan.isPending} onClick={() => lan.mutate(!config.localhost_only)}><Icon name="cloud" />{config.localhost_only ? t.lanAllow : t.lanRestrict}</Button>
          </div>
          {lan.isSuccess && <p role="status" className="text-sm text-amber-300">{t.lanRestart}</p>}
        </Card>
      )}
      {config.telemetry && (
        <Card title={t.teleTitle}>
          <p className="text-sm text-slate-300">{t.teleIntro}</p>
          <p className="text-sm font-medium text-emerald-300">✓ {t.teleNoImages}</p>
          <p className="text-sm text-slate-400">{t.teleKey}: <span className="font-mono">{config.telemetry.key}</span></p>
          <Note>{t.teleOff}</Note>
        </Card>
      )}
    </div>
  );
}
