import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { api, post, type ApiError, type Update } from "./api.ts";
import { errorText, type T } from "./i18n.ts";
import { Icon } from "./icons.tsx";
import { Button, Card, Note, Spinner } from "./ui.tsx";

const KEY = ["update"];

/** Only the portable version has updates. During an installation the server is away for a while; the last answer is kept meanwhile. */
function useUpdate() {
  const qc = useQueryClient();
  const query = useQuery({ queryKey: KEY, queryFn: () => api<Update>("/update"), retry: false, refetchInterval: (q) => (q.state.data?.stage || q.state.error ? 1500 : 60_000) });
  const done = (u: Update) => qc.setQueryData(KEY, u);
  const check = useMutation({ mutationFn: () => post<Update>("/update/check", {}), onSuccess: done });
  const install = useMutation({ mutationFn: () => post<Update>("/update/install", {}), onSuccess: done });
  return { data: query.data, away: !!query.error, check, install };
}

function Action({ t, u }: { t: T; u: ReturnType<typeof useUpdate> }) {
  const d = u.data!;
  if (d.stage) return <p role="status" className="flex items-center gap-2 text-sm"><Spinner />{d.stage === "downloading" && !u.away ? `${t.updDownloading} ${d.percent} %` : t.updInstalling}</p>;
  return d.version ? <Button disabled={u.install.isPending} onClick={() => u.install.mutate()}><Icon name="download" />{t.updInstall}</Button> : null;
}

function Problem({ t, u }: { t: T; u: ReturnType<typeof useUpdate> }) {
  const code = ((u.install.error ?? u.check.error) as ApiError | null)?.code ?? (u.data!.stage ? null : u.data!.error);
  return code ? <p role="alert" className="text-sm text-rose-300">{errorText(t, code)}</p> : null;
}

export function UpdateBanner({ t }: { t: T }) {
  const u = useUpdate();
  const first = useRef<string>(undefined);
  const now = u.data?.current;
  useEffect(() => {
    if (!now) return;
    if (first.current && first.current !== now) location.reload(); // the new version answers: load its page
    first.current ??= now;
  }, [now]);
  if (!u.data || !(u.data.version || u.data.stage || u.data.error)) return null;
  return (
    <section aria-label={t.updTitle} className="mb-6 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-sky-700 bg-sky-950/50 px-4 py-3">
      <div className="min-w-0 space-y-1">
        {u.data.version && <p className="text-sm font-medium text-slate-100">{t.updFound.replace("{v}", u.data.version)}</p>}
        {u.data.version && u.data.notes && <details className="text-sm text-slate-300"><summary className="cursor-pointer">{t.updNews}</summary><p className="mt-1 whitespace-pre-line break-words">{u.data.notes}</p></details>}
        <Problem t={t} u={u} />
      </div>
      <Action t={t} u={u} />
    </section>
  );
}

export function UpdateCard({ t, lang }: { t: T; lang: string }) {
  const u = useUpdate();
  if (!u.data) return null;
  const at = u.data.checked_at;
  return (
    <Card title={t.updTitle}>
      <p className="text-sm">{t.updCurrent}: <span className="font-mono">{u.data.current}</span></p>
      <p className="text-sm text-slate-300">
        {u.data.version ? t.updFound.replace("{v}", u.data.version) : at ? t.updNone : t.updNever}
        {at && ` (${t.updChecked} ${new Date(at).toLocaleString(lang === "sv" ? "sv-SE" : "en-GB", { dateStyle: "short", timeStyle: "short" })})`}
      </p>
      {!u.data.stage && <Button variant="ghost" disabled={u.check.isPending} onClick={() => { u.install.reset(); u.check.mutate(); }}><Icon name="refresh" />{u.check.isPending ? t.updChecking : t.updCheck}</Button>}
      {(u.check.error as ApiError | null) && <p role="alert" className="text-sm text-rose-300">{errorText(t, (u.check.error as ApiError).code)}</p>}
      <Note>{t.updHint}</Note>
    </Card>
  );
}
