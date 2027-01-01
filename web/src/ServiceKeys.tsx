import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { api, type ApiError, type Config } from "./api.ts";
import { errorText, type T } from "./i18n.ts";
import { Icon } from "./icons.tsx";
import { Button, Card, Input, Label, Note } from "./ui.tsx";

export const EXTRA_SERVICES = ["xai", "cloudflare", "huggingface"] as const;
type Service = (typeof EXTRA_SERVICES)[number];
const EXAMPLE = { xai: "xai-…", cloudflare: "", huggingface: "hf_…" };

/** Keys for the optional cloud services. Write-only: the server shows the last four characters and nothing more. */
export function ServiceKeys({ t, config }: { t: T; config: Config }) {
  return (
    <Card title={t.cloud.title}>
      <p className="text-sm text-slate-300">{t.cloud.intro}</p>
      <div className="divide-y divide-slate-800">
        {EXTRA_SERVICES.map((s) => <ServiceKey key={s} service={s} t={t} state={config.services[s]} />)}
      </div>
      <Note tone="warn">{t.cloud.safe}</Note>
    </Card>
  );
}

function ServiceKey({ service, t, state }: { service: Service; t: T; state: Config["services"][Service] }) {
  const qc = useQueryClient();
  const [key, setKey] = useState("");
  const [account, setAccount] = useState("");
  const path = `/settings/keys/${service}`, name = t.cloud.names[service];
  const done = () => qc.invalidateQueries({ queryKey: ["config"] });
  const save = useMutation({
    mutationFn: () => api(path, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key: key.trim(), account: account.trim() }) }),
    onSuccess: () => { setKey(""); setAccount(""); return done(); },
  });
  const remove = useMutation({ mutationFn: () => api(path, { method: "DELETE" }), onMutate: () => save.reset(), onSuccess: done });
  const error = (save.error ?? remove.error) as ApiError | null;
  const busy = save.isPending || remove.isPending;
  return (
    <details className="group py-3">
      <summary className="flex cursor-pointer flex-wrap items-center justify-between gap-2 text-sm font-medium text-slate-100">
        {name}
        <span className={state.source ? "text-emerald-300" : "font-normal text-slate-400"}>
          {state.source ? <>✓ <span className="font-mono">{state.hint}</span>{state.source === "env" && ` (${t.keyEnv})`}</> : t.cloud.off}
        </span>
      </summary>
      <form className="mt-3 space-y-3" onSubmit={(e) => { e.preventDefault(); remove.reset(); save.mutate(); }}>
        <p className="text-sm text-slate-300">{t.cloud.hints[service]}</p>
        {service === "cloudflare" && <Label text={t.cloud.account}><Input autoComplete="off" spellCheck={false} value={account} onChange={(e) => setAccount(e.target.value)} /></Label>}
        <Label text={`${t.cloud.key} ${name}`}><Input type="password" autoComplete="off" spellCheck={false} placeholder={EXAMPLE[service]} value={key} onChange={(e) => setKey(e.target.value)} /></Label>
        <div className="flex flex-wrap gap-3">
          <Button type="submit" disabled={busy || key.trim().length < 10 || (service === "cloudflare" && !account.trim())}><Icon name="check" />{t.keySave}</Button>
          {state.source === "gui" && <Button variant="danger" disabled={busy} onClick={() => { if (confirm(`${name}: ${t.keyRemoveAsk}`)) remove.mutate(); }}><Icon name="trash" />{t.keyRemove}</Button>}
        </div>
        {save.isSuccess && <p role="status" className="text-sm text-emerald-300">{t.cloud.saved}</p>}
        {error && <p role="alert" className="text-sm text-rose-300">{errorText(t, error.code, error.detail)}</p>}
      </form>
    </details>
  );
}
