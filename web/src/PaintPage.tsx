import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { active, api, type ApiError, type Print, type Project } from "./api.ts";
import type { T } from "./i18n.ts";
import { Icon, type IconName } from "./icons.tsx";
import { unsaved } from "./leave.ts";
import { encode, fromBase64, NONE, Painting, Surface, type Vec } from "./paint.ts";
import { Failure, JobLine, useOrder } from "./ProjectPage.tsx";
import { createStage, loadGlb, type Stage } from "./stage.ts";
import { Button, Card, Note, Spinner } from "./ui.tsx";

const GREY = "#C8C8C8"; // what the server gives unpainted triangles in a version without filament colours
const TOOLS = ["brush", "fill", "eraser", "pipette"] as const;
type Tool = (typeof TOOLS)[number];
type Faces = { painted: string | null; auto: string | null };

/** Linear 8-bit colour, as the GLB stores it. */
const linear = (hex: string) => new THREE.Color(hex).toArray().map((v) => Math.round(v * 255)) as Vec;

/** The loaded model with everything that changes while painting. Kept outside React: a stroke must not wait for a render. */
class Canvas {
  readonly surface: Surface;
  readonly painting: Painting;
  readonly start: Uint8Array;
  readonly span: number;
  readonly palette: string[]; // the version's own filaments first, each colour once
  private auto: Uint8Array; // palette number per triangle under the paint
  private rgb: Vec[];
  private colour: THREE.BufferAttribute;
  private ring = new THREE.Group();
  private ray = new THREE.Raycaster();
  private frame = 0;

  constructor(readonly stage: Stage, model: THREE.Object3D, print: Print, faces: Faces) {
    const meshes: THREE.Mesh[] = [];
    model.traverse((o) => { if (o instanceof THREE.Mesh) meshes.push(o); });
    if (meshes.length !== 1) throw new Error("one mesh expected"); // the triangle numbers are those of the server
    // Three corners of its own for every triangle, so that each can have its own colour. Millimetres from here on.
    const geometry = meshes[0]!.geometry.toNonIndexed().scale(1000, 1000, 1000);
    meshes[0]!.geometry.dispose();
    const pos = geometry.getAttribute("position").array as Float32Array, n = pos.length / 9;
    if (!geometry.getAttribute("normal")) geometry.computeVertexNormals();
    this.surface = new Surface(pos);

    const table = (print.stats.colours ?? []).map((c) => c.hex);
    this.palette = [...new Set(table.length ? table : [GREY])];
    this.rgb = this.palette.map(linear);
    const number = table.map((h) => this.palette.indexOf(h)), old = geometry.getAttribute("color");
    const near = new Map<number, number>(); // GLB colour -> palette number
    const seen = (f: number) => {
      if (!table.length || !old) return 0;
      const c = [old.getX(f * 3), old.getY(f * 3), old.getZ(f * 3)].map((v) => Math.round(v * 255)) as Vec, key = c[0] * 65536 + c[1] * 256 + c[2];
      let k = near.get(key);
      if (k === undefined) {
        const far = this.rgb.map((r) => Math.hypot(r[0] - c[0], r[1] - c[1], r[2] - c[2]));
        near.set(key, k = far.indexOf(Math.min(...far)));
      }
      return k;
    };
    const auto = faces.auto && fromBase64(faces.auto), painted = faces.painted && fromBase64(faces.painted);
    const fixed = new Uint8Array(n);
    this.auto = new Uint8Array(n);
    this.start = new Uint8Array(n).fill(NONE);
    for (let f = 0; f < n; f++) {
      if (auto && auto[f] === NONE) fixed[f] = 1;
      this.auto[f] = auto && !fixed[f] ? number[auto[f]!] ?? 0 : seen(f);
      if (painted && painted[f] !== NONE) this.start[f] = number[painted[f]!]!;
    }
    this.painting = new Painting(this.start, fixed);
    this.colour = new THREE.BufferAttribute(new Uint8Array(n * 12).fill(255), 4, true);
    this.colour.setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute("color", this.colour);
    this.show(Array.from({ length: n }, (_, f) => f));

    const mesh = new THREE.Mesh(geometry, new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide }));
    this.span = stage.show(mesh);
    const circle = Array.from({ length: 48 }, (_, i) => new THREE.Vector3(Math.cos((i * Math.PI) / 24), Math.sin((i * Math.PI) / 24), 0));
    for (const [colour, size] of [[0x000000, 1.03], [0xffffff, 1]] as const) { // seen on any colour
      const line = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(circle), new THREE.LineBasicMaterial({ color: colour, depthTest: false, transparent: true }));
      line.scale.setScalar(size);
      this.ring.add(line);
    }
    this.ring.visible = false;
    this.ring.renderOrder = 1;
    stage.scene.add(this.ring);
  }

  colourOf(f: number) { const l = this.painting.labels[f]!; return l === NONE ? this.auto[f]! : l; }
  /** The palette number of a colour, which is added when it is new. */
  add(hex: string) {
    const at = this.palette.indexOf(hex);
    if (at >= 0) return at;
    this.rgb.push(linear(hex));
    return this.palette.push(hex) - 1;
  }
  /** Shows the current colour of these triangles. */
  show(faces: number[]) {
    if (!faces.length) return;
    const a = this.colour.array;
    let from = Infinity, to = 0;
    for (const f of faces) {
      const [r, g, b] = this.rgb[this.colourOf(f)]!;
      for (let i = f * 12; i < f * 12 + 12; i += 4) { a[i] = r; a[i + 1] = g; a[i + 2] = b; }
      if (f < from) from = f;
      if (f > to) to = f;
    }
    this.colour.addUpdateRange(from * 12, (to - from + 1) * 12);
    this.colour.needsUpdate = true;
    this.redraw();
  }
  redraw() { this.frame ||= requestAnimationFrame(() => { this.frame = 0; this.stage.draw(); }); }

  hit(x: number, y: number) {
    const { camera, renderer } = this.stage, r = renderer.domElement.getBoundingClientRect();
    this.ray.setFromCamera(new THREE.Vector2(((x - r.left) / r.width) * 2 - 1, 1 - ((y - r.top) / r.height) * 2), camera);
    const o = this.ray.ray.origin.toArray() as Vec, d = this.ray.ray.direction.toArray() as Vec, h = this.surface.hit(o, d);
    return h && { ...h, eye: [-d[0], -d[1], -d[2]] as Vec, away: Math.hypot(h.point[0] - o[0], h.point[1] - o[1], h.point[2] - o[2]) };
  }
  brush(x: number, y: number, radius: number) {
    const h = this.hit(x, y);
    if (h) this.show(this.painting.add(this.surface.brush(h.face, h.point, radius, h.eye)));
    return h;
  }
  /** One screen pixel in millimetres at this distance. */
  pixel(away: number) { return (2 * away * Math.tan((this.stage.camera.fov * Math.PI) / 360)) / this.stage.renderer.domElement.clientHeight; }
  cursor(at: ReturnType<Canvas["hit"]>, radius: number) {
    if (!at && !this.ring.visible) return;
    this.ring.visible = !!at;
    if (at) {
      const n = this.surface.normal.subarray(at.face * 3, at.face * 3 + 3);
      this.ring.position.set(...at.point);
      this.ring.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), new THREE.Vector3(n[0], n[1], n[2]));
      this.ring.scale.setScalar(radius);
    }
    this.redraw();
  }
  dispose() { cancelAnimationFrame(this.frame); this.stage.dispose(); }
}

export default function PaintPage({ pid, printId, t }: { pid: string; printId: string; t: T }) {
  const { data: p, error } = useQuery({
    queryKey: ["project", pid], queryFn: () => api<Project>(`/projects/${pid}`),
    refetchInterval: (q) => (active(q.state.data) ? 1500 : false),
    retry: (n, e) => (e as ApiError).code !== "not_found" && n < 3,
  });
  const print = p?.prints.find((x) => x.id === printId);
  if (error && !p) return <Failure error={error} t={t} />;
  if (!p) return <Spinner />;
  return (
    <Card title={t.paint.title} icon="brush" action={<a href={`#/p/${pid}`} className="inline-flex min-h-10 items-center gap-1.5 text-sm text-sky-300 hover:underline"><Icon name="back" />{t.paint.back}</a>}>
      {print ? <Editor p={p} print={print} t={t} /> : <p role="alert" className="text-sm text-rose-300">{t.err.not_found}</p>}
    </Card>
  );
}

const Tick = ({ on, icon, name, hint, disabled, onClick }: { on: boolean; icon: IconName; name: string; hint?: string; disabled?: boolean; onClick: () => void }) => (
  <button type="button" aria-pressed={on} title={hint} disabled={disabled} onClick={onClick} className={`inline-flex min-h-11 flex-1 items-center justify-center gap-2 rounded-md border px-3 text-sm disabled:cursor-not-allowed disabled:opacity-50 ${on ? "border-sky-500 bg-sky-950/60 text-white" : "border-slate-700 text-slate-300 hover:border-slate-500"}`}><Icon name={icon} />{name}</button>
);

function Editor({ p, print, t }: { p: Project; print: Print; t: T }) {
  const box = useRef<HTMLDivElement>(null);
  const canvas = useRef<Canvas>(null);
  const [state, setState] = useState<"loading" | "ready" | "error">("loading");
  const [turn, setTurn] = useState(false);
  const [tool, setTool] = useState<Tool>("brush");
  const [label, setLabel] = useState(0);
  const [size, setSize] = useState(5); // diameter, mm
  const [own, setOwn] = useState("#e11d48");
  const [version, setVersion] = useState(0); // counts finished changes, so that the buttons follow
  const changed = useCallback(() => setVersion((v) => v + 1), []);
  const order = useOrder<{ colours: string[]; faces: string }>(`/prints/${print.id}/paint`, p.id, version);
  const qc = useQueryClient();
  const [sent, setSent] = useState<string>();
  const job = p.jobs.find((j) => j.id === sent);
  const saving = order.isPending || (!!sent && (!job || job.status === "queued" || job.status === "running" || job.status === "done"));
  const busy = saving || active(p);
  const c = canvas.current, paint = c?.painting;
  const dirty = !!paint?.changed;
  const allowed = tool === "eraser" || tool === "pipette" || !paint || paint.allows(label);

  const now = useRef({ turn, tool, label, radius: size / 2, saving });
  now.current = { turn, tool, label, radius: size / 2, saving };

  useEffect(() => {
    let dead = false, stage: Stage;
    try { stage = createStage(box.current!); } catch { setState("error"); return; }
    const el = stage.renderer.domElement;
    const stop = new AbortController(), on = <K extends keyof HTMLElementEventMap>(type: K, f: (e: HTMLElementEventMap[K]) => void) => el.addEventListener(type, f, { signal: stop.signal });
    Promise.all([loadGlb(`/api/prints/${print.id}/glb`), api<Faces>(`/prints/${print.id}/paint`)]).then(([model, faces]) => {
      if (dead) return;
      const c = canvas.current = new Canvas(stage, model, print, faces);
      const fingers = new Set<number>();
      let last: { x: number; y: number } | null = null, tap: { x: number; y: number } | null = null;
      const finish = () => { if (last) { c.painting.end(); last = null; changed(); } };
      const drop = () => { if (last) { c.show(c.painting.cancel()); last = null; } tap = null; };
      on("pointerdown", (e) => {
        fingers.add(e.pointerId);
        const { turn, tool, label, radius, saving } = now.current;
        if (fingers.size > 1) return drop(); // a second finger turns the model, so the first did not mean to paint
        if (turn || saving || e.button !== 0) return;
        if (tool === "fill" || tool === "pipette") { tap = { x: e.clientX, y: e.clientY }; return; }
        const to = tool === "eraser" ? NONE : label;
        if (!c.painting.allows(to)) return;
        last = { x: e.clientX, y: e.clientY };
        c.painting.begin(to);
        c.brush(last.x, last.y, radius);
      });
      on("pointermove", (e) => {
        const { turn, tool, radius } = now.current;
        const round = !turn && (tool === "brush" || tool === "eraser");
        if (!last) return c.cursor(round && e.pointerType !== "touch" && !e.buttons ? c.hit(e.clientX, e.clientY) : null, radius);
        // A quick stroke jumps far between two events: fill in the way there.
        const dx = e.clientX - last.x, dy = e.clientY - last.y, end = c.hit(e.clientX, e.clientY);
        const step = Math.max(2, (radius * 0.4) / c.pixel(end?.away ?? c.stage.camera.position.distanceTo(c.stage.controls.target)));
        const steps = Math.min(60, Math.ceil(Math.hypot(dx, dy) / step));
        for (let i = 1; i <= steps; i++) c.brush(last.x + (dx * i) / steps, last.y + (dy * i) / steps, radius);
        last = { x: e.clientX, y: e.clientY };
        c.cursor(end, radius);
      });
      on("pointerup", (e) => {
        fingers.delete(e.pointerId);
        finish();
        if (!tap || Math.hypot(e.clientX - tap.x, e.clientY - tap.y) > 8) { tap = null; return; }
        tap = null;
        const h = c.hit(e.clientX, e.clientY);
        if (!h) return;
        const seen = c.colourOf(h.face);
        if (now.current.tool === "pipette") { setLabel(seen); setTool("brush"); return; }
        if (!c.painting.allows(now.current.label)) return;
        c.painting.begin(now.current.label);
        c.show(c.painting.add(c.surface.region(h.face, (f) => c.colourOf(f) === seen)));
        c.painting.end();
        changed();
      });
      on("pointercancel", (e) => { fingers.delete(e.pointerId); drop(); });
      on("pointerleave", () => { if (!last) c.cursor(null, 0); });
      setSize(Math.max(1, Math.round(c.span * 0.06)));
      setState("ready");
      c.redraw();
    }).catch((e) => { if (!dead) { console.warn(e); setState("error"); } });
    return () => { dead = true; stop.abort(); if (canvas.current) canvas.current.dispose(); else stage.dispose(); canvas.current = null; };
  }, [print.id, changed]); // `print` itself is a new object after every refetch

  useEffect(() => {
    const controls = c?.stage.controls;
    if (!controls) return;
    const none = null as unknown as THREE.MOUSE & THREE.TOUCH;
    controls.mouseButtons = turn ? { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN } : { LEFT: none, MIDDLE: THREE.MOUSE.PAN, RIGHT: THREE.MOUSE.ROTATE };
    controls.touches = { ONE: turn ? THREE.TOUCH.ROTATE : none, TWO: turn ? THREE.TOUCH.DOLLY_PAN : THREE.TOUCH.DOLLY_ROTATE };
  }, [c, turn, state]);

  useEffect(() => {
    unsaved.text = dirty ? t.paint.leave : null;
    const warn = (e: BeforeUnloadEvent) => { if (unsaved.text) e.preventDefault(); };
    addEventListener("beforeunload", warn);
    return () => { unsaved.text = null; removeEventListener("beforeunload", warn); };
  }, [dirty, t]);

  const step = useCallback((back: boolean) => {
    const c = canvas.current;
    if (!c || now.current.saving) return;
    c.show(back ? c.painting.undo() : c.painting.redo());
    changed();
  }, [changed]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
      const k = e.key.toLowerCase();
      if (k === "z" || k === "y") { e.preventDefault(); step(k === "z" && !e.shiftKey); }
    };
    addEventListener("keydown", key);
    return () => removeEventListener("keydown", key);
  }, [step]);

  useEffect(() => {
    if (job?.status !== "done") return;
    unsaved.text = null;
    void qc.invalidateQueries({ queryKey: ["project", p.id] }).then(() => { location.hash = `#/p/${p.id}`; });
  }, [job?.status, p.id, qc]);

  const save = () => c && order.mutate(encode(c.painting.labels, c.start, c.palette), { onSuccess: (j) => setSent(j.id) });
  const pick = (l: number) => { setLabel(l); if (tool === "eraser" || tool === "pipette") setTool("brush"); };
  const add = () => { if (c) { pick(c.add(own.toUpperCase())); changed(); } };
  const reason = saving ? null : active(p) ? t.paint.busy : dirty ? t.paint.ready : t.paint.nothing;
  const off = state !== "ready" || saving;
  return (
    <>
      <p className="text-sm text-slate-300">{t.paint.intro}</p>
      {!print.stats.colours && <Note>{t.paint.grey}</Note>}
      {print.params.base !== "none" && <p className="text-xs text-slate-400">{t.paint.plate}</p>}
      <div className="grid gap-6 lg:grid-cols-[1fr_18rem]">
        <div className="min-w-0 space-y-3">
          <div className="flex flex-wrap gap-2">
            <div role="group" aria-label={t.paint.mode} className="flex min-w-48 flex-1 gap-2">
              <Tick on={!turn} icon="brush" name={t.paint.paint} disabled={off} onClick={() => setTurn(false)} />
              <Tick on={turn} icon="refresh" name={t.paint.turn} disabled={off} onClick={() => setTurn(true)} />
            </div>
            <Button variant="ghost" disabled={off || !paint?.canUndo} title="Ctrl+Z" onClick={() => step(true)}><Icon name="undo" />{t.paint.undo}</Button>
            <Button variant="ghost" disabled={off || !paint?.canRedo} title="Ctrl+Y" onClick={() => step(false)}><Icon name="redo" />{t.paint.redo}</Button>
          </div>
          <div className="relative h-80 overflow-hidden rounded-lg border border-slate-800 bg-slate-950 sm:h-[32rem]" data-painter={state}>
            <div ref={box} className={`h-full ${turn ? "cursor-grab" : "cursor-crosshair"}`} role="img" aria-label={t.paint.title} />
            {state !== "ready" && <p className="absolute inset-0 grid place-items-center p-6 text-center text-sm text-slate-400">{state === "loading" ? t.loading3d : t.no3d}</p>}
          </div>
          <p className="text-xs text-slate-400">{turn ? t.paint.turnHint : t.paint.paintHint}</p>
        </div>
        <div className="min-w-0 space-y-5">
          <div role="group" aria-label={t.paint.tool} className="grid grid-cols-2 gap-2">
            {TOOLS.map((x) => <Tick key={x} on={tool === x} icon={x} name={t.paint[x]} hint={t.paint.hints[x]} disabled={off} onClick={() => { setTool(x); setTurn(false); }} />)}
          </div>
          <label className="block space-y-1"><span className="text-xs font-medium text-slate-400">{t.paint.size}: {size} mm</span>
            <input type="range" min={0.5} max={Math.max(10, Math.round((c?.span ?? 100) * 0.4))} step={0.5} value={size} disabled={off || tool === "fill" || tool === "pipette"} onChange={(e) => setSize(+e.target.value)} className="h-10 w-full accent-sky-500 disabled:opacity-50" /></label>
          <div className="space-y-2">
            <h3 className="text-xs font-medium text-slate-400">{t.paint.palette}</h3>
            <div role="group" aria-label={t.paint.palette} className="flex flex-wrap gap-2">
              {c?.palette.map((hex, i) => {
                const on = label === i && tool !== "eraser";
                return <button key={hex} type="button" aria-pressed={on} aria-label={`${t.colour} ${hex}`} title={hex} disabled={off || !paint!.allows(i)} onClick={() => pick(i)} style={{ backgroundColor: hex }} className={`size-11 rounded-md border-2 disabled:cursor-not-allowed disabled:opacity-30 ${on ? "border-white ring-2 ring-sky-500" : "border-slate-600 hover:border-slate-300"}`} />;
              })}
            </div>
            <div className="flex items-center gap-2">
              <input type="color" aria-label={t.paint.own} value={own} disabled={off} onChange={(e) => setOwn(e.target.value)} className="h-11 w-14 shrink-0 cursor-pointer rounded border border-slate-600 bg-slate-900" />
              <Button variant="ghost" disabled={off || !paint?.allows(NONE - 1)} onClick={add}>{t.paint.add}</Button>
            </div>
            {(!allowed || (paint && !paint.allows(NONE - 1))) && <p role="status" className="text-xs text-amber-300">{t.paint.full}</p>}
          </div>
          <div className="space-y-2">
            <Button className="w-full" disabled={off || busy || !dirty} onClick={save}><Icon name="check" />{t.paint.save}</Button>
            {reason && <p className="text-xs text-slate-400">{reason}</p>}
            {job && <JobLine job={job} t={t} />}<Failure error={order.error} t={t} />
          </div>
        </div>
      </div>
    </>
  );
}
