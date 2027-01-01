import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import type { T } from "./i18n.ts";
import { createStage, loadGlb, type Stage } from "./stage.ts";

/** Interactive preview of a print version. The GLB is in metres with y up; shown in millimetres on a 10 mm grid. */
export default function Viewer({ url, t }: { url: string; t: T }) {
  const box = useRef<HTMLDivElement>(null);
  const [state, setState] = useState<"loading" | "ready" | "error">("loading");

  useEffect(() => {
    let stage: Stage, dead = false;
    try { stage = createStage(box.current!); } catch { setState("error"); return; }
    setState("loading");
    loadGlb(url).then((model) => {
      if (dead) return;
      model.scale.setScalar(1000);
      model.traverse((o) => {
        if (o instanceof THREE.Mesh) {
          if (!o.geometry.getAttribute("normal")) o.geometry.computeVertexNormals();
          o.material = new THREE.MeshLambertMaterial({ vertexColors: !!o.geometry.getAttribute("color"), color: o.geometry.getAttribute("color") ? 0xffffff : 0xcbd5e1, side: THREE.DoubleSide });
        }
      });
      stage.show(model);
      setState("ready");
      stage.draw();
    }).catch(() => { if (!dead) setState("error"); });
    return () => { dead = true; stage.dispose(); };
  }, [url]);

  return (
    <div className="relative h-80 overflow-hidden rounded-lg border border-slate-800 bg-slate-950 sm:h-[28rem]" data-viewer={state}>
      <div ref={box} className="h-full" role="img" aria-label="3D" />
      {state !== "ready" && <p className="absolute inset-0 grid place-items-center p-6 text-center text-sm text-slate-400">{state === "loading" ? t.loading3d : t.no3d}</p>}
    </div>
  );
}
