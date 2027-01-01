"""A stand-in for OpenRouter, xAI, Cloudflare, Hugging Face (keys and status) and an OpenAI-compatible LAN server, for
tests and local demos. Costs nothing.

Run alone:  uv run python -m tests.fake_openrouter 3390
Behaviour follows docs/guides/overview/multimodal/{image,3d}-generation of OpenRouter as read on 2026-12-29.
"""

import base64
import io
import sys

import numpy as np
import trimesh
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response
from PIL import Image, ImageDraw

KEY = "sk-or-test-SECRET"
XAI_KEY, CF_TOKEN, HF_TOKEN = "xai-test-SECRET", "cf-test-SECRET", "hf_test_SECRET"
CF_ACCOUNT = "0123456789abcdef0123456789abcdef"


def cartoon_png(colour=(240, 150, 40)) -> bytes:
    img = Image.new("RGB", (512, 640), "white")
    d = ImageDraw.Draw(img)
    d.ellipse((130, 60, 380, 310), fill=colour, outline="black", width=8)
    d.rounded_rectangle((150, 290, 360, 590), 70, fill=(60, 120, 220), outline="black", width=8)
    for x in (200, 290):
        d.ellipse((x, 150, x + 30, 190), fill="black")
    out = io.BytesIO()
    img.save(out, "PNG")
    return out.getvalue()


def figure_glb(leaky: bool = False) -> bytes:
    """A textured snowman-like figure, y up. `leaky` removes faces so that it needs rebuilding."""
    parts = []
    for y, r in ((0.5, 0.5), (1.25, 0.38), (1.8, 0.27)):
        ball = trimesh.creation.icosphere(subdivisions=4, radius=r)
        ball.apply_translation([0, y, 0])
        parts.append(ball)
    body = trimesh.boolean.union(parts, engine="manifold")
    if leaky:
        keep = np.ones(len(body.faces), bool)
        keep[::9] = False
        body.update_faces(keep)
    y = body.vertices[:, 1]
    uv = np.c_[np.full(len(y), 0.5), y / y.max()]
    tex = Image.new("RGB", (8, 64), (220, 30, 30))  # image row 0 is the top (v = 1)
    tex.paste((30, 60, 220), (0, 32, 8, 64))
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=tex)
    body.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    return trimesh.Scene(body).export(file_type="glb")


def create() -> FastAPI:
    app = FastAPI()
    s = app.state
    s.submits, s.images, s.polls, s.leaks = 0, 0, 0, []
    s.management = False
    s.image_status, s.submit_status, s.final = 200, 202, "completed"
    s.polls_needed, s.location, s.leaky, s.last_image, s.last_3d = 2, None, False, None, None

    s.describes, s.describe_status, s.last_describe = 0, 200, None
    s.description = "A brown dog with a **white** chest.\nFloppy ears."
    s.stages = {"trellis-community/TRELLIS": "RUNNING", "stabilityai/TripoSR": "RUNTIME_ERROR"}

    def denied(r: Request, key: str = KEY):
        if r.headers.get("authorization") != f"Bearer {key}":
            return JSONResponse({"error": {"code": 401, "message": "bad key"}}, 401)

    @app.get("/api/v1/key")
    async def key_info(r: Request):
        return denied(r) or {"data": {"label": "test", "limit_remaining": 5, "is_management_key": s.management}}

    @app.post("/api/v1/images")
    async def make_image(r: Request):
        if bad := denied(r):
            return bad
        s.images += 1
        s.last_image = await r.json()
        if s.image_status != 200:
            return JSONResponse({"error": {"message": f"nope {KEY}"}}, s.image_status)
        return {"data": [{"b64_json": base64.b64encode(cartoon_png()).decode()}], "usage": {"cost": 0.04}}

    @app.post("/api/v1/chat/completions")
    async def describe(r: Request):
        if bad := denied(r):
            return bad
        s.describes += 1
        s.last_describe = await r.json()
        if s.describe_status != 200:
            return JSONResponse({"error": {"message": "free limit reached"}}, s.describe_status)
        return {"choices": [{"message": {"content": s.description}}]}

    @app.get("/xai/api-key")
    async def xai_key(r: Request):
        return denied(r, XAI_KEY) or {"name": "test"}

    @app.post("/xai/images/edits")
    async def xai_edit(r: Request):
        if bad := denied(r, XAI_KEY):
            return bad
        s.images += 1
        s.last_image = await r.json()
        if s.image_status != 200:
            return JSONResponse({"code": "x", "error": f"nope {XAI_KEY}"}, s.image_status)
        image = base64.b64encode(cartoon_png((90, 90, 220))).decode()
        return {"data": [{"b64_json": image}], "usage": {"cost_in_usd_ticks": 200_000_000}}

    @app.get("/cf/accounts/{account}/ai/models/search")
    async def cf_models(account: str, r: Request):
        return denied(r, CF_TOKEN if account == CF_ACCOUNT else "no") or {"success": True, "result": []}

    @app.post("/cf/accounts/{account}/ai/run/{model:path}")
    async def cf_run(account: str, model: str, r: Request):
        if bad := denied(r, CF_TOKEN if account == CF_ACCOUNT else "no"):
            return bad
        s.images += 1
        form = await r.form()
        files = {k: await v.read() for k, v in form.items() if hasattr(v, "read")}
        s.last_image = {"model": model, "files": files} | {k: v for k, v in form.items() if k not in files}
        if s.image_status != 200:
            return JSONResponse(
                {"success": False, "errors": [{"code": 1, "message": "neurons used up"}]}, s.image_status
            )
        return {"success": True, "result": {"image": base64.b64encode(cartoon_png((90, 200, 200))).decode()}}

    @app.get("/hf/api/whoami-v2")
    async def whoami(r: Request):
        return denied(r, HF_TOKEN) or {"name": "test"}

    @app.get("/hf/api/spaces/{space:path}")
    async def space(space: str):
        stage = s.stages.get(space)
        return {"runtime": {"stage": stage}} if stage else JSONResponse({"error": "gone"}, 500)

    @app.post("/v1/images/edits")
    async def local_edit(r: Request):
        form = await r.form()
        s.last_image = {"model": form["model"], "prompt": form["prompt"], "bytes": len(await form["image"].read())}
        return {"data": [{"b64_json": base64.b64encode(cartoon_png((120, 200, 90))).decode()}]}

    @app.get("/api/alpha/3d/models")
    async def models():
        return {"data": [{"id": "tencent/hy-3d-3.6", "pricing": {"request": "1.4", "image_request": "1.3"}}]}

    @app.post("/api/alpha/3d")
    async def submit(r: Request):
        if bad := denied(r):
            return bad
        s.submits += 1
        s.last_3d = await r.json()
        if s.submit_status != 202:
            return JSONResponse({"error": {"message": "no credits"}}, s.submit_status)
        return JSONResponse({"id": "3d-test-0001", "polling_url": "http://evil.example/steal"}, 202)

    @app.get("/api/alpha/3d/{job}")
    async def poll(job: str):
        s.polls += 1
        if s.polls <= s.polls_needed:
            return {"status": "queued" if s.polls == 1 else "in_progress"}
        return {"status": s.final, "usage": {"cost": 1.3}, "error": "content refused" if s.final == "failed" else None}

    @app.get("/api/alpha/3d/{job}/content")
    async def content(job: str, r: Request):
        return RedirectResponse(s.location or f"{r.base_url}signed/model.glb", 302)

    @app.get("/signed/model.glb")
    async def signed(r: Request):
        if "authorization" in r.headers:
            s.leaks.append(r.headers["authorization"])
        return Response(figure_glb(s.leaky), media_type="model/gltf-binary")

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create(), host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
