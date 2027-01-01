"""HTTP API and static web UI. No login by the owner's choice: LAN only, never expose it to the internet."""

import asyncio
import base64
import binascii
import ipaddress
import json
import logging
import re
import secrets
import unicodedata
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import numpy as np
from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag, create_model, field_validator, model_validator

from . import config, dog, gpu_card, images, pose
from .db import Db, new_id, now
from .errors import AppError
from .jobs import Jobs
from .keys import KeyStore
from .license import Reporter
from .mesh import painting
from .mesh.export import FORMATS, with_settings
from .prefetch import Prefetch
from .providers import cloudflare, hf_space, xai
from .providers.openrouter import OpenRouter
from .store import Store
from .styles import DOG_LOOKS, LOOKS, STYLES
from .update import Updates, version_of

SERVICES = ("openrouter", "xai", "cloudflare", "huggingface")
Service = Literal[SERVICES]  # type: ignore[valid-type]
MAX_PAINTED, KEEP, ERASE = 8, painting.NONE, 254
MAX_BODY = images.MAX_BYTES + 1024 * 1024
RequestId = Annotated[str, Field(pattern=r"^[A-Za-z0-9-]{8,64}$")]
CSP = (
    "default-src 'self'; img-src 'self' blob: data:; connect-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; "
    "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


class KeyIn(BaseModel):
    key: str = Field(pattern=r"^\s*[\x21-\x7e]{10,300}\s*$")


class ServiceKeyIn(KeyIn):
    account: str = Field("", max_length=64)  # Cloudflare only


class LanIn(BaseModel):
    localhost_only: bool


Share = Annotated[float, Field(ge=0, le=1)]


class Figure(BaseModel):
    kind: Literal["human"] = "human"
    joints: dict[Literal[pose.JOINTS], tuple[Share, Share]] = Field(min_length=len(pose.JOINTS))  # type: ignore[valid-type]
    stance: Literal[tuple(pose.STANCES)] = "standing"  # type: ignore[valid-type]
    clothes: Literal[tuple(pose.CLOTHES)] = "keep"  # type: ignore[valid-type]
    clothes_text: str = Field("", max_length=200)
    proportions: Literal[tuple(pose.PROPORTIONS)] = "natural"  # type: ignore[valid-type]


class DogFigure(BaseModel):
    kind: Literal["dog"]
    joints: dict[Literal[dog.JOINTS], tuple[Share, Share]] = Field(min_length=len(dog.JOINTS))  # type: ignore[valid-type]
    stance: Literal[tuple(dog.STANCES)] = "standing"  # type: ignore[valid-type]
    clothes: Literal[tuple(dog.CLOTHES)] = "keep"  # type: ignore[valid-type]
    clothes_text: str = Field("", max_length=200)
    proportions: Literal[tuple(dog.HEADS)] = "natural"  # type: ignore[valid-type]
    build: Literal[tuple(dog.BUILDS)] = "keep"  # type: ignore[valid-type]


def figure_kind(value: Any) -> str:
    """Old clients send no kind: a human."""
    return value.get("kind", "human") if isinstance(value, dict) else getattr(value, "kind", "human")


def looks_model(name: str, choices: dict) -> type[BaseModel]:
    fields = {k: (Literal[tuple(values)], "keep") for k, values in choices.items()}
    return create_model(name, __config__=ConfigDict(extra="forbid"), **fields)  # type: ignore[call-overload]


Looks, DogLooks = looks_model("Looks", LOOKS), looks_model("DogLooks", DOG_LOOKS)


class CartoonIn(BaseModel):
    request_id: RequestId
    image_id: str
    style: Literal[tuple(STYLES)]  # type: ignore[valid-type]
    extra: str = Field("", max_length=400)
    provider: Literal["openrouter", "xai", "cloudflare", "local", "gpu"] = "openrouter"
    model: str | None = None
    figure: (  # needs a model that reads two pictures
        Annotated[Annotated[Figure, Tag("human")] | Annotated[DogFigure, Tag("dog")], Discriminator(figure_kind)] | None
    ) = None
    describe: str | None = None  # a vision model that describes the picture first; cloud services only
    looks: dict | None = None  # the choices for a human, or for a dog when the figure is one

    @model_validator(mode="after")
    def check_looks(self):
        if self.looks is not None:
            dogs = isinstance(self.figure, DogFigure)
            self.looks = (DogLooks if dogs else Looks).model_validate(self.looks).model_dump(exclude_defaults=True)
        return self


class ModelIn(BaseModel):
    request_id: RequestId
    image_id: str
    engine: Literal["ai", "local", "hf", "relief"]
    depth: float = Field(0.08, ge=0.02, le=0.3)
    invert: bool = False
    colour: bool = True  # the rest is for the local engine only
    local_model: Literal["triposr", "triposg"] = "triposr"  # triposg: finer, needs a larger graphics card
    cloud_model: Literal[tuple(hf_space.SPACES)] = "trellis"  # type: ignore[valid-type]  # hf only
    back: bool = False
    quality: Literal["fast", "normal"] = "normal"
    seed: int = Field(1, ge=1, le=999_999)


Hex = Annotated[str, Field(pattern=r"^#[0-9A-Fa-f]{6}$")]


class PaintIn(BaseModel):
    request_id: RequestId
    colours: list[Hex] = Field(min_length=1, max_length=MAX_PAINTED)
    # base64, one byte per triangle: index into colours, KEEP = as in the version painted on, ERASE = back to automatic
    faces: str = Field(max_length=2_000_000)


class PrintIn(BaseModel):
    request_id: RequestId
    size_mm: float = Field(100, ge=10, le=1000)
    base: Literal["none", "round", "square"] = "none"
    base_mm: float = Field(3, ge=1, le=20)
    base_colour: bool = True  # the base is its own filament in colour prints; off = it shares the model's colours
    label: str = ""  # raised text on the base's front face (a trophy nameplate); "" = none. Cleaned/clipped to 40 below
    post: bool = False  # a pillar from the base plate up to the figure; ignored without a plate
    level: bool = True  # set a slightly leaning figure down on its feet
    max_faces: int = Field(200_000, ge=1_000, le=500_000)
    solid: Literal["auto", "always", "off"] = "auto"
    drop_loose: bool = False
    colours: Literal[0, 2, 3, 4, 5, 6, 7, 8] = 0
    smooth: Literal["low", "normal", "high"] = "normal"
    palette: Literal["clean", "exact"] = "exact"
    replace: list[Hex | None] = Field([], max_length=18)  # 8 + base + text + 8 painted (those are ignored)
    paint: str | None = None  # a painting of the same model, from a painted version's params

    @field_validator("label")
    @classmethod
    def _clean_label(cls, v: str) -> str:
        # Keep printable characters only; drop control and bidi/zero-width marks; collapse whitespace.
        text = "".join(" " if c in "\t\n\r\f\v" else c for c in v if unicodedata.category(c)[0] != "C")
        return " ".join(text.split())[:40]


def host_allowed(host: str, extra: tuple[str, ...]) -> bool:
    """Blocks DNS rebinding: accept IP addresses, names without a dot, .local/.lan and configured names."""
    name = (urlsplit(f"//{host}").hostname or "").lower()
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return bool(name) and ("." not in name or name.endswith((".local", ".lan")) or name in extra)


def clean_name(raw: str) -> str:
    text = "".join(c if unicodedata.category(c)[0] != "C" else " " for c in raw)
    return re.sub(r"\s+", " ", text).strip()[:80] or "Namnlös"


def create_app(cfg: config.Config | None = None) -> FastAPI:
    cfg = cfg or config.load()
    card = gpu_card.total_gb() if cfg.local_3d or cfg.local_cartoon else None
    if not gpu_card.fits(card, gpu_card.CARTOON_GB):
        cfg = replace(cfg, local_cartoon="")  # hides it, keeps its 32 GB from being downloaded
    triposg = gpu_card.fits(card, gpu_card.TRIPOSG_GB)
    cartoon_low = bool(cfg.local_cartoon) and not gpu_card.fits(card, gpu_card.CARTOON_FULL_GB)
    store = Store(cfg.data_dir)
    db = Db(cfg.data_dir / "app.db")
    keys = KeyStore(cfg.data_dir, cfg.openrouter_key)
    keyring = {
        "openrouter": keys,
        "xai": KeyStore(cfg.data_dir, cfg.xai_key, "xai"),
        "cloudflare": KeyStore(cfg.data_dir, cfg.cloudflare_token, "cloudflare"),
        "cloudflare_account": KeyStore(cfg.data_dir, cfg.cloudflare_account, "cloudflare_account"),
        "huggingface": KeyStore(cfg.data_dir, cfg.hf_token, "huggingface"),
    }
    router = OpenRouter(cfg, keys)
    spaces = hf_space.Status(cfg)

    def image_services() -> dict[str, dict[str, bool]]:
        """Cloud services that can draw now: service -> model -> whether it reads the stick figure as a second picture."""
        account = keyring["cloudflare_account"].value
        return {
            "openrouter": dict.fromkeys(cfg.image_models, True) if keys.value else {},
            "xai": {m: m != "grok-imagine-image" for m in cfg.xai_models} if keyring["xai"].value else {},
            "cloudflare": dict.fromkeys(cfg.cloudflare_models, True) if account and keyring["cloudflare"].value else {},
        }

    version = version_of(Path(__file__).resolve().parents[1] / "pyproject.toml")
    updates = (
        Updates(cfg, lambda: bool(db.one("SELECT 1 FROM jobs WHERE status IN ('queued','running')")))
        if cfg.update_dir
        else None
    )
    # Open, disclosed usage statistics; portable build only, off with TELEMETRY=0. Never sends images or prompts.
    reporter = Reporter(cfg, db) if (cfg.update_dir and cfg.telemetry) else None

    def local_busy() -> bool:
        """A local model/cartoon job is queued or running; it downloads the same files, so prefetch must wait."""
        return bool(
            db.one("SELECT 1 ok FROM jobs WHERE status IN ('queued','running') AND type IN ('model','cartoon')")
        )

    prefetch = Prefetch(cfg, local_busy, triposg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.jobs = Jobs(cfg, db, store, router, keyring)
        app.state.jobs.resume()
        if updates:
            updates.start()
        if reporter:
            reporter.start()
        yield
        if reporter:
            await reporter.stop()
        if updates:
            await updates.stop()
        await prefetch.stop()
        await app.state.jobs.stop()
        db.close()

    app = FastAPI(title="3D Generator", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.db, app.state.store = db, store

    @app.middleware("http")
    async def guard(request: Request, call_next):
        def refuse(code: str, status: int):
            return JSONResponse({"code": code}, status)

        host = request.headers.get("host", "")
        if not host_allowed(host, cfg.allowed_hosts):
            return refuse("bad_host", 421)
        if request.method not in ("GET", "HEAD"):
            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc != host:
                return refuse("cross_site", 403)
            if request.headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
                return refuse("cross_site", 403)
            size = request.headers.get("content-length")
            if request.method in ("POST", "PUT") and (size is None or not size.isdigit()):
                return refuse("length_required", 411)
            if size and int(size) > MAX_BODY:
                return refuse("file_too_large", 413)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path == "/":
            response.headers["Cache-Control"] = "no-cache"  # a new release shows at once
        return response

    @app.exception_handler(AppError)
    async def app_error(_: Request, e: AppError):
        return JSONResponse({"code": e.code, "detail": e.detail}, e.status)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, e: RequestValidationError):
        first = e.errors()[0]
        return JSONResponse({"code": "invalid", "detail": ".".join(map(str, first["loc"][1:]))}, 400)

    def project(pid: str) -> dict:
        row = db.one("SELECT * FROM projects WHERE id=?", pid)
        if not row:
            raise AppError("not_found", status=404)
        return row

    def check_space() -> None:
        if store.used_bytes() > cfg.max_storage_gb * 1024**3:
            raise AppError("storage_full", f"{cfg.max_storage_gb} GB", 507)

    def job_view(j: dict) -> dict:
        p = json.loads(j["params"])
        keep = ("id", "type", "status", "stage", "error_code", "error_detail", "result_id", "cost_usd", "created_at",
                "started_at", "finished_at")  # fmt: skip
        return {k: j[k] for k in keep} | {
            "engine": p.get("engine"),
            "style": p.get("style"),
            "model_id": p.get("model_id"),
            "image_id": p.get("image_id"),
        }

    def submit(request: Request, pid: str, type_: str, p: dict, request_id: str, paid: str | None, limit: int) -> dict:
        if updates and updates.stage:
            raise AppError("updating", status=409)
        job = db.add_job(pid, type_, p, request_id, paid, limit)
        if job["status"] == "queued":
            request.app.state.jobs.start(job["id"])
        return job_view(job)

    @app.get("/api/health")
    async def health():
        db.one("SELECT 1 ok")
        return {"ok": True}

    @app.get("/api/config")
    async def get_config():
        return {
            "openrouter": bool(keys.value),
            "key_source": keys.source,
            "key_hint": keys.hint,
            "local_image": cfg.local_image_model if cfg.has_local_image else None,
            "local_3d": bool(cfg.local_3d),
            "version": version,
            "updates": bool(updates),
            "telemetry": reporter.info() if reporter else None,
            "local_cartoon": bool(cfg.local_cartoon),
            "cartoon_low": cartoon_low,  # works, but slowly and smaller
            "triposg": triposg,
            "prefetch": prefetch.view(),
            "localhost_only": (cfg.data_dir / "localhost_only").is_file(),
            "image_models": cfg.image_models,
            "services": {n: {"source": k.source, "hint": k.hint} for n, k in keyring.items() if n in SERVICES},
            "image_services": {n: models for n, models in image_services().items() if models},
            "vision_models": cfg.vision_models if keys.value else [],
            "spaces": list(hf_space.SPACES),
            "model_3d": cfg.model_3d,
            "price_3d_usd": await router.price_3d(),
            "styles": list(STYLES),
            "models_today": db.paid_today("model"),
            "models_limit": cfg.max_models_per_day,
            "images_today": db.paid_today("image"),
            "images_limit": cfg.max_images_per_day,
        }

    def updater() -> Updates:
        if not updates:
            raise AppError("not_found", status=404)
        return updates

    @app.get("/api/update")
    async def get_update():
        return updater().view()

    @app.post("/api/update/check")
    async def check_update():
        await updater().check()
        return updater().view()

    @app.post("/api/update/install", status_code=202)
    async def install_update():
        updater().install()
        return updater().view()

    def no_ai_work(service: str = "openrouter") -> None:
        """An order can only be collected with the key that placed it."""
        engine = {"openrouter": "ai", "huggingface": "hf"}.get(service)
        for j in db.all("SELECT params FROM jobs WHERE status IN ('queued','running') AND type IN ('model','cartoon')"):
            p = json.loads(j["params"])
            if (engine and p.get("engine") == engine) or p.get("provider") == service:
                raise AppError("key_in_use", status=409)
            if service == "openrouter" and p.get("describe"):
                raise AppError("key_in_use", status=409)

    @app.put("/api/settings/openrouter-key")
    async def save_key(body: KeyIn):
        no_ai_work()
        key = body.key.strip()
        await router.check_key(key)
        no_ai_work()
        keys.save(key)
        router.key_changed()
        return {"ok": True}

    @app.delete("/api/settings/openrouter-key")
    async def remove_key():
        no_ai_work()
        keys.clear()
        router.key_changed()
        return {"ok": True}

    @app.put("/api/settings/keys/{service}")
    async def save_service_key(service: Service, body: ServiceKeyIn):
        key, account = body.key.strip(), body.account.strip().lower()
        if service == "openrouter":
            return await save_key(body)
        no_ai_work(service)
        if service == "xai":
            await xai.check_key(cfg, key)
        elif service == "cloudflare":
            await cloudflare.check_key(cfg, account, key)
        else:
            await hf_space.check_key(cfg, key)
        no_ai_work(service)
        if service == "cloudflare":
            keyring["cloudflare_account"].save(account)
        keyring[service].save(key)
        return {"ok": True}

    @app.delete("/api/settings/keys/{service}")
    async def remove_service_key(service: Service):
        if service == "openrouter":
            return await remove_key()
        no_ai_work(service)
        keyring[service].clear()
        if service == "cloudflare":
            keyring["cloudflare_account"].clear()
        return {"ok": True}

    @app.get("/api/spaces")
    async def get_spaces():
        """Which Hugging Face Spaces answer. Asks Hugging Face, so the page only calls it when the user looks."""
        return await spaces.get()

    @app.put("/api/settings/lan")
    async def set_lan(body: LanIn):
        """Reach the app from the local network, or restrict it back to this computer. Takes effect on the next start
        (portable/start.py reads the flag when it binds the server)."""
        flag = cfg.data_dir / "localhost_only"
        if body.localhost_only:
            flag.write_text("1", encoding="utf-8")
        else:
            flag.unlink(missing_ok=True)
        return {"ok": True, "localhost_only": body.localhost_only}

    @app.get("/api/prefetch")
    async def get_prefetch():
        return prefetch.view()

    @app.post("/api/prefetch", status_code=202)
    async def start_prefetch():
        if not prefetch.available:
            raise AppError("not_found", status=404)
        if local_busy():
            raise AppError("models_in_use", status=409)
        prefetch.start()
        return prefetch.view()

    @app.get("/api/projects")
    async def list_projects():
        return db.all(
            """SELECT p.*, (SELECT id FROM images i WHERE i.project_id=p.id ORDER BY created_at DESC, rowid DESC LIMIT 1) image_id,
               (SELECT count(*) FROM models m WHERE m.project_id=p.id) models,
               (SELECT count(*) FROM jobs j WHERE j.project_id=p.id AND j.status IN ('queued','running')) active
               FROM projects p ORDER BY created_at DESC, rowid DESC LIMIT 500"""
        )

    @app.post("/api/projects", status_code=201)
    async def create_project(request: Request, file: Annotated[UploadFile, File()], name: Annotated[str, Form()] = ""):
        await asyncio.to_thread(check_space)
        data = await file.read(images.MAX_BYTES + 1)
        pid = new_id()
        title = clean_name(name or re.sub(r"\.[^.]*$", "", file.filename or ""))
        db.insert("projects", dict(id=pid, name=title, created_at=now()))
        try:
            await asyncio.to_thread(request.app.state.jobs.save_image, pid, data, "original")
        except BaseException:
            db.run("DELETE FROM projects WHERE id=?", pid)
            store.remove(pid)
            raise
        return {"id": pid}

    @app.get("/api/projects/{pid}")
    async def get_project(pid: str):
        prints = db.all("SELECT * FROM prints WHERE project_id=? ORDER BY created_at DESC, rowid DESC", pid)
        return project(pid) | {
            "images": db.all("SELECT * FROM images WHERE project_id=? ORDER BY created_at, rowid", pid),
            "models": db.all("SELECT * FROM models WHERE project_id=? ORDER BY created_at DESC, rowid DESC", pid),
            "prints": [r | {"params": json.loads(r["params"]), "stats": json.loads(r["stats"])} for r in prints],
            "jobs": [
                job_view(j)
                for j in db.all(
                    "SELECT * FROM jobs WHERE project_id=? ORDER BY created_at DESC, rowid DESC LIMIT 50", pid
                )
            ],
        }

    @app.delete("/api/projects/{pid}")
    async def delete_project(pid: str):
        project(pid)
        gone = db.run(
            "DELETE FROM projects WHERE id=? AND NOT EXISTS "
            "(SELECT 1 FROM jobs WHERE project_id=? AND status IN ('queued','running'))",
            pid, pid,
        )  # fmt: skip
        if not gone:
            raise AppError("busy", status=409)
        await asyncio.to_thread(store.remove, pid)
        return {"ok": True}

    def need_image(pid: str, image_id: str) -> None:
        project(pid)
        if not db.one("SELECT 1 x FROM images WHERE id=? AND project_id=?", image_id, pid):
            raise AppError("not_found", status=404)

    @app.post("/api/projects/{pid}/cartoon", status_code=202)
    async def cartoon(pid: str, body: CartoonIn, request: Request):
        need_image(pid, body.image_id)
        extra = clean_name(body.extra) if body.extra.strip() else ""
        if body.style == "custom" and not extra:
            raise AppError("style_text_missing")
        model, cloud = body.model or cfg.image_models[0], body.provider in ("openrouter", "xai", "cloudflare")
        if cloud:
            models = image_services()[body.provider]
            if not models:
                raise AppError("no_key", status=409)
            model = body.model or next(iter(models))
            if model not in models:
                raise AppError("invalid", "model")
            if body.figure and not models[model]:
                raise AppError("invalid", "figure")
        elif body.provider == "gpu":
            if not cfg.local_cartoon:
                raise AppError("no_local_3d", status=409)
        elif not cfg.has_local_image:
            raise AppError("no_local_image", status=409)
        if body.figure and body.provider == "local":
            raise AppError("invalid", "figure")
        if body.describe:
            if not cloud or body.describe not in cfg.vision_models:
                raise AppError("invalid", "describe")
            if not keys.value:
                raise AppError("no_key", status=409)
        if body.figure and body.figure.clothes == "custom" and not body.figure.clothes_text.strip():
            raise AppError("style_text_missing")
        await asyncio.to_thread(check_space)
        p = dict(
            image_id=body.image_id, style=body.style, extra=body.extra.strip(), provider=body.provider, model=model
        )
        if body.looks:
            p["looks"] = body.looks
        if body.provider == "gpu":
            p["seed"] = secrets.randbelow(999_999) + 1  # every click gives a new variant
        if body.provider == "gpu" or body.figure:
            p["figure"] = body.figure and body.figure.model_dump()
        if body.describe:
            p["describe"] = body.describe
        paid = "image" if cloud else None
        return submit(request, pid, "cartoon", p, body.request_id, paid, cfg.max_images_per_day)

    @app.post("/api/projects/{pid}/model", status_code=202)
    async def model(pid: str, body: ModelIn, request: Request):
        need_image(pid, body.image_id)
        if body.engine == "ai" and not keys.value:
            raise AppError("no_key", status=409)
        if body.engine == "local" and not cfg.local_3d:
            raise AppError("no_local_3d", status=409)
        if body.engine == "local" and body.local_model == "triposg" and not triposg:
            raise AppError("gpu_memory", status=409)
        await asyncio.to_thread(check_space)
        p = body.model_dump(exclude={"request_id"})
        paid = "model" if body.engine == "ai" else None
        return submit(request, pid, "model", p, body.request_id, paid, cfg.max_models_per_day)

    @app.post("/api/models/{model_id}/print", status_code=202)
    async def make_print(model_id: str, body: PrintIn, request: Request):
        row = db.one("SELECT project_id FROM models WHERE id=?", model_id)
        if not row:
            raise AppError("not_found", status=404)
        if body.paint:
            path = store.path(row["project_id"], body.paint, ".paint")
            if not path.is_file():
                raise AppError("not_found", status=404)
            if await asyncio.to_thread(painting.model_of, path) != model_id:
                raise AppError("invalid", "paint")
        await asyncio.to_thread(check_space)
        p = body.model_dump(exclude={"request_id"}) | {"model_id": model_id}
        return submit(request, row["project_id"], "print", p, body.request_id, None, 0)

    def need_print(print_id: str) -> tuple[dict, Path]:
        row = db.one("SELECT * FROM prints WHERE id=?", print_id)
        if not row:
            raise AppError("not_found", status=404)
        return row, store.path(row["project_id"], print_id)

    def paint_faces(folder: Path) -> np.ndarray | None:
        """Painted and automatic colour number per triangle; None for versions made before painting existed."""
        path = folder / painting.FACES
        return np.load(path) if path.is_file() else None

    @app.get("/api/prints/{print_id}/paint")
    async def get_paint(print_id: str):
        _, folder = need_print(print_id)
        rows = await asyncio.to_thread(paint_faces, folder)
        painted, auto = (None, None) if rows is None else (base64.b64encode(r.tobytes()).decode() for r in rows)
        return {"painted": painted, "auto": auto}

    def save_painting(row: dict, folder: Path, body: PaintIn) -> str | None:
        """Writes the painting and returns its id, or None when everything has been erased."""
        stats = json.loads(row["stats"])
        try:
            new = np.frombuffer(base64.b64decode(body.faces, validate=True), np.uint8).astype(int)
        except binascii.Error as e:
            raise AppError("invalid", "faces") from e
        if len(new) != stats["faces"]:
            raise AppError("paint_mismatch")
        if ((new >= len(body.colours)) & (new < ERASE)).any():
            raise AppError("invalid", "faces")
        # Work in numbers of one table: this version's filaments first, then the new colours.
        table = [c["hex"] for c in stats["colours"] or []]
        size = len(table)
        table += [c.upper() for c in body.colours]
        rows = paint_faces(folder)
        old = np.full(len(new), painting.NONE, np.uint8) if rows is None else rows[0]
        labels = np.select([new == KEEP, new == ERASE], [old, painting.NONE], new + size)
        figure = np.ones(len(new), bool) if rows is None else rows[1] != painting.NONE
        labels[~figure] = painting.NONE
        if (labels == old).all():
            raise AppError("paint_empty")
        colours = list(dict.fromkeys(table[i] for i in np.unique(labels) if i != painting.NONE))
        if len(colours) > MAX_PAINTED:
            raise AppError("paint_colours", str(MAX_PAINTED))
        if not colours:
            return None
        number = np.full(256, painting.NONE, np.uint8)
        for i, c in enumerate(table):
            if c in colours:
                number[i] = colours.index(c)
        tri = painting.read_stl(folder / "model.stl")
        auto = {c["hex"]: c["auto"] for c in reversed(stats["colours"] or [])}
        paint_id = new_id()
        painting.save(
            store.path(row["project_id"], paint_id, ".paint"), row["model_id"], tri[figure], number[labels][figure],
            [(c, auto.get(c, c)) for c in colours], stats.get("frame"),
        )  # fmt: skip
        return paint_id

    @app.post("/api/prints/{print_id}/paint", status_code=202)
    async def paint(print_id: str, body: PaintIn, request: Request):
        row, folder = need_print(print_id)
        pid = row["project_id"]
        job = db.one("SELECT * FROM jobs WHERE request_id=?", body.request_id)
        if job:  # a retry: the painting is already saved
            return submit(request, pid, "print", {}, body.request_id, None, 0)
        await asyncio.to_thread(check_space)
        paint_id = await asyncio.to_thread(save_painting, row, folder, body)
        p = json.loads(row["params"]) | {"model_id": row["model_id"], "paint": paint_id}
        kept = False
        try:
            view = submit(request, pid, "print", p, body.request_id, None, 0)
            kept = (
                json.loads(db.one("SELECT params FROM jobs WHERE id=?", view["id"])["params"]).get("paint") == paint_id
            )
            return view
        finally:
            if paint_id and not kept:  # refused, or the same request was already being handled
                store.path(pid, paint_id, ".paint").unlink(missing_ok=True)

    @app.get("/api/images/{image_id}")
    async def image(image_id: str, thumb: bool = False):
        row = db.one("SELECT project_id, mime FROM images WHERE id=?", image_id)
        if not row:
            raise AppError("not_found", status=404)
        path = store.path(row["project_id"], image_id, ".thumb" if thumb else ".img")
        return FileResponse(
            path, media_type="image/jpeg" if thumb else row["mime"], headers={"Cache-Control": "private, max-age=86400"}
        )

    @app.get("/api/prints/{print_id}/{fmt}")
    async def download(
        print_id: str,
        fmt: str,
        walls: Annotated[int | None, Query(ge=1, le=10)] = None,
        infill: Annotated[int | None, Query(ge=0, le=100)] = None,
        layer: Annotated[float | None, Query(ge=0.08, le=0.28)] = None,
        supports: Literal["0", "1"] | None = None,
    ):
        row = db.one(
            "SELECT r.project_id, r.stats, p.name FROM prints r JOIN projects p ON p.id=r.project_id WHERE r.id=?",
            print_id,
        )
        if not row or fmt not in FORMATS:
            raise AppError("not_found", status=404)
        stats = json.loads(row["stats"])
        size = round(max(stats["size_mm"]))
        name = re.sub(r"[^\w-]+", "_", row["name"]).strip("_") or "modell"
        file = FileResponse(
            store.path(row["project_id"], print_id) / f"model.{fmt}",
            media_type=FORMATS[fmt],
            filename=f"{name}_{size}mm.{fmt}",
        )
        # print settings, keyed as the slicer names them; only 3MF can carry them, the other formats ignore them
        chosen = {
            "wall_loops": walls,
            "sparse_infill_density": None if infill is None else f"{infill}%",
            "layer_height": layer,
            "enable_support": supports,
        }
        settings = {k: str(v) for k, v in chosen.items() if v is not None}
        if fmt != "3mf" or not settings:
            return file
        colours = [c["hex"] for c in stats.get("colours") or []]
        data = await asyncio.to_thread(with_settings, file.path, settings, row["name"], colours)
        return Response(
            data, media_type=file.media_type, headers={"Content-Disposition": file.headers["content-disposition"]}
        )

    @app.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"], include_in_schema=False)
    async def unknown(rest: str):
        raise AppError("not_found", status=404)

    if cfg.web_dir and (cfg.web_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=cfg.web_dir, html=True))
    return app


logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # its INFO lines contain signed download addresses
