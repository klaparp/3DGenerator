# 3D Generator

Turns a picture into a printable 3D model: photo → cartoon-style picture → 3D model → 3MF, STL, OBJ or GLB for Bambu Studio and
other slicers. Base plate, raised text, colours per filament and painting by hand are built in. The page is in Swedish and English.

*Gör en bild till en 3D-modell som går att skriva ut. Sidan finns på svenska och engelska.*

> **Use it on your own network only.** There is no login: everyone who can reach the page can see and delete all projects and start paid
> AI jobs up to the daily limit. Never open the port to the internet.

## Windows, ready to run
Needs Windows 10/11 and an Nvidia card, preferably with 4 GB graphics memory or more. Download the newest
`3d-generator-portable-<version>.zip`, unpack it to a short path such as `C:\3D` and start `Start.bat`. Newest version now:
[0.9.0](http://klaparpcam.klaparp.se:8084/apps/3d-generator/3d-generator-portable-0.9.0.zip). Instructions in Swedish: [LAS-MIG.txt](portable/LAS-MIG.txt).

This version sends usage statistics (counts, versions and graphics card, never pictures, prompts or keys). Turn it off with `TELEMETRY=0`.

## From source, Linux
Needs [Node 24+](https://nodejs.org), [pnpm](https://pnpm.io) and [uv](https://docs.astral.sh/uv/). No graphics card: the simple relief is made
locally, and AI models come from the cloud services you enter your own keys for under Settings.

```bash
pnpm install && pnpm build
```
```bash
cd server && uv sync --no-dev && DATA_DIR=$HOME/3d-generator-data WEB_DIR=../web/dist uv run --no-dev uvicorn --factory app.main:create_app --host 127.0.0.1 --port 3300
```

Open <http://127.0.0.1:3300>. Running it as a service, keys, costs and limits: [docs/install.md](docs/install.md).

## Licence
[PolyForm Strict 1.0.0](LICENSE.md): you may download and run it for noncommercial purposes, but not change or redistribute it.
Parts made by others keep their own licences: TripoSR and TripoSG code (MIT, see `server/app/local3d/`) and the DejaVu font.
AI models are downloaded separately under their own terms; the local cartoon model is for noncommercial use only. Full list:
[THIRD-PARTY.txt](portable/THIRD-PARTY.txt).

Contributions are not accepted.
