# Install and operate

**LAN only.** The app has no login: everyone who can reach the port can see and delete all projects and start paid
AI jobs up to the daily limit. Never forward the port from the internet.

## Requirements
Linux x86-64, 2 GB free RAM, 2 GB disk plus room for projects. No GPU. The deploy script installs `uv` and Python 3.13 for
the user; Node is needed only where the web UI is built.

## Install or update (myserver)
Run on the development host:
```bash
pnpm test
```
```bash
pnpm build && pnpm e2e
```
```bash
pnpm deploy:myserver && pnpm lan:check
```

## Turn on AI
1. Create a normal API key at openrouter.ai, preferably with its own credit limit.
2. Open the app, choose **Settings**, paste the key and press **Check and save**. No restart is needed.

The key is checked with a free request, stored in `~/3d-generator/data/openrouter.key` (mode 600) and never shown again. It cannot be
changed while an AI job is running. There is no login and the LAN uses plain HTTP, so anyone on the network can replace or remove the
key. Alternatively set `OPENROUTER_API_KEY` in `~/.config/3d-generator/3d-generator.env` and restart; a key saved in the app wins.

Limits and other settings are described in [3d-generator.env.example](3d-generator.env.example).

### More cloud services (optional)
Add the keys under **Settings -> More cloud services**, in the env file, or in a `.env` file in the project folder (real environment
variables win, a key saved in the app wins over both). In the portable version, use Settings: an update replaces the program folder.

| Service | Used for | Variables | Cost, checked 2026-12-31 |
|---|---|---|---|
| OpenRouter | pictures (Nano Banana, Muse Image 2), describing the picture, 3D | `OPENROUTER_API_KEY` | Muse 0.01 USD per picture; describing is free, 50 a day (1000 after buying credits for 10 USD) |
| Grok (xAI) | pictures | `XAI_API_KEY` | 0.02 USD; 2.0: 0.04 USD plus 0.01 per picture sent |
| Cloudflare Workers AI | pictures (FLUX.2) | `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | 10,000 neurons a day free: about 80 pictures with klein-4b or 2 with dev |
| Hugging Face Spaces | 3D | `HF_TOKEN` | free, but only minutes of graphics card a day; 2 without a token, 5 with a free account |

Hugging Face Spaces belong to others and can stop without notice. State on 2026-12-31: **TRELLIS** answers and needs a free account's
token; **TRELLIS.2** needs a PRO account; **TripoSG** says it runs but every calculation fails; **TripoSR** does not start.
GitHub Models is not offered: GitHub closed it on 2026-07-30.

## Costs and privacy
- One AI model costs about 1.30 USD (the UI shows OpenRouter's current list price), a cartoon picture a few cents to about 0.15 USD.
- Limits per day: 10 models, 50 pictures. A refused order gives its slot back; a failed one does not.
- Pictures used in the AI steps leave the LAN: they go to the service chosen in that step (OpenRouter and its provider, 3D: Tencent Cloud; xAI;
  Cloudflare; Hugging Face). Free models and public Spaces may handle pictures under other terms. Relief is fully local.
- Location and camera data are removed from pictures at upload.
- **Usage statistics (portable Windows build only):** it registers with Klåparp's license server and sends counts, versions and graphics card, never pictures, prompts, keys or file contents. Shown in Settings; turn off with `TELEMETRY=0`. The myserver deployment sends nothing (no update directory, so the reporter never starts).

## Printing
- **3MF**: millimetres, z up, standing on the plate. Carries the chosen 2-8 colours; Bambu Studio asks which filament each one is.
- **STL**: the same shape without colour.
- **OBJ**: colour per vertex. Bambu Studio is expected to offer colour mapping on import; not verified by us yet.
- "Rebuilt" means that the AI mesh had holes and was rebuilt from voxels (about 1/220 of the size is the finest detail).
- In a colour print the base/plate gets its own filament (an extra colour you can replace); in a single-colour print it shares the model's colour.
- "Text on the base" adds a raised sign on the front of the base, like a trophy nameplate. It needs a base plate, and gets its own contrasting filament in colour prints. A round base writes on a flat tangent plane, so a square base gives the cleanest result.

## Operate
Logs: `journalctl --user -u 3d-generator` · Data: `~/3d-generator/data` (`app.db` + `files/`), **not backed up**.

## Uninstall
```bash
systemctl --user disable --now 3d-generator
```
Then remove `~/.config/systemd/user/3d-generator.service`, `~/3d-generator` (all projects!) and `~/.config/3d-generator` (the key).

## Portable Windows version (own graphics card)
Build: `pnpm package:windows` gives `portable/build/3d-generator-portable-<version>.zip`. Needs Windows 10/11, an Nvidia card with about
Local 3D uses TripoSR by default (meant for 4 GB cards); TripoSG is selectable and needs a 6 GB card or larger. The local cartoon needs 5 GB free graphics memory; with 2.5-5 GB free it runs in a slower low-memory mode at 768 px (confirmed on an RTX 3050 4 GB laptop). 16 GB RAM (32 is better) and 21 GB disk, plus 35 GB SSD for cartoon pictures on the own card. Unpack, run `Start.bat`. Everything stays in the folder; delete it to uninstall.
Upgrade: the Update button (from 0.7.0), or close the program and unpack the new zip over the old folder; `data`, `models` and `runtime` are kept.
Shared card: `set LOCAL_3D_MAX_GB=8` in the command window before `Start.bat` limits how much memory it may use.
Problems: `logs/app.log` has the card, free memory, time and peak memory per step, and errors. No pictures or keys.
