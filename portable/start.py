"""Starts the portable version. Standard library only: it runs before the packages are installed.

Everything it writes is inside the unpacked folder, so deleting the folder removes the program completely.
"""

import contextlib
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

GB = 10**9
PACKAGES_GB, MODELS_GB = 12, 4
RESTART = 75  # exit code that makes Start.bat start again


def environment(root: Path, base: dict[str, str]) -> dict[str, str]:
    """Settings of other programs (keys, Python, model caches) are not used and not changed."""
    drop = (
        "UV_",
        "PYTHON",
        "HF_",
        "HUGGING",
        "TORCH",
        "OPENROUTER",
        "XAI_",
        "CLOUDFLARE_",
        "LOCAL_",
        "UPDATE_",
        "VIRTUAL_ENV",
        "CONDA",
    )
    env = {k: v for k, v in base.items() if not k.upper().startswith(drop)}
    runtime = root / "runtime"
    env |= {
        k: v
        for k, v in base.items()
        if k.upper()
        in ("UV_LINK_MODE", "LOCAL_3D_MAX_GB", "LOCAL_3D_DEVICE", "UPDATE_URL")
    }
    folders = {
        "UV_CACHE_DIR": runtime / "cache",
        "UV_PYTHON_INSTALL_DIR": runtime / "python",
        "UV_PROJECT_ENVIRONMENT": runtime / "env",
        "TEMP": runtime / "temp",
        "TMP": runtime / "temp",
        "HF_HOME": runtime / "hf",
        "TORCH_HOME": runtime / "torch",
        "MODELS_DIR": root / "models",
        "DATA_DIR": root / "data",
        "UPDATE_DIR": runtime / "update",
        "WEB_DIR": root / "app" / "web" / "dist",
    }
    return (
        env
        | {k: str(v) for k, v in folders.items()}
        | {
            "UV_PYTHON": "3.13",
            "UV_PYTHON_PREFERENCE": "only-managed",
            "UV_PYTHON_INSTALL_REGISTRY": "0",
            "UV_PYTHON_INSTALL_BIN": "0",
            "UV_NO_CONFIG": "1",
            "PYTHONUTF8": "1",
            "PYTHONNOUSERSITE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "LOCAL_3D": "1",
        }
    )


def needed_gb(root: Path) -> int:
    packages = 0 if (root / "runtime" / "installed").is_file() else PACKAGES_GB
    models = 0 if any((root / "models").glob("TripoS[RG]-*.complete")) else MODELS_GB
    return packages + models


def graphics_card() -> str | None:
    query = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,driver_version",
        "--format=csv,noheader",
    ]
    try:
        out = subprocess.run(query, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None


def torch_extra() -> str:
    """RTX 50 cards (compute capability 10 and up) need a newer CUDA build; older cards need the older one."""
    query = ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]
    try:
        out = subprocess.run(
            query, capture_output=True, text=True, timeout=20, check=True
        ).stdout
        return "gpu-cu130" if float(out.splitlines()[0]) >= 10 else "gpu"
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        card = graphics_card() or ""  # an old nvidia-smi without compute_cap
        return "gpu-cu130" if "RTX 50" in card else "gpu"


def free_port(first: int = 3300, wanted: int | None = None) -> int:
    for port in [wanted] * (wanted is not None) + list(range(first, first + 50)):
        with socket.socket() as s:
            if (
                os.name != "nt"
            ):  # on Windows this option would share a port that is in use
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise SystemExit("Ingen ledig port / no free port 3300-3349")


def lan_ip() -> str | None:
    """This computer's address on the local network, for the 'open it on your phone' line. Sends no packet."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(
                ("192.0.2.1", 9)
            )  # TEST-NET-1, never routed: a UDP connect only picks the outgoing interface
            ip = s.getsockname()[0]
        return ip if ip and not ip.startswith("127.") else None
    except OSError:
        return None


def answers(url: str) -> bool:
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            f"{url}/api/health", timeout=2
        ) as r:
            return r.status == 200
    except OSError:
        return False


class Log:
    """Screen and logs/app.log. The previous log is kept as app.old.log."""

    def __init__(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / "app.log"
        if self.path.exists():
            self.path.replace(folder / "app.old.log")
        self.file = self.path.open("w", encoding="utf-8", buffering=1)

    def __call__(self, text: str, screen: bool = True) -> None:
        self.file.write(f"{time.strftime('%H:%M:%S')} {text}\n")
        if screen:
            print(text, flush=True)


def follow(
    command: list[str], env: dict[str, str], cwd: Path, log: Log
) -> subprocess.Popen:
    p = subprocess.Popen(
        command,
        env=env,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )

    def copy() -> None:
        for line in p.stdout:
            log(line.rstrip())

    thread = threading.Thread(target=copy, daemon=True)
    thread.start()
    p.copier = thread
    return p


def finish(p: subprocess.Popen) -> int:
    code = p.wait()
    p.copier.join(5)
    return code


# --- updates: app/update.py unpacks and checks the new release, the files are replaced here while the program is stopped ---


def patiently(action, tries: int = 40):
    """Virus scanners and the search index hold new files for a moment."""
    for left in reversed(range(tries)):
        try:
            return action()
        except OSError:
            if not left:
                raise
            time.sleep(0.25)


def put(src: Path, dst: Path) -> None:
    if dst.is_file() and dst.read_bytes() == src.read_bytes():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    fresh = dst.with_name(dst.name + ".new")
    patiently(lambda: shutil.copyfile(src, fresh))
    if os.name != "nt":
        shutil.copymode(src, fresh)
    if dst.name == "uv.exe" and dst.exists():
        # It is running (it started this script): a running program can be renamed but not replaced.
        used = dst.with_name(f"uv.{time.time_ns()}.old")
        patiently(lambda: dst.replace(used))
        try:
            patiently(lambda: fresh.replace(dst))
        except OSError:
            used.replace(dst)
            raise
    else:
        patiently(lambda: fresh.replace(dst))


def files_in(folder: Path) -> set[Path]:
    return {
        p.relative_to(folder)
        for p in folder.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }


def copy_release(src: Path, root: Path) -> None:
    """Makes app/ equal to the one in src and replaces the files beside it. Everything else in root is left alone."""
    wanted = files_in(src)
    for name in sorted(wanted):
        put(src / name, root / name)
    for name in files_in(root / "app"):
        if Path("app") / name not in wanted:
            patiently((root / "app" / name).unlink)


def apply_update(root: Path, log) -> bool:
    """True when the files were replaced and the program must start again. Can be interrupted at any point and continued."""
    update = root / "runtime" / "update"
    ready, new, old, saved = (
        update / "ready",
        update / "new",
        update / "old",
        update / "saved",
    )
    if not ready.is_file():
        return False
    version = ready.read_text().strip()
    log(f"Installerar version {version}... / Installing version {version}...")
    try:
        if not saved.is_file():
            shutil.rmtree(old, ignore_errors=True)
            beside = [n for n in files_in(new) if n.parts[0] != "app"]
            for name in [n for n in beside if (root / n).is_file()] + [
                Path("app") / n for n in files_in(root / "app")
            ]:
                (old / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / name, old / name)
            saved.touch()
        copy_release(new, root)
    except OSError as e:
        log(
            f"Uppdateringen misslyckades, den gamla versionen används. / The update failed, keeping the old version. {e}"
        )
        if saved.is_file():
            copy_release(old, root)
        (update / "failed").write_text(version)
        patiently(ready.unlink)
        return False
    patiently(ready.unlink)
    saved.unlink(missing_ok=True)
    for folder in (new, old):
        shutil.rmtree(folder, ignore_errors=True)
    log("Klart, startar om. / Done, starting again.")
    return True


def main(root: Path, uv: str, open_browser=webbrowser.open) -> int:
    log = Log(root / "logs")
    for name in ("runtime/temp", "data", "models"):
        (root / name).mkdir(parents=True, exist_ok=True)
    env = environment(root, dict(os.environ))
    server = root / "app" / "server"
    update = root / "runtime" / "update"
    for used in root.glob("uv.*.old"):
        with contextlib.suppress(OSError):
            used.unlink()
    if apply_update(root, log):  # interrupted last time
        return RESTART
    restarted = (
        update / "port"
    )  # after an update the open page waits at the same address
    wanted = int(restarted.read_text()) if restarted.is_file() else None
    restarted.unlink(missing_ok=True)

    log(f"3D Generator, {sys.platform}, Python {sys.version.split()[0]}")
    card = graphics_card()
    log(
        f"Grafikkort / graphics card: {card or 'inget Nvidia-kort hittat / no Nvidia card found'}"
    )
    if not card:
        log(
            "Bara relief fungerar utan Nvidia-kort. / Only relief works without an Nvidia card."
        )
    free, need = shutil.disk_usage(root).free / GB, needed_gb(root)
    log(
        f"Ledigt på disken / free disk space: {free:.0f} GB, behövs / needed: {need} GB"
    )
    if free < need:
        log(
            "För lite ledigt diskutrymme. Flytta mappen till en större disk. / Not enough disk space."
        )
        return 1

    marker = root / "runtime" / "installed"
    if not marker.is_file():
        log(
            "Första starten: laddar ner cirka 4 GB program till mappen. / First start: downloading about 4 GB."
        )
    extra = torch_extra()
    log(f"PyTorch: {extra}", screen=False)
    sync = [uv, "sync", "--frozen", "--no-dev", "--extra", extra, "--no-progress"]
    if finish(follow(sync, env, server, log)):
        log(
            "Installationen misslyckades. Kontrollera internet och starta igen, den fortsätter där den slutade."
        )
        log(
            f"Installation failed. Check the internet connection and start again. Log: {log.path}"
        )
        return 1
    marker.touch()

    python = Path(env["UV_PROJECT_ENVIRONMENT"]) / (
        "Scripts/python.exe" if os.name == "nt" else "bin/python"
    )
    port = free_port(wanted=wanted)
    url = f"http://127.0.0.1:{port}"
    # Reachable from the local network (phone, other computers) unless data/localhost_only exists (set in Settings).
    # The host guard in app/main.py still only answers for IP addresses and configured names, so this is LAN, not the
    # internet. Windows asks once to allow it through the firewall; answer yes for private networks.
    host = "127.0.0.1" if (root / "data" / "localhost_only").is_file() else "0.0.0.0"
    web = [
        str(python),
        "-m",
        "uvicorn",
        "--factory",
        "app.main:create_app",
        "--host",
        host,
    ]
    app = follow([*web, "--port", str(port), "--no-access-log"], env, server, log)
    try:
        end = time.monotonic() + 120
        while not answers(url):
            if app.poll() is not None or time.monotonic() > end:
                log(
                    f"Programmet startade inte. Skicka filen / The app did not start. Send the file {log.path}"
                )
                return 1
            time.sleep(0.5)
        log(
            f"\n  Klart! / Ready!  {url}\n  Stäng det här fönstret för att avsluta. / Close this window to quit.\n"
        )
        if host == "0.0.0.0" and (ip := lan_ip()):
            log(
                f"  På nätverket (annan dator, mobil) / on the network:  http://{ip}:{port}\n"
            )
        if port != wanted:
            open_browser(url)
        while app.poll() is None and not (update / "ready").is_file():
            time.sleep(0.5)
        if not (update / "ready").is_file():
            return finish(app)
        time.sleep(1)  # the page gets to see that the installation has started
        app.terminate()
        finish(app)
        apply_update(root, log)
        restarted.write_text(str(port))
        return RESTART
    except KeyboardInterrupt:
        return 0
    finally:
        if app.poll() is None:
            app.terminate()
            finish(app)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[2]
    raise SystemExit(main(folder, str(folder / "uv.exe")))
