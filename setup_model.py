"""Package the local AI model files, or install them from a shared folder / URL.

    python setup_model.py package <folder>     # on the machine that has models/: build a shareable folder
    python setup_model.py install <folder|url> # on any machine: copy/download into models/ and verify
    python setup_model.py status               # show what models/ contains

The shared folder (a network drive, USB stick, cloud-synced folder, or any web directory) holds
``manifest.json`` plus the files it lists, each with a SHA-256 so corrupt copies are caught.
For ``install`` you can omit the source if the MODEL_SOURCE environment variable is set.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
BASE_GGUF = "gemma-4-E2B-it-Q4_K_M.gguf"
LORA_GGUF = "gemma4-e2b-etl-lora.gguf"
SERVER_DIR = "llama-server"
MANIFEST = "manifest.json"


def os_tag() -> str:
    return {"Windows": "windows", "Darwin": "macos"}.get(platform.system(), "linux") + "-" + (
        "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def progress(done: int, total: int, label: str) -> None:
    pct = f"{done * 100 // total}%" if total else f"{done >> 20} MB"
    print(f"\r  {label}: {pct}   ", end="", flush=True)


# ---------------------------------------------------------------- package
def package(dest: str) -> None:
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for name in (BASE_GGUF, LORA_GGUF):
        src = MODELS / name
        if not src.is_file():
            sys.exit(f"Missing {src}. Build or copy the model files into models/ first (see CLAUDE.md).")
        files.append(("model", name, src))
    server = MODELS / SERVER_DIR
    if server.is_dir():
        zip_name = f"llama-server-{os_tag()}.zip"
        zip_path = out / zip_name
        print(f"Zipping {server} -> {zip_name}")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(server.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(server).as_posix())
        files.append(("server", zip_name, zip_path))
    else:
        print(f"Note: {server} not found; the package will not include a llama.cpp runtime for this OS.")

    # Merge with an existing manifest so packages from Windows and macOS/Linux can share one folder
    manifest_path = out / MANIFEST
    entries = {e["name"]: e for e in json.loads(manifest_path.read_text())["files"]} if manifest_path.exists() else {}
    for kind, name, src in files:
        target = out / name
        if src.resolve() != target.resolve():
            print(f"Copying {name} ({src.stat().st_size >> 20} MB)")
            shutil.copy2(src, target)
        entries[name] = {"name": name, "kind": kind, "size": target.stat().st_size, "sha256": sha256(target),
                         **({"platform": os_tag()} if kind == "server" else {})}
    manifest_path.write_text(json.dumps({"files": list(entries.values())}, indent=2))
    print(f"\nDone. Share this folder: {out}\nOn another machine run: python setup_model.py install \"<that folder or URL>\"")


# ---------------------------------------------------------------- install
def fetch(source: str, name: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if source.startswith(("http://", "https://")):
        url = source.rstrip("/") + "/" + name
        with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as out:
            total, done = int(resp.headers.get("Content-Length") or 0), 0
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                progress(done, total, name)
        print()
    else:
        src = Path(source) / name
        total, done = src.stat().st_size, 0
        with src.open("rb") as handle, tmp.open("wb") as out:
            while chunk := handle.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                progress(done, total, name)
        print()
    tmp.replace(dest)


def install(source: str) -> None:
    MODELS.mkdir(exist_ok=True)
    with_manifest = MODELS / ("_" + MANIFEST)
    fetch(source, MANIFEST, with_manifest)
    manifest = json.loads(with_manifest.read_text())
    with_manifest.unlink()
    tag, wanted = os_tag(), []
    for entry in manifest["files"]:
        if entry["kind"] == "server" and entry.get("platform") != tag:
            continue
        wanted.append(entry)
    if not any(e["kind"] == "server" for e in wanted) and not (MODELS / SERVER_DIR).is_dir():
        print(f"Note: no llama.cpp runtime for {tag} in the package. Download llama-server from "
              f"https://github.com/ggml-org/llama.cpp/releases into models/{SERVER_DIR}/ (see README).")
    for entry in wanted:
        target = MODELS / entry["name"]
        if target.is_file() and target.stat().st_size == entry["size"] and sha256(target) == entry["sha256"]:
            print(f"  {entry['name']}: already installed")
        else:
            fetch(source, entry["name"], target)
            if sha256(target) != entry["sha256"]:
                target.unlink()
                sys.exit(f"{entry['name']} is corrupt (checksum mismatch). Copy it again.")
        if entry["kind"] == "server":
            with zipfile.ZipFile(target) as archive:
                archive.extractall(MODELS / SERVER_DIR)
            target.unlink()
            for binary in (MODELS / SERVER_DIR).rglob("llama-server*"):
                if binary.is_file() and not binary.suffix:
                    binary.chmod(binary.stat().st_mode | 0o111)
            print(f"  extracted llama.cpp runtime to models/{SERVER_DIR}/")
    print("\nDone. Start the app; the sidebar should show 'AI model on'.")


def status() -> None:
    for name in (BASE_GGUF, LORA_GGUF):
        path = MODELS / name
        print(f"{'OK     ' if path.is_file() else 'MISSING'} models/{name}")
    server = list((MODELS / SERVER_DIR).rglob("llama-server*")) if (MODELS / SERVER_DIR).is_dir() else []
    print(f"{'OK     ' if server else 'MISSING'} models/{SERVER_DIR}/ (llama.cpp runtime; or pip install llama-cpp-python)")


def main(argv: list) -> None:
    command = argv[1] if len(argv) > 1 else ""
    arg = argv[2] if len(argv) > 2 else os.environ.get("MODEL_SOURCE", "")
    if command == "package" and arg:
        package(arg)
    elif command == "install" and arg:
        install(arg)
    elif command == "status":
        status()
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv)
