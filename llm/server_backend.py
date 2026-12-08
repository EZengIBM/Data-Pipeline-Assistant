"""Run the GGUF model through llama.cpp's ``llama-server`` instead of the ``llama-cpp-python`` bindings.

``llama-cpp-python`` has no prebuilt wheels for recent Python versions and needs a C++ toolchain to build,
while llama.cpp ships ready-made Windows binaries that already support Gemma 4. This module starts that
binary once per process and exposes ``create_chat_completion`` with the same call shape ``LLMClient`` already
uses, so the rest of the app does not care which backend is active.
"""
from __future__ import annotations

import atexit
import glob
import json
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

SERVER_NAMES = ("llama-server.exe", "llama-server")
_shared: Dict[str, "LlamaServerModel"] = {}
_shared_lock = threading.Lock()


def find_server_binary(models_dir: str) -> Optional[str]:
    """Look for llama-server in $LLAMA_SERVER_BIN, models/llama-server/, then PATH."""
    env = os.environ.get("LLAMA_SERVER_BIN")
    if env and os.path.isfile(env):
        return env
    for name in SERVER_NAMES:
        for hit in glob.glob(os.path.join(models_dir, "llama-server", "**", name), recursive=True):
            return hit
    return next((p for p in (shutil.which(n) for n in SERVER_NAMES) if p), None)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class LlamaServerModel:
    """A running llama-server process plus a minimal OpenAI-style chat client."""

    def __init__(self, server_bin: str, model_path: str, lora_path: Optional[str] = None,
                 n_ctx: int = 2048, n_threads: int = 4, startup_timeout: float = 180.0, log_path: Optional[str] = None):
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        cmd = [server_bin, "-m", model_path, "-c", str(n_ctx), "-np", "1", "-t", str(n_threads),
               "--host", "127.0.0.1", "--port", str(self.port)]
        if lora_path:
            cmd += ["--lora", lora_path]
        self._log = open(log_path, "ab") if log_path else subprocess.DEVNULL
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.process = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT, creationflags=flags)
        atexit.register(self.close)
        self._wait_until_ready(startup_timeout)

    def _wait_until_ready(self, timeout: float) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.process.returncode}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2) as resp:
                    if resp.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass  # still loading (503) or not listening yet
            time.sleep(0.5)
        self.close()
        raise RuntimeError("llama-server did not become ready in time")

    def create_chat_completion(self, messages: List[Dict[str, str]], temperature: float = 0.2,
                               max_tokens: int = 512, response_format: Optional[Dict[str, Any]] = None,
                               **_ignored: Any) -> Dict[str, Any]:
        # Gemma 4 "thinks" before answering by default and can use the whole token budget doing so. Training
        # rendered every example with thinking off, so ask for the same here.
        body: Dict[str, Any] = {"messages": messages, "temperature": temperature, "max_tokens": max_tokens,
                                "chat_template_kwargs": {"enable_thinking": False}}
        if response_format:
            body["response_format"] = response_format
        request = urllib.request.Request(f"{self.base_url}/v1/chat/completions", method="POST",
                                         headers={"Content-Type": "application/json"},
                                         data=json.dumps(body).encode("utf-8"))
        with urllib.request.urlopen(request, timeout=300) as resp:
            return json.load(resp)

    def close(self) -> None:
        process = getattr(self, "process", None)
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        if self._log not in (None, subprocess.DEVNULL):
            try:
                self._log.close()
            except Exception:
                pass


def get_shared_model(server_bin: str, model_path: str, lora_path: Optional[str] = None, **kwargs: Any) -> LlamaServerModel:
    """One server per process: Streamlit builds an LLMClient per browser session, but they share this model."""
    key = f"{os.path.abspath(model_path)}|{os.path.abspath(lora_path) if lora_path else ''}"
    with _shared_lock:
        existing = _shared.get(key)
        if existing is not None and existing.process.poll() is None:
            return existing
        model = LlamaServerModel(server_bin, model_path, lora_path, **kwargs)
        _shared[key] = model
        return model
