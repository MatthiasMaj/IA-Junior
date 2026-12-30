#!/usr/bin/env python3
"""Gestionnaire embarqué de `llama-server` (llama.cpp) pour IA Junior tout-en-un.

Permet de faire tourner `ia-junior-kidz-q4_k_m.gguf` SANS Ollama ni installation tierce :
- Trouve le binaire `llama-server` embarqué dans `llama_bin/` (PyInstaller ou source).
- Le lance sur un port local libre (`127.0.0.1`), attend `/health`.
- Expose `chat_stream()` compatible OpenAI `/v1/chat/completions` (streaming + tools).
- Ferme proprement le sous-processus à la sortie de l'application (`atexit` + `stop()`).
"""

import atexit
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator

import requests


def find_llama_server() -> Path | None:
    exe = "llama-server.exe" if sys.platform.startswith("win") else "llama-server"
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend([
            exe_dir / "llama_bin" / exe,
            exe_dir / exe,
            Path(getattr(sys, "_MEIPASS", exe_dir)) / "llama_bin" / exe,
        ])
    here = Path(__file__).resolve().parent
    candidates.extend([
        here / "llama_bin" / exe,
        here / exe,
    ])
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    found = shutil.which(exe)
    return Path(found) if found else None


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class EmbeddedLlamaServer:
    """Cycle de vie d'un serveur local `llama-server` lié à l'application."""

    def __init__(self, num_ctx: int = 4096) -> None:
        self.num_ctx = num_ctx
        self.proc: subprocess.Popen | None = None
        self.port: int | None = None
        self.model_path: Path | None = None
        atexit.register(self.stop)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}" if self.port else ""

    def is_healthy(self, timeout: float = 1.5) -> bool:
        if not self.port:
            return False
        try:
            r = requests.get(f"{self.base_url}/health", timeout=timeout)
            return r.status_code == 200
        except Exception:
            return False

    def start(self, model_path: Path, wait_timeout: float = 90.0) -> tuple[bool, str]:
        if self.proc and self.proc.poll() is None and self.is_healthy():
            return True, "Serveur déjà prêt."
        self.stop()

        if not model_path.exists():
            return False, f"Modèle introuvable : {model_path}"
        server_bin = find_llama_server()
        if not server_bin:
            return False, "Moteur interne llama-server introuvable dans le package."

        if not sys.platform.startswith("win"):
            try:
                mode = server_bin.stat().st_mode
                if not (mode & 0o111):
                    server_bin.chmod(mode | 0o755)
            except OSError:
                pass

        self.port = find_free_port()
        self.model_path = model_path
        threads = max(1, (os.cpu_count() or 4) - 1)
        cmd = [
            str(server_bin),
            "-m", str(model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(self.num_ctx),
            "-t", str(threads),
            "--jinja",
            "--no-webui",
        ]

        env = os.environ.copy()
        bin_dir = str(server_bin.parent)
        if sys.platform.startswith("linux"):
            env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
        elif sys.platform == "darwin":
            env["DYLD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('DYLD_LIBRARY_PATH', '')}".rstrip(":")

        kwargs: dict = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
            "cwd": bin_dir,
            "env": env,
        }
        if sys.platform.startswith("win"):
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]

        try:
            self.proc = subprocess.Popen(cmd, **kwargs)
        except Exception as exc:
            self.proc = None
            return False, f"Impossible de lancer le moteur local : {exc}"

        deadline = time.time() + wait_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                err_txt = ""
                if self.proc.stderr:
                    try:
                        err_txt = self.proc.stderr.read().decode("utf-8", errors="replace")[-350:]
                    except Exception:
                        pass
                self.proc = None
                return False, f"Le moteur local s’est arrêté : {err_txt.strip() or 'erreur inconnue'}"
            if self.is_healthy(timeout=1.0):
                return True, "Prêt !"
            time.sleep(0.4)

        self.stop()
        return False, "Le moteur local met trop de temps à démarrer."

    def stop(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def chat_stream(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 550,
        temperature: float = 0.4,
        tools: list[dict] | None = None,
        enable_thinking: bool = False,
        timeout: int = 240,
    ) -> Iterator[dict]:
        """Appelle `/v1/chat/completions` en streaming et produit des chunks normalisés."""
        if not self.base_url:
            raise RuntimeError("Le moteur IA local n’est pas démarré.")

        payload: dict = {
            "messages": messages,
            "stream": True,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        if tools:
            payload["tools"] = tools

        with requests.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload,
            stream=True,
            timeout=timeout,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                if not raw_line.startswith("data:"):
                    continue
                data_str = raw_line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    yield json.loads(data_str)
                except json.JSONDecodeError:
                    continue
