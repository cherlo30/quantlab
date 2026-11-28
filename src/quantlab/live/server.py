"""Serveur local : API JSON + websocket de diffusion + tableau de bord.

Rien n'est expose a l'exterieur : l'ecoute se fait sur 127.0.0.1 et aucune
cle API n'est utilisee nulle part. Le broker est un broker papier.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import math

from .engine import LiveEngine

WEB_DIR = Path(__file__).resolve().parents[3] / "web"


def jsonable(obj):
    """Rend un snapshot serialisable en JSON strict.

    inf et NaN sont des valeurs legitimes cote Python (un ratio de marge sans
    position ouverte vaut +inf) mais JSON ne les accepte pas : sans ce
    nettoyage le serveur renvoie une 500 et l'interface reste vide.
    """
    if isinstance(obj, float):
        return None if (math.isinf(obj) or math.isnan(obj)) else obj
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    return obj


def create_app(engine) -> FastAPI:
    app = FastAPI(title="quantlab live", docs_url=None, redoc_url=None)

    @app.on_event("startup")
    async def _start():
        if engine.cfg.mode == "replay":
            asyncio.create_task(engine.run_replay())
        else:
            asyncio.create_task(engine.run_live())

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return (WEB_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/api/state")
    async def state():
        return JSONResponse(jsonable(engine.snapshot()))

    @app.post("/api/stop")
    async def stop():
        engine.running = False
        return {"running": False}

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        await socket.accept()
        try:
            while True:
                await socket.send_text(json.dumps(jsonable(engine.snapshot()),
                                                  default=str))
                await asyncio.sleep(1.0)
        except (WebSocketDisconnect, RuntimeError):
            return

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
    return app
