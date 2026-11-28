"""Tableau de bord STATIQUE, genere a chaque passe.

Pas de serveur, pas de websocket : une page HTML autonome avec les donnees
incrustees dedans. Elle se publie sur GitHub Pages et s'ouvre depuis
n'importe quel navigateur, telephone compris.

Le gabarit est le MEME fichier que le tableau de bord temps reel
(`web/index.html`) : on remplace simplement la connexion websocket par les
donnees figees. Une seule source pour la mise en page, donc pas de risque de
voir les deux versions diverger.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

WEB_TEMPLATE = Path(__file__).resolve().parents[3] / "web" / "index.html"

LIVE_TAIL = '''function connect(){
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onmessage = e => { try{ render(JSON.parse(e.data)); }catch(err){ console.error(err); } };
  ws.onclose = () => { $("feeddot").className="dot"; setTimeout(connect,2000); };
}
fetch("/api/state").then(r=>r.json()).then(render).catch(()=>{});
connect();'''


def _clean(obj):
    """JSON strict : ni inf ni NaN."""
    if isinstance(obj, float):
        return None if (math.isinf(obj) or math.isnan(obj)) else obj
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def render_static(snapshot: dict, out_path: Path,
                  template: Path | None = None) -> Path:
    tpl = (template or WEB_TEMPLATE).read_text(encoding="utf-8")
    if LIVE_TAIL not in tpl:
        raise RuntimeError("gabarit inattendu : bloc websocket introuvable")

    data = json.dumps(_clean(snapshot), default=str)
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    static_tail = (
        "const SNAPSHOT = " + data + ";\n"
        "render(SNAPSHOT);\n"
        "document.getElementById('tick').textContent = "
        + json.dumps(generated) + ";\n"
        "// page statique : regeneree a chaque passe du robot, pas de flux ici\n"
    )
    html = tpl.replace(LIVE_TAIL, static_tail)

    # bandeau indiquant que la page est un instantane
    html = html.replace(
        '<span class="tag">maj <span class="num" id="tick">—</span></span>',
        '<span class="tag">instantané <span class="num" id="tick">—</span></span>')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def append_history(snapshot: dict, path: Path, keep: int = 20_000) -> None:
    """Journal CSV d'une ligne par passe : la trace brute du test papier.

    Separe de l'etat JSON a dessein : si l'etat est corrompu ou reinitialise,
    l'historique des mesures survit et reste auditable.
    """
    st = snapshot.get("stats", {})
    row = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "equity": round(st.get("equity", 0.0), 4),
        "funding_pnl": round(st.get("funding_pnl", 0.0), 4),
        "basis_pnl": round(st.get("basis_pnl", 0.0), 4),
        "fees_paid": round(st.get("fees_paid", 0.0), 4),
        "borrow_cost": round(st.get("borrow_cost", 0.0), 4),
        "open_positions": st.get("open_positions", 0),
        "gross_exposure": round(st.get("gross_exposure", 0.0), 2),
        "net_exposure": round(st.get("net_exposure", 0.0), 4),
        "drawdown": round(st.get("drawdown", 0.0), 6),
        "symbols": "|".join(p["symbol"] for p in snapshot.get("positions", [])),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    header = not path.exists()
    lines = []
    if header:
        lines.append(",".join(row))
    lines.append(",".join(str(v) for v in row.values()))
    with path.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    # garde-fou taille : on tronque en conservant l'en-tete
    txt = path.read_text(encoding="utf-8").splitlines()
    if len(txt) > keep + 1:
        path.write_text("\n".join([txt[0]] + txt[-keep:]) + "\n",
                        encoding="utf-8")
