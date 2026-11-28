"""Le robot tourne-t-il vraiment ? Verification depuis l'exterieur.

Interroge l'API publique GitHub pour repondre a la seule question qui compte :
le robot a-t-il execute une passe recemment, et a-t-elle reussi ?

Ne regarde PAS l'etat local : un fichier d'etat a jour sur ta machine ne prouve
rien sur ce qui se passe dans le cloud. On lit la source distante.

    python scripts/check_bot.py              # depot deduit du remote git
    python scripts/check_bot.py user/repo
"""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone

API = "https://api.github.com"


def get(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "quantlab-check"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.load(r)
    except Exception as exc:
        return {"_err": str(exc)}


def repo_from_git() -> str | None:
    try:
        url = subprocess.run(["git", "remote", "get-url", "origin"],
                             capture_output=True, text=True,
                             check=True).stdout.strip()
    except Exception:
        return None
    url = url.removesuffix(".git")
    if "github.com" not in url:
        return None
    return url.split("github.com")[-1].lstrip(":/")


def age(iso: str) -> str:
    t = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    m = (datetime.now(timezone.utc) - t).total_seconds() / 60
    if m < 90:
        return f"il y a {m:.0f} min"
    if m < 60 * 48:
        return f"il y a {m/60:.1f} h"
    return f"il y a {m/1440:.1f} j"


def main() -> int:
    slug = sys.argv[1] if len(sys.argv) > 1 else repo_from_git()
    if not slug:
        print("depot GitHub introuvable (remote origin absent)")
        return 1

    print(f"depot : {slug}\n")
    repo = get(f"{API}/repos/{slug}")
    if "_err" in repo:
        print(f"  depot illisible publiquement : {repo['_err']}")
        print("  (s'il est prive, la verification doit se faire sur github.com)")
        return 1

    print(f"  visibilite      : {'prive' if repo.get('private') else 'public'}")
    print(f"  branche         : {repo.get('default_branch')}")
    print(f"  dernier push    : {age(repo['pushed_at'])}")

    runs = get(f"{API}/repos/{slug}/actions/runs?per_page=10")
    total = runs.get("total_count", 0)
    print(f"\n  executions      : {total}")

    if not total:
        print("\n  => LE ROBOT NE TOURNE PAS ENCORE.")
        print("     Onglet Actions du depot -> autoriser les workflows,")
        print("     puis 'Run workflow' pour declencher la premiere passe.")
        return 2

    rows = runs.get("workflow_runs") or []
    for r in rows[:5]:
        mark = {"success": "OK ", "failure": "ECHEC", "cancelled": "ANNULE"}.get(
            r.get("conclusion") or "", r.get("status", "?"))
        print(f"    [{mark:<5}] {age(r['created_at']):<14} {r['name']}")

    last = rows[0]
    mins = (datetime.now(timezone.utc) - datetime.fromisoformat(
        last["created_at"].replace("Z", "+00:00"))).total_seconds() / 60

    print()
    if last.get("conclusion") == "failure":
        print("  => DERNIERE PASSE EN ECHEC. Ouvrir le detail dans l'onglet Actions.")
        return 3
    if mins > 150:
        print(f"  => PASSE MANQUANTE : rien depuis {mins/60:.1f} h alors que le")
        print("     rythme est horaire. Le cron GitHub peut prendre du retard,")
        print("     mais au-dela de 2-3 h c'est anormal.")
        return 4
    print(f"  => LE ROBOT TOURNE. Derniere passe {age(last['created_at'])}.")

    # succes consecutifs : un robot qui alterne OK / echec n'est pas fiable
    ok = sum(1 for r in rows if r.get("conclusion") == "success")
    print(f"     {ok}/{len(rows)} des dernieres passes ont reussi.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
