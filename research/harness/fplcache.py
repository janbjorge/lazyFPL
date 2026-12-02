"""Fetch and check fplcache snapshots (PROTOCOL A8, DATA.md section 6).

For every gameweek deadline from 2021-22 on, take the last fplcache bootstrap-static snapshot before it.
Usage, from the repo root: uv run --no-project --with numpy python -I research/harness/fplcache.py
- Lists files from a shallow, blob-less clone in .cache/model_eval/fplcache-git (trees only).
- Downloads each chosen file from raw.githubusercontent.com at the pinned commit into
  .cache/model_eval/fplcache/<season>/gwNN.json.xz (git-ignored).
- Writes research/harness/fplcache_manifest.json (the exact files: A8.5) and research/results/fplcache_check.json
  (join, agreement and timing against vaastav: A8.2-A8.4).
Snapshot times come from the file path (cache/{year}/{month}/{day}/{HHMM}.json.xz), read as UTC; the check
tests that reading (news_added never later than the path time).
"""

from __future__ import annotations

import bisect
import collections
import datetime as dt
import json
import lzma
import pathlib
import re
import statistics as st
import subprocess
import sys
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from data import SEASONS, VAASTAV, _read  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
GIT = ROOT / ".cache/model_eval/fplcache-git"
DEST = ROOT / ".cache/model_eval/fplcache"
REPO = "https://github.com/Randdalf/fplcache"
PATH_RE = re.compile(r"cache/(\d{4})/(\d{1,2})/(\d{1,2})/(\d{2})(\d{2})\.json\.xz$")
UTC = dt.UTC


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(GIT), *args], check=True, capture_output=True, text=True).stdout


ts = dt.datetime.fromisoformat  # parses the trailing Z since Python 3.11


def fetch(sha: str, path: str, out: pathlib.Path) -> dict:
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"https://raw.githubusercontent.com/Randdalf/fplcache/{sha}/{path}", timeout=60) as r:
            out.write_bytes(r.read())
    return json.loads(lzma.open(out).read())


def main() -> None:
    if not GIT.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", REPO + ".git", str(GIT)],
                       check=True, capture_output=True)
    sha = git("rev-parse", "HEAD").strip()
    files = []
    for p in git("ls-tree", "-r", "--name-only", "HEAD", "cache/").split():
        m = PATH_RE.match(p)
        if m:
            y, mo, d, hh, mm = map(int, m.groups())
            files.append((dt.datetime(y, mo, d, hh, mm, tzinfo=UTC), p))
    files.sort()
    times = [t for t, _ in files]
    now = dt.datetime.now(UTC)
    manifest = {"repo": REPO, "commit": sha, "files_listed": len(files), "first": str(times[0]), "last": str(times[-1]),
                "seasons": {}}
    check = {"commit": sha, "seasons": {}}
    for season in SEASONS[1:]:  # the archive starts 2021-04-18
        end_year = int(season[:4]) + 1
        cut = min(dt.datetime(end_year, 7, 1, tzinfo=UTC), now)
        _, p_end = files[bisect.bisect_left(times, cut) - 1]
        boot = fetch(sha, p_end, DEST / season / "season_end.json.xz")
        first = ts(boot["events"][0]["deadline_time"])
        assert first.year == end_year - 1, (season, p_end, first)
        deadlines = {e["id"]: ts(e["deadline_time"]) for e in boot["events"] if ts(e["deadline_time"]) < now}
        raw = {int(r["id"]): r for r in _read(VAASTAV / season / "players_raw.csv")}
        value: dict[tuple[int, int], int] = {}
        pts: dict[int, collections.Counter[int]] = collections.defaultdict(collections.Counter)
        for r in _read(VAASTAV / season / "merged_gw.csv"):
            g, e = int(r["GW"]), int(r["element"])
            value.setdefault((g, e), int(r["value"]))
            pts[g][e] += int(r["total_points"])
        rows, picks = [], {}
        prior: collections.Counter[int] = collections.Counter()  # points per element over GWs before gw
        done = 1
        for gw, deadline in sorted(deadlines.items()):
            for g in range(done, gw):
                prior.update(pts[g])
            done = gw
            i = bisect.bisect_left(times, deadline) - 1
            if i < 0:
                rows.append({"gw": gw, "missing": True})
                continue
            t, p = files[i]
            nxt = times[i + 1] if i + 1 < len(times) else None
            b = fetch(sha, p, DEST / season / f"gw{gw:02d}.json.xz")
            ev = {e["id"]: e for e in b["events"]}
            els = b["elements"]
            news = [ts(e["news_added"]) for e in els if e.get("news_added")]
            joined = [e for e in els if e["id"] in raw]
            priced = [e for e in els if (gw, e["id"]) in value]
            rows.append({
                "gw": gw, "deadline": str(deadline), "snapshot": str(t), "path": p,
                "age_h": (deadline - t).total_seconds() / 3600,
                "next_after_deadline_h": None if nxt is None else (nxt - deadline).total_seconds() / 3600,
                "is_next": bool(ev.get(gw, {}).get("is_next")),
                "prev_finished": True if gw == 1 else bool(ev.get(gw - 1, {}).get("finished")),
                "news_after_path_min": None if not news else (max(news) - t).total_seconds() / 60,
                "elements": len(els), "joined": len(joined),
                "code_eq": sum(e["code"] == int(raw[e["id"]]["code"]) for e in joined),
                "type_eq": sum(e["element_type"] == int(raw[e["id"]]["element_type"]) for e in joined),
                "priced": len(priced), "price_eq": sum(e["now_cost"] == value[(gw, e["id"])] for e in priced),
                "cum_eq": sum(e["total_points"] == prior[e["id"]] for e in els),
                "cop_set": sum(e.get("chance_of_playing_next_round") is not None for e in els),
                "ep_next_set": sum(e.get("ep_next") is not None for e in els),
            })
            picks[gw] = {"path": p, "snapshot": str(t), "deadline": str(deadline)}
        manifest["seasons"][season] = {"season_end_file": p_end, "gameweeks": picks}
        ok = [r for r in rows if not r.get("missing")]
        ages = [r["age_h"] for r in ok]
        def share(a: str, b: str) -> float:
            return sum(r[a] for r in ok) / max(sum(r[b] for r in ok), 1)
        check["seasons"][season] = {
            "deadlines": len(rows), "missing": sum(1 for r in rows if r.get("missing")),
            "age_h_median": st.median(ages), "age_h_p90": sorted(ages)[int(0.9 * (len(ages) - 1))], "age_h_max": max(ages),
            "age_gt_12h": sum(a > 12 for a in ages), "age_gt_24h": sum(a > 24 for a in ages),
            "not_is_next": [r["gw"] for r in ok if not r["is_next"]],
            "prev_not_finished": [r["gw"] for r in ok if not r["prev_finished"]],
            "news_after_path": [r["gw"] for r in ok if r["news_after_path_min"] is not None and r["news_after_path_min"] > 0],
            "join": share("joined", "elements"), "code_eq": share("code_eq", "joined"), "type_eq": share("type_eq", "joined"),
            "price_eq": share("price_eq", "priced"), "cum_points_eq": share("cum_eq", "elements"),
            "cop_set_mean": st.mean(r["cop_set"] for r in ok), "ep_next_set_share": share("ep_next_set", "elements"),
            "rows": rows,
        }
    (ROOT / "research/harness/fplcache_manifest.json").write_text(json.dumps(manifest, indent=1))
    (ROOT / "research/results/fplcache_check.json").write_text(json.dumps(check, indent=1))
    print(json.dumps({"commit": sha, "listed": len(files), "first": manifest["first"], "last": manifest["last"]}))
    for s, c in check["seasons"].items():
        print(s, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items() if k != "rows"}))


if __name__ == "__main__":
    main()
