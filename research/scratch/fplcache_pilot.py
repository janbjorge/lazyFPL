
import csv, json, lzma, sys, statistics as st, datetime as dt
snap, vdir = sys.argv[1], sys.argv[2]
b = json.loads(lzma.open(snap).read())
ev = {e["id"]: e for e in b["events"]}
e10 = ev[10]
print("events: gw10 deadline", e10["deadline_time"], "is_next", e10.get("is_next"), "is_current", e10.get("is_current"), "| gw9 finished", ev[9].get("finished"), "data_checked", ev[9].get("data_checked"))
print("snapshot file time 2024-11-02T06:30Z (from path)")
els = b["elements"]
print("elements", len(els), "| total_players", b.get("total_players"))
raw = {int(r["id"]): r for r in csv.DictReader(open(f"{vdir}/players_raw.csv", encoding="utf-8"))}
mg = list(csv.DictReader(open(f"{vdir}/merged_gw.csv", encoding="utf-8")))
val10 = {int(r["element"]): int(r["value"]) for r in mg if r["GW"] == "10"}
sel10 = {int(r["element"]): int(r["selected"]) for r in mg if r["GW"] == "10"}
pts = {}
for r in mg:
    if int(r["GW"]) <= 9:
        pts[int(r["element"])] = pts.get(int(r["element"]), 0) + int(r["total_points"])
y10 = {}
for r in mg:
    if r["GW"] == "10":
        y10[int(r["element"])] = y10.get(int(r["element"]), 0) + int(r["total_points"])
def share(pairs):
    pairs = list(pairs); n = len(pairs)
    return f"{sum(a == b for a, b in pairs)}/{n}"
inraw = [e for e in els if e["id"] in raw]
print("join id->vaastav players_raw:", f"{len(inraw)}/{len(els)}")
print("code equal:", share((e["code"], int(raw[e["id"]]["code"])) for e in inraw))
print("element_type equal:", share((e["element_type"], int(raw[e["id"]]["element_type"])) for e in inraw))
print("team id equal:", share((e["team"], int(raw[e["id"]]["team"])) for e in inraw))
both = [e for e in els if e["id"] in val10]
print("now_cost == merged_gw GW10 value:", share((e["now_cost"], val10[e["id"]]) for e in both))
print("cumulative total_points == sum merged_gw GW1-9:", share((e["total_points"], pts.get(e["id"], 0)) for e in both))
tp = b.get("total_players") or 1
sb = [(float(e["selected_by_percent"]), 100 * sel10[e["id"]] / tp) for e in both]
print("selected_by_percent vs merged_gw selected/total_players: corr", round(st.correlation([a for a, _ in sb], [c for _, c in sb]), 4), "max abs diff pct-pts", round(max(abs(a - c) for a, c in sb), 3))
keys = ["ep_next", "ep_this", "chance_of_playing_next_round", "news", "status", "news_added"]
print("fields present:", {k: k in els[0] for k in keys})
cop = [e["chance_of_playing_next_round"] for e in els]
print("chance_of_playing_next_round non-null", sum(c is not None for c in cop), "| status counts", {s: sum(e["status"] == s for e in els) for s in "adisun"})
na = sorted(e["news_added"] for e in els if e.get("news_added"))
print("latest news_added", na[-1] if na else None)
ep = [(float(e["ep_next"]), y10[e["id"]]) for e in els if e["id"] in y10 and e.get("ep_next") is not None]
print("ep_next vs GW10 points: n", len(ep), "pearson", round(st.correlation([a for a, _ in ep], [b_ for _, b_ in ep]), 3), "mean ep", round(st.mean(a for a, _ in ep), 3), "mean pts", round(st.mean(b_ for _, b_ in ep), 3))
