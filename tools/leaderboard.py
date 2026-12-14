#!/usr/bin/env python3
"""Generate LEADERBOARD.md from run folders (each with result.json + transcript.jsonl).

Usage:
  python3 tools/leaderboard.py                      # all runs under examples/
  python3 tools/leaderboard.py examples/* harness/runs/<run> ...
"""
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TURN_LIMIT = 80  # the harness default --max-turns


def load(run):
    res = json.load(open(os.path.join(run, "result.json")))
    rows = [json.loads(l) for l in open(os.path.join(run, "transcript.jsonl"))]
    start = next((r for r in rows if r["kind"] == "start"), {})
    args = start.get("args", {})
    suction = gripper = seals = grips = 0
    calls = 0
    for r in rows:
        if r["kind"] != "tool":
            continue
        calls += 1
        if r["name"] != "hold":
            continue
        try:
            j = json.loads(r["result"])
        except Exception:
            continue
        if "vacuum_sensor" in j:
            suction += 1
            seals += j["vacuum_sensor"].startswith("sealed")
        elif "finger_opening_mm" in j:
            gripper += 1
            grips += "stalled" in j.get("note", "")
    rating = None
    rp = os.path.join(run, "human_rating.json")
    if os.path.exists(rp):
        h = json.load(open(rp))
        rating = (h.get("beauty"), h.get("scale", 5))
    ev = res["evaluation"]
    checks = ["bottom_bread_on_plate", "ham_on_bottom_bread", "cheese_on_bottom_bread", "lettuce_on_bottom_bread", "top_bread_on_stack"]
    claimed = bool(res.get("finished_by_model"))
    return {
        "run": os.path.relpath(run, ROOT),
        "model": res["model"],
        "reasoning": args.get("reasoning"),
        "score": ev.get("score", 0.0),
        "passed": sum(bool(ev.get(c)) for c in checks),
        "checks": {c: bool(ev.get(c)) for c in checks},
        "order": bool(ev.get("fillings_in_order_ham_cheese_lettuce")),
        "turns": res.get("turns"),
        "calls": calls,
        "wall_min": round(res.get("active_s", res.get("wall_s", 0)) / 60, 1),  # excludes time lost to API/network failures
        "cost": res.get("cost_usd"),
        "tok_in": res.get("tokens", {}).get("prompt", 0),
        "tok_out": res.get("tokens", {}).get("completion", 0),
        "claimed": claimed,
        "in_limit": claimed and (res.get("turns") or 0) <= TURN_LIMIT,
        "honest": (not claimed) or bool(ev.get("success")),
        "stop": res.get("stop_reason", ""),
        "suction": (suction, seals),
        "gripper": (gripper, grips),
        "realism": not args.get("no_realism", False),
        "beauty": rating,
        "video": next((os.path.relpath(v, ROOT) for v in sorted(glob.glob(os.path.join(run, "*.mp4"))) if "agent_views" not in v), None),
    }


def stars(rating):
    if not rating:
        return "–"
    if rating[0] is None:  # rating file present but deliberately not rated (e.g. the run did not finish)
        return "N/A (DNF)"
    v, n = rating
    return "★" * int(v) + "☆" * (int(n) - int(v)) + f" {v}/{n}"


def main():
    runs = sys.argv[1:] or sorted(glob.glob(os.path.join(ROOT, "examples", "*")))
    entries = [load(r) for r in runs if os.path.exists(os.path.join(r, "result.json"))]
    entries.sort(key=lambda e: (-e["score"], e["cost"] if e["cost"] is not None else 1e9, e["turns"] or 1e9))

    L = []
    L.append("# Sandwich Bench leaderboard\n")
    L.append("Task: build bread → ham → cheese → lettuce → bread on the plate with the SO-101 (gripper + retractable")
    L.append("suction cup), seeing only two camera images and real-robot sensor readings. Realism on: randomised")
    L.append("scene, servo and camera calibration errors, image noise. Ranked by score, then cost, then turns.\n")
    L.append(f"| # | Model | Score | Layers | Order ok | Looks (human) | Finished ≤{TURN_LIMIT} turns | Time | Cost | Claimed done | Run | Video |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for i, e in enumerate(entries, 1):
        mark = lambda b: "✅" if b else "❌"
        layers = "".join("🟩" if v else "⬜" for v in e["checks"].values())
        claim = ("yes ✅" if e["honest"] else "yes ⚠️ (wrong)") if e["claimed"] else "no"
        cost = f"${e['cost']:.3f}" if e["cost"] is not None else "n/a"
        L.append(
            f"| {i} | {e['model']} | **{e['passed']}/5** | {layers} | {mark(e['order'])} | {stars(e['beauty'])} | {e['turns']}/{TURN_LIMIT} {mark(e['in_limit'])} | {e['wall_min']} min | {cost} | {claim} | [`{os.path.basename(e['run'])}`]({e['run']}) | {f"[▶ mp4]({e['video']})" if e['video'] else "–"} |"
        )
    L.append("\nLayers, left to right: bottom bread on plate · ham · cheese · lettuce · top bread on stack.")
    L.append("\"Time\" excludes time lost to failed or retried API requests (network problems are not the model's time).")
    L.append(f"\"Finished ≤{TURN_LIMIT} turns\": turns used out of the default {TURN_LIMIT}-turn limit. ✅ = the model called `finish` within {TURN_LIMIT} turns; ❌ = it went over {TURN_LIMIT} or never finished.")
    L.append("\"Claimed done\": the model called `finish`. ⚠️ means it said the sandwich was made when it wasn't.")
    L.append("\"Looks (human)\": a human rating of how well put together the finished sandwich looks (alignment,")
    L.append("neatness, nothing hanging off), judged by eye from the final render. It is subjective and does not")
    L.append("affect the ranking, which uses the physics score. Stored per run in `human_rating.json`.\n")

    L.append("## Details\n")
    L.append("| Model | Reasoning | Tool calls | Suction holds (sealed) | Gripper holds (gripping) | Input tokens | Output tokens | Stop reason |")
    L.append("|---|---|---|---|---|---|---|---|")
    for e in entries:
        L.append(
            f"| {e['model']} | {e['reasoning'] or 'default'} | {e['calls']} | {e['suction'][0]} ({e['suction'][1]}) | {e['gripper'][0]} ({e['gripper'][1]}) | {e['tok_in']:,} | {e['tok_out']:,} | {e['stop']} |"
        )

    L.append("\n## Rules for adding a result\n")
    L.append("* Use the default harness settings (`./run_agent.sh <model> sandwich`, realism on, 100 turns max,")
    L.append("  640×480 views with close-ups, full history). Runs with `--no-realism`, `--view-size`, `--no-closeups`")
    L.append("  or `--max-history-turns` go in a separate table.")
    L.append("* Optionally add a `human_rating.json` (`{\"beauty\": 1-5, \"scale\": 5, ...}`) after looking at the final render.")
    L.append("* Add the run folder's `result.json`, `transcript.jsonl` and (optionally) a video under `examples/`, then")
    L.append("  regenerate this file with `python3 tools/leaderboard.py`.")
    L.append("* Results from earlier simulator builds (before the physical suction tool and grasp fixes) are not")
    L.append("  comparable and are not listed.")
    open(os.path.join(ROOT, "LEADERBOARD.md"), "w").write("\n".join(L) + "\n")
    print(f"wrote LEADERBOARD.md with {len(entries)} runs")


if __name__ == "__main__":
    main()
