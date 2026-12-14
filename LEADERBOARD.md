# Sandwich Bench leaderboard

Task: build bread → ham → cheese → lettuce → bread on the plate with the SO-101 (gripper + retractable
suction cup), seeing only two camera images and real-robot sensor readings. Realism on: randomised
scene, servo and camera calibration errors, image noise. Ranked by score, then cost, then turns.

| # | Model | Score | Layers | Order ok | Looks (human) | Finished ≤80 turns | Time | Cost | Claimed done | Run | Video |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | tencent/hy4-flash | **5/5** | 🟩🟩🟩🟩🟩 | ✅ | ★★★☆☆ 3/5 | 30/80 ✅ | 5.7 min | $0.008 | yes ✅ | [`hy4-flash-sandwich`](examples/hy4-flash-sandwich) | [▶ mp4](examples/hy4-flash-sandwich/animation_eevee.mp4) |
| 2 | minimax/minimax-m3.1-flash | **5/5** | 🟩🟩🟩🟩🟩 | ✅ | ★★★★★ 5/5 | 49/80 ✅ | 12.3 min | $0.073 | yes ✅ | [`minimax-m3.1-flash-sandwich`](examples/minimax-m3.1-flash-sandwich) | [▶ mp4](examples/minimax-m3.1-flash-sandwich/animation_eevee.mp4) |
| 3 | anthropic/claude-haiku-5.5 | **5/5** | 🟩🟩🟩🟩🟩 | ✅ | ★★★★★ 5/5 | 33/80 ✅ | 11.9 min | $0.090 | yes ✅ | [`haiku-5.5-sandwich`](examples/haiku-5.5-sandwich) | [▶ mp4](examples/haiku-5.5-sandwich/animation.mp4) |
| 4 | deepseek/deepseek-v4.1-flash-1017 | **3/5** | 🟩🟩🟩⬜⬜ | ❌ | ★★★★☆ 4/5 | 71/80 ✅ | 13.9 min | $0.071 | yes ⚠️ (wrong) | [`deepseek-v4.1-flash-sandwich`](examples/deepseek-v4.1-flash-sandwich) | [▶ mp4](examples/deepseek-v4.1-flash-sandwich/animation_eevee.mp4) |
| 5 | deepseek/deepseek-v4.1-flash-1214 | **2/5** | 🟩🟩⬜⬜⬜ | ❌ | N/A (DNF) | 80/80 ❌ | 23.1 min | $0.116 | no | [`deepseek-v4.1-flash-1214-sandwich`](examples/deepseek-v4.1-flash-1214-sandwich) | [▶ mp4](examples/deepseek-v4.1-flash-1214-sandwich/animation_eevee.mp4) |

Layers, left to right: bottom bread on plate · ham · cheese · lettuce · top bread on stack.
"Time" excludes time lost to failed or retried API requests (network problems are not the model's time).
"Finished ≤80 turns": turns used out of the default 80-turn limit. ✅ = the model called `finish` within 80 turns; ❌ = it went over 80 or never finished.
"Claimed done": the model called `finish`. ⚠️ means it said the sandwich was made when it wasn't.
"Looks (human)": a human rating of how well put together the finished sandwich looks (alignment,
neatness, nothing hanging off), judged by eye from the final render. It is subjective and does not
affect the ranking, which uses the physics score. Stored per run in `human_rating.json`.

## Details

| Model | Reasoning | Tool calls | Suction holds (sealed) | Gripper holds (gripping) | Input tokens | Output tokens | Stop reason |
|---|---|---|---|---|---|---|---|
| tencent/hy4-flash | high | 33 | 5 (4) | 0 (0) | 526,823 | 8,931 | model called finish |
| minimax/minimax-m3.1-flash | high | 56 | 6 (4) | 0 (0) | 1,981,059 | 38,318 | model called finish |
| anthropic/claude-haiku-5.5 | high | 85 | 15 (5) | 0 (0) | 763,158 | 28,390 | model called finish |
| deepseek/deepseek-v4.1-flash-1017 | high | 86 | 4 (2) | 3 (3) | 4,751,996 | 98,599 | model called finish |
| deepseek/deepseek-v4.1-flash-1214 | high | 97 | 7 (2) | 0 (0) | 5,761,511 | 86,716 | max_turns |

## Rules for adding a result

* Use the default harness settings (`./run_agent.sh <model> sandwich`, realism on, 100 turns max,
  640×480 views with close-ups, full history). Runs with `--no-realism`, `--view-size`, `--no-closeups`
  or `--max-history-turns` go in a separate table.
* Optionally add a `human_rating.json` (`{"beauty": 1-5, "scale": 5, ...}`) after looking at the final render.
* Add the run folder's `result.json`, `transcript.jsonl` and (optionally) a video under `examples/`, then
  regenerate this file with `python3 tools/leaderboard.py`.
* Results from earlier simulator builds (before the physical suction tool and grasp fixes) are not
  comparable and are not listed.
