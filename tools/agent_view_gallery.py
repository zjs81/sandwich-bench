"""Build a gallery of exactly what the agent saw each turn (from a harness run folder).
Usage: python3 tools/agent_view_gallery.py harness/runs/<run>   -> <run>/agent_views/index.html + agent_views.mp4
"""
import glob, html, json, os, subprocess, sys
from PIL import Image, ImageDraw, ImageFont

run = os.path.abspath(sys.argv[1])
out = os.path.join(run, "agent_views")
os.makedirs(out, exist_ok=True)
rows = [json.loads(l) for l in open(os.path.join(run, "transcript.jsonl"))]
said, did = {}, {}
for r in rows:
    if r["kind"] == "assistant" and r.get("content"):
        said[r["turn"]] = r["content"].strip()
    if r["kind"] == "tool":
        res = r["result"]
        try:
            j = json.loads(res)
            if "vacuum_sensor" in j: res = "vacuum: " + j["vacuum_sensor"]
            elif "waypoints" in j: res = "; ".join(w["status"] for w in j["waypoints"])
            elif "suction_cup" in j: res = j["suction_cup"]
            elif isinstance(j, dict) and "xyz_m" in j: res = f"xyz {j['xyz_m']}"
            elif isinstance(j, list): res = f"{len(j)} points"
        except Exception:
            pass
        did.setdefault(r["turn"], []).append(f"{r['name']} → {str(res)[:70]}")
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    big = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
except OSError:
    font = big = ImageFont.load_default()

turns = sorted({int(os.path.basename(f)[4:7]) for f in glob.glob(os.path.join(run, "turn*_view*.jpg"))})
cards = []
for t in turns:
    views = sorted(glob.glob(os.path.join(run, f"turn{t:03d}_view*.jpg")))
    imgs = [Image.open(v).convert("RGB") for v in views]
    cams, extras = imgs[:2], imgs[2:]
    W = 1300
    thumbs = []
    for im in extras:
        im = im.copy(); im.thumbnail((240, 240)); thumbs.append(im)
    # what the agent did NEXT (turn t+1) after seeing these images
    nxt = did.get(t + 1, [])
    text_lines = []
    if t + 1 in said:
        text_lines.append("“" + said[t + 1][:150] + "”")
    text_lines += nxt[:5]
    H = 532 + (250 if thumbs else 0) + 22 * len(text_lines) + 50
    card = Image.new("RGB", (W, H), (22, 22, 24))
    d = ImageDraw.Draw(card)
    label = "Initial observation" if t == 0 else f"After turn {t}"
    d.text((12, 8), label, fill=(255, 210, 80), font=big)
    for i, im in enumerate(cams):
        card.paste(im, (10 + i * 645, 42))
    x = 10
    for im in thumbs:
        card.paste(im, (x, 532)); x += im.width + 8
    y = 532 + (250 if thumbs else 0)
    d.text((12, y), "Agent's next move:", fill=(150, 200, 255), font=font); y += 22
    for line in text_lines:
        d.text((24, y), line, fill=(230, 230, 230), font=font); y += 22
    p = os.path.join(out, f"turn{t:03d}.jpg")
    card.save(p, quality=88)
    cards.append((t, os.path.basename(p), label))

with open(os.path.join(out, "index.html"), "w") as f:
    f.write("<!doctype html><meta charset=utf-8><title>What the agent saw</title><style>body{background:#111;color:#ddd;font-family:sans-serif;margin:20px}img{max-width:100%;display:block;margin:6px 0 28px;border:1px solid #333}h1{font-weight:600}</style>")
    f.write(f"<h1>What the agent saw, turn by turn</h1><p>{html.escape(os.path.basename(run))}: two exterior cameras (640×480, pixel rulers), automatic tool close-ups and any zooms it requested.</p>")
    for t, name, label in cards:
        f.write(f"<h3>{html.escape(label)}</h3><img src='{name}' loading=lazy>")
# slideshow video: 2 s per turn
lst = os.path.join(out, "list.txt")
with open(lst, "w") as f:
    for _, name, _ in cards:
        f.write(f"file '{name}'\nduration 2\n")
    f.write(f"file '{cards[-1][1]}'\n")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-vf", "scale=1300:-2,format=yuv420p", "-r", "30", os.path.join(out, "agent_views.mp4")], check=True, cwd=out)
print(out, len(cards), "turns")
