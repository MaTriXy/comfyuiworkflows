import os
import io
import sys
import time
import html
import base64
import tempfile
import threading
import contextlib
import subprocess
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

model_name = "baidu/Unlimited-OCR-2"
image_dir = os.path.expanduser("~/Downloads/TransferData/images/OCRnew")
out_dir = os.path.expanduser("~/unlimited-ocr2/output")
os.makedirs(out_dir, exist_ok=True)
tmp_dir = tempfile.mkdtemp(prefix="uocr_")
MAX_SIDE = 1600

TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>%%TITLE%%</title>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
<style>
body { font-family: Arial, sans-serif; background: #111; color: #eee; margin: 0; padding: 24px; }
h1 { font-size: 26px; margin: 0 0 6px 0; }
.meta { color: #9aa; margin-bottom: 18px; }
.wrap { display: flex; gap: 24px; align-items: flex-start; }
.panel { background: #1c1c1c; border-radius: 10px; padding: 16px; flex: 1; min-width: 0; }
.panel h2 { margin: 0 0 12px 0; font-size: 18px; color: #6cf; }
img { max-width: 100%; border-radius: 6px; }
.label { color: #fc6; font-size: 13px; text-transform: uppercase; margin: 14px 0 4px 0; }
.block { background: #fff; color: #000; border-radius: 6px; padding: 12px; overflow-x: auto; }
pre { white-space: pre-wrap; margin: 0; font-size: 16px; }
</style></head><body>
<h1>Unlimited OCR 2</h1>
<div class="meta">%%TITLE%% | %%TIME%%</div>
<div class="wrap">
<div class="panel"><h2>Input</h2><img src="data:image/jpeg;base64,%%IMG%%"></div>
<div class="panel"><h2>Output</h2>%%BODY%%</div>
</div></body></html>"""


def parse(text):
    seen = []
    for chunk in text.split("<PAGE>"):
        if chunk.strip() and chunk not in seen:
            seen.append(chunk)
    blocks = []
    for chunk in seen:
        parts = chunk.split("<BLOCK>")
        parts = parts[1:] if len(parts) > 1 else parts
        for b in parts:
            if "<FORK>" in b:
                head, body = b.split("<FORK>", 1)
                label = head.split("[")[0].strip() or "text"
            else:
                label, body = "text", b
            if body.strip():
                blocks.append((label, body.strip()))
    return blocks


def build_html(title, jpg_path, blocks, secs):
    with open(jpg_path, "rb") as f:
        img = base64.b64encode(f.read()).decode("utf-8")
    body = ""
    for label, content in blocks:
        body += '<div class="label">%s</div>' % html.escape(label)
        if "$$" in content:
            body += '<div class="block">%s</div>' % html.escape(content)
        else:
            body += '<div class="block"><pre>%s</pre></div>' % html.escape(content)
    page = TEMPLATE.replace("%%TITLE%%", html.escape(title))
    page = page.replace("%%TIME%%", "%.1fs" % secs)
    page = page.replace("%%IMG%%", img).replace("%%BODY%%", body)
    return page


def heartbeat(stop, start):
    while not stop.is_set():
        sys.__stdout__.write("\rReading... %ds" % (time.time() - start))
        sys.__stdout__.flush()
        time.sleep(1)


print("Loading model...")
quiet = io.StringIO()
with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
    ).eval().cuda()
print("Model ready.")

exts = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp")
if len(sys.argv) > 1:
    files = [sys.argv[1]]
else:
    files = sorted(f for f in os.listdir(image_dir) if f.lower().endswith(exts))

for name in files:
    src = os.path.join(image_dir, name)
    stem = os.path.splitext(name)[0]
    jpg_path = os.path.join(tmp_dir, stem + ".jpg")
    img = Image.open(src).convert("RGB")
    print("\n" + "=" * 60)
    print("IMAGE:", name, "| size:", img.size)
    print("=" * 60)
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        print("Resized to:", img.size)
    img.save(jpg_path, quality=95)

    start = time.time()
    stop = threading.Event()
    t = threading.Thread(target=heartbeat, args=(stop, start), daemon=True)
    t.start()
    quiet = io.StringIO()
    with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
        text = model.infer(
            tokenizer,
            image_file=jpg_path,
            output_path=os.path.join(out_dir, stem),
            save_results=True,
        )
    stop.set()
    t.join()
    secs = time.time() - start
    text = text if isinstance(text, str) else str(text)

    blocks = parse(text)
    print("\n\nBlocks found: %d | Time: %.1fs\n" % (len(blocks), secs))
    for label, content in blocks:
        print("[%s]" % label.upper())
        print(content)
        print()

    with open(os.path.join(out_dir, stem + ".md"), "w", encoding="utf-8") as f:
        f.write(text)

    html_path = os.path.join(out_dir, stem + ".html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(build_html(name, jpg_path, blocks, secs))
    print("Saved:", html_path)

    if len(files) == 1:
        subprocess.Popen(["xdg-open", html_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
