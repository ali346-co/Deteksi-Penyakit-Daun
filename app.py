"""
Aplikasi web lokal: klasifikasi penyakit daun (TLMViT / baseline)

Tidak perlu training ulang dan tidak perlu install library tambahan.
Memakai bobot hasil tlmvit_fast.py (hasil_fast_*/best.weights.h5).

Jalankan dari folder FinalProject:
    python app.py
Lalu buka di browser Windows:  http://localhost:7860
Hentikan dengan Ctrl+C di terminal.

Opsi:  --port 7860   --host 127.0.0.1
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG19
from tensorflow.keras.applications.vgg19 import preprocess_input

# Urutan kelas HARUS sama dengan saat pelatihan (folder diurutkan alfabet).
CLASS_NAMES = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy",
]
NUM_CLASSES = len(CLASS_NAMES)
FEAT_SHAPE = (8, 8, 512)
IMG_SIZE = (256, 256)
MAX_UPLOAD = 20 * 1024 * 1024

# Harus sama persis dengan tlmvit_fast.py
PATCH_GRID = 2
PROJ_DIM = 64
NUM_HEADS = 4
NUM_LAYERS = 8
TRANSFORMER_MLP = [128, 64]
CLASSIFIER_MLP = [1024, 512]

MODE_LABEL = {"baseline": "VGG19 saja (baseline)", "tlmvit": "VGG19 + ViT (TLMViT)"}


class ClassTokenAndPosition(layers.Layer):
    def build(self, input_shape):
        n_tokens, dim = input_shape[1], input_shape[2]
        self.cls = self.add_weight(
            name="cls_token", shape=(1, 1, dim), initializer="random_normal")
        self.pos = self.add_weight(
            name="pos_embedding", shape=(1, n_tokens + 1, dim), initializer="random_normal")
        super().build(input_shape)

    def call(self, x):
        batch = tf.shape(x)[0]
        cls = tf.tile(self.cls, [batch, 1, 1])
        return tf.concat([cls, x], axis=1) + self.pos


def transformer_block(x):
    h = layers.LayerNormalization(epsilon=1e-6)(x)
    h = layers.MultiHeadAttention(num_heads=NUM_HEADS, key_dim=PROJ_DIM)(h, h)
    x = layers.Add()([h, x])
    h = layers.LayerNormalization(epsilon=1e-6)(x)
    for units in TRANSFORMER_MLP:
        h = layers.Dense(units, activation="gelu")(h)
    return layers.Add()([h, x])


def split_into_patches(x, channels):
    g = PATCH_GRID
    ps = 8 // g
    x = layers.Reshape((g, ps, g, ps, channels))(x)
    x = layers.Permute((1, 3, 2, 4, 5))(x)
    return layers.Reshape((g * g, ps * ps * channels))(x)


def build_head(mode):
    inputs = layers.Input(shape=FEAT_SHAPE, dtype="float16")
    x = layers.Rescaling(1.0)(inputs)
    x = layers.LayerNormalization(axis=-1, epsilon=1e-6)(x)
    channels = FEAT_SHAPE[-1]

    if mode == "tlmvit":
        x = split_into_patches(x, channels)
        x = layers.Dense(PROJ_DIM)(x)
        x = ClassTokenAndPosition()(x)
        for _ in range(NUM_LAYERS):
            x = transformer_block(x)
        x = layers.LayerNormalization(epsilon=1e-6)(x)
        x = layers.Flatten()(x)
        x = layers.Dropout(0.3)(x)
    else:
        x = layers.Flatten()(x)

    for units in CLASSIFIER_MLP:
        x = layers.Dense(units, activation="relu")(x)
        x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return models.Model(inputs, outputs, name=mode)


# ----------------------------------------------------------------------
# Memuat model (sekali, saat server dinyalakan)
# ----------------------------------------------------------------------
HEADS = {}
BASE = None
LOCK = threading.Lock()


def load_models():
    global BASE
    for mode in ["baseline", "tlmvit"]:
        wpath = os.path.join(f"hasil_fast_{mode}", "best.weights.h5")
        if not os.path.exists(wpath):
            print(f"[!] Bobot tidak ditemukan, dilewati: {wpath}")
            continue
        tf.keras.backend.clear_session()     # samakan penamaan layer dengan saat latih
        head = build_head(mode)
        head.load_weights(wpath)
        HEADS[mode] = head
        print(f"[ok] Model dimuat: {MODE_LABEL[mode]}  <-  {wpath}")
    if not HEADS:
        raise SystemExit("Tidak ada bobot yang bisa dimuat. Jalankan dari folder FinalProject.")
    BASE = VGG19(include_top=False, weights="imagenet", input_shape=IMG_SIZE + (3,))
    BASE.trainable = False
    print("[ok] VGG19 dimuat")


def predict_bytes(data, modes, topk):
    img = tf.io.decode_image(data, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    x = preprocess_input(img)[None, ...]
    with LOCK:
        feats = BASE(x, training=False).numpy().astype(np.float16)
        out = []
        for mode in modes:
            probs = HEADS[mode](feats, training=False).numpy()[0]
            order = np.argsort(probs)[::-1][:topk]
            out.append({
                "model": mode,
                "label": MODE_LABEL[mode],
                "top": [{"class": CLASS_NAMES[i], "prob": float(probs[i])} for i in order],
            })
    return out


# ----------------------------------------------------------------------
# Halaman web
# ----------------------------------------------------------------------
PAGE = r"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Deteksi Penyakit Daun</title>
<style>
  :root {
    --bg: #f5f7f4; --card: #ffffff; --text: #1d2a22; --muted: #62706a;
    --line: #dfe5df; --accent: #2f7d4f; --accent-soft: #e3f1e8; --bar: #cfe3d6;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #151a17; --card: #1e2521; --text: #e8efe9; --muted: #9aa8a0;
      --line: #2f3933; --accent: #5cc184; --accent-soft: #23362b; --bar: #2c4436;
    }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  main { max-width: 920px; margin: 0 auto; padding: 28px 18px 48px; }
  h1 { font-size: 1.5rem; margin: 0 0 4px; }
  .sub { color: var(--muted); margin: 0 0 22px; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  @media (max-width: 720px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--line);
          border-radius: 14px; padding: 18px; }
  #drop { border: 2px dashed var(--line); border-radius: 12px; min-height: 280px;
          display: flex; align-items: center; justify-content: center; text-align: center;
          cursor: pointer; color: var(--muted); padding: 12px; transition: .15s; }
  #drop.over { border-color: var(--accent); background: var(--accent-soft); }
  #drop img { max-width: 100%; max-height: 320px; border-radius: 8px; }
  label { font-size: .85rem; color: var(--muted); display: block; margin: 14px 0 6px; }
  select { width: 100%; padding: 10px; border-radius: 8px; border: 1px solid var(--line);
           background: var(--card); color: var(--text); font-size: 1rem; }
  button { margin-top: 14px; width: 100%; padding: 12px; border: 0; border-radius: 8px;
           background: var(--accent); color: #fff; font-size: 1rem; cursor: pointer; }
  button:disabled { opacity: .5; cursor: default; }
  .res h2 { font-size: 1rem; margin: 0 0 10px; }
  .res + .res { margin-top: 18px; padding-top: 16px; border-top: 1px solid var(--line); }
  .row { position: relative; margin: 8px 0; border-radius: 8px; overflow: hidden;
         background: var(--accent-soft); }
  .bar { position: absolute; inset: 0 auto 0 0; background: var(--bar); }
  .row.top .bar { background: var(--accent); opacity: .85; }
  .row span { position: relative; display: flex; justify-content: space-between;
              gap: 10px; padding: 8px 10px; font-size: .92rem; }
  .row.top span { color: #fff; font-weight: 600; }
  .empty, .err { color: var(--muted); }
  .err { color: #c0392b; }
  .note { font-size: .8rem; color: var(--muted); margin-top: 16px; }
</style>
</head>
<body>
<main>
  <h1>Deteksi Penyakit Daun</h1>
  <p class="sub">Unggah foto daun tomat, kentang, atau paprika. Model mengenali 15 kelas PlantVillage.</p>
  <div class="grid">
    <section class="card">
      <div id="drop" tabindex="0">
        <div id="dropText">Seret gambar ke sini<br>atau klik untuk memilih file</div>
      </div>
      <input id="file" type="file" accept="image/*" hidden>
      <label for="model">Model</label>
      <select id="model">__OPTIONS__</select>
      <button id="go" disabled>Prediksi</button>
    </section>
    <section class="card" id="out">
      <p class="empty">Hasil prediksi akan tampil di sini.</p>
    </section>
  </div>
  <p class="note">Model hanya mengenal 15 kelas. Gambar di luar kelas tersebut tetap akan ditebak sebagai salah satunya.</p>
</main>
<script>
const drop = document.getElementById('drop');
const fileInput = document.getElementById('file');
const go = document.getElementById('go');
const out = document.getElementById('out');
const modelSel = document.getElementById('model');
let current = null;

function pretty(s) { return s.replace(/_+/g, ' ').trim(); }

function setFile(f) {
  if (!f || !f.type.startsWith('image/')) return;
  current = f;
  const img = document.createElement('img');
  img.src = URL.createObjectURL(f);
  drop.replaceChildren(img);
  go.disabled = false;
  predict();
}

drop.addEventListener('click', () => fileInput.click());
drop.addEventListener('keydown', e => { if (e.key === 'Enter') fileInput.click(); });
fileInput.addEventListener('change', () => setFile(fileInput.files[0]));
['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => {
  e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => {
  e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => setFile(e.dataTransfer.files[0]));
go.addEventListener('click', predict);
modelSel.addEventListener('change', () => { if (current) predict(); });

async function predict() {
  if (!current) return;
  go.disabled = true;
  out.replaceChildren(Object.assign(document.createElement('p'),
    { className: 'empty', textContent: 'Memproses...' }));
  try {
    const r = await fetch('/predict?model=' + encodeURIComponent(modelSel.value) + '&topk=5',
      { method: 'POST', body: current });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || 'Gagal memproses gambar');
    render(data.results);
  } catch (e) {
    out.replaceChildren(Object.assign(document.createElement('p'),
      { className: 'err', textContent: 'Error: ' + e.message }));
  } finally {
    go.disabled = false;
  }
}

function render(results) {
  out.replaceChildren();
  results.forEach(res => {
    const box = document.createElement('div');
    box.className = 'res';
    const h = document.createElement('h2');
    h.textContent = res.label;
    box.appendChild(h);
    res.top.forEach((t, i) => {
      const row = document.createElement('div');
      row.className = 'row' + (i === 0 ? ' top' : '');
      const bar = document.createElement('div');
      bar.className = 'bar';
      bar.style.width = (t.prob * 100).toFixed(1) + '%';
      const span = document.createElement('span');
      const a = document.createElement('b');
      a.style.fontWeight = 'inherit';
      a.textContent = pretty(t.class);
      const b = document.createElement('b');
      b.style.fontWeight = 'inherit';
      b.textContent = (t.prob * 100).toFixed(2) + '%';
      span.append(a, b);
      row.append(bar, span);
      box.appendChild(row);
    });
    out.appendChild(box);
  });
}
</script>
</body>
</html>
"""


def build_page():
    opts = []
    if "baseline" in HEADS:
        opts.append(f'<option value="baseline">{MODE_LABEL["baseline"]}</option>')
    if "tlmvit" in HEADS:
        opts.append(f'<option value="tlmvit">{MODE_LABEL["tlmvit"]}</option>')
    if len(HEADS) == 2:
        opts.append('<option value="both">Bandingkan kedua model</option>')
    return PAGE.replace("__OPTIONS__", "".join(opts)).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj).encode("utf-8"))

    def do_GET(self):
        if urlparse(self.path).path == "/":
            self._send(200, build_page(), "text/html; charset=utf-8")
        else:
            self._json(404, {"error": "tidak ditemukan"})

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/predict":
            return self._json(404, {"error": "tidak ditemukan"})
        qs = parse_qs(url.query)
        mode = qs.get("model", ["baseline"])[0]
        try:
            topk = max(1, min(int(qs.get("topk", ["5"])[0]), NUM_CLASSES))
        except ValueError:
            topk = 5
        modes = list(HEADS) if mode == "both" else [mode]
        if any(m not in HEADS for m in modes):
            return self._json(400, {"error": "model tidak tersedia"})
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0 or length > MAX_UPLOAD:
            return self._json(400, {"error": "ukuran gambar tidak valid (maks 20 MB)"})
        data = self.rfile.read(length)
        try:
            results = predict_bytes(data, modes, topk)
        except Exception as e:
            return self._json(400, {"error": f"gambar tidak bisa dibaca: {type(e).__name__}"})
        self._json(200, {"results": results})

    def log_message(self, fmt, *a):
        pass   # terminal tetap bersih


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    print("Memuat model, mohon tunggu...")
    load_models()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"\nSiap. Buka di browser Windows: http://localhost:{args.port}")
    print("Hentikan dengan Ctrl+C.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDihentikan.")


if __name__ == "__main__":
    main()
