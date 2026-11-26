"""
TLMViT VERSI CEPAT (VGG19 + ViT + MLP) - PlantVillage 15 kelas

VGG19 dibekukan, jadi fitur 8x8x512 dihitung SEKALI lalu disimpan ke disk.
ViT dan MLP dilatih dari fitur tersimpan itu (jauh lebih cepat).

Augmentasi: data latih digandakan (1 salinan asli + 1 salinan hasil augmentasi),
mirip jurnal yang melipatgandakan data latih.

Cara pakai (tanpa perlu mengedit file):
    python tlmvit_fast.py --epochs 2      # tes cepat
    python tlmvit_fast.py                 # jalan penuh (25 epoch)
Opsi lain:
    --data-dir PATH   --cache-dir PATH   --extract-batch 8   --lr 3e-4
"""
import os

# Harus di-set SEBELUM import tensorflow.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")        # sembunyikan log OOM cuDNN yang tidak fatal
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import argparse
import hashlib
import json
import random

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG19
from tensorflow.keras.applications.vgg19 import preprocess_input
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# ----------------------------------------------------------------------
# 1. KONFIGURASI
# ----------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--data-dir",
                    default="/mnt/c/TUGAS dan Materi/SEMESTER 5/ML/FinalProject/PlantVillage")
parser.add_argument("--cache-dir", default="fitur_cache")
parser.add_argument("--epochs", type=int, default=25)
parser.add_argument("--extract-batch", type=int, default=8)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--lr", type=float, default=3e-4)
args = parser.parse_args()

DATA_DIR = args.data_dir
CACHE_DIR = args.cache_dir
EPOCHS = args.epochs
EXTRACT_BATCH = args.extract_batch
BATCH_SIZE = args.batch_size
LEARNING_RATE = args.lr

SEED = 42
IMG_SIZE = (256, 256)

PATCH_GRID = 2              # 8x8 -> 4 patch (2x2), tiap patch 4x4xC
PROJ_DIM = 64
NUM_HEADS = 4
NUM_LAYERS = 8
TRANSFORMER_MLP = [128, 64]
CLASSIFIER_MLP = [1024, 512]

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow:", tf.__version__)
print("GPU terdeteksi:", gpus)
for g in gpus:
    try:
        tf.config.experimental.set_memory_growth(g, True)
    except Exception:
        pass
print(f"Epoch: {EPOCHS} | Extract batch: {EXTRACT_BATCH} | LR: {LEARNING_RATE}")

# ----------------------------------------------------------------------
# 2. MEMUAT DAFTAR GAMBAR
# ----------------------------------------------------------------------
IMG_EXT = (".jpg", ".jpeg", ".png")


def has_images(folder):
    return any(f.lower().endswith(IMG_EXT) for f in os.listdir(folder))


def find_class_root(path):
    """Turun ke dalam folder selama hanya ada 1 subfolder dan belum ada gambar."""
    while True:
        subs = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
        if len(subs) == 1 and not has_images(path):
            path = os.path.join(path, subs[0])
            continue
        return path


def list_images(root):
    """Hanya folder yang benar-benar berisi gambar yang dihitung sebagai kelas."""
    classes, paths, labels, skipped = [], [], [], []
    for c in sorted(os.listdir(root)):
        folder = os.path.join(root, c)
        if not os.path.isdir(folder):
            continue
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT))
        if not files:
            skipped.append(c)
            continue
        idx = len(classes)
        classes.append(c)
        for f in files:
            paths.append(os.path.join(folder, f))
            labels.append(idx)
    if skipped:
        print("Folder tanpa gambar (dilewati):", skipped)
    return np.array(paths), np.array(labels), classes


if not os.path.isdir(DATA_DIR):
    raise SystemExit(f"DATA_DIR tidak ditemukan: {DATA_DIR}")

root = find_class_root(DATA_DIR)
paths, labels, class_names = list_images(root)
NUM_CLASSES = len(class_names)
print(f"Folder data  : {root}")
print(f"Jumlah kelas : {NUM_CLASSES} (jurnal: 15)")
print(f"Jumlah gambar: {len(paths)} (jurnal: 20.638)")
if NUM_CLASSES != 15:
    print("PERINGATAN: jumlah kelas bukan 15, cek struktur folder dataset.")

# 80% latih, 10% validasi, 10% uji (stratified)
p_train, p_tmp, y_train, y_tmp = train_test_split(
    paths, labels, test_size=0.2, stratify=labels, random_state=SEED)
p_val, p_test, y_val, y_test = train_test_split(
    p_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)
print(f"Latih: {len(p_train)} | Validasi: {len(p_val)} | Uji: {len(p_test)}")

# ----------------------------------------------------------------------
# 3. EKSTRAKSI FITUR VGG19 (SEKALI SAJA, disimpan per bagian)
# ----------------------------------------------------------------------
augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(25 / 360, fill_mode="nearest"),
    layers.RandomTranslation(0.1, 0.1, fill_mode="nearest"),
    layers.RandomZoom(0.2, fill_mode="nearest"),
], name="augmentation")


def load_image(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, IMG_SIZE)
    return preprocess_input(img)


def extract_features(base, file_paths, augment, name):
    ds = (tf.data.Dataset.from_tensor_slices(file_paths)
          .map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
          .batch(EXTRACT_BATCH)
          .prefetch(tf.data.AUTOTUNE))
    out, done, n_batch = [], 0, 0
    for x in ds:
        if augment:
            x = augmentation(x, training=True)
        f = base(x, training=False)
        out.append(f.numpy().astype(np.float16))     # float16 menghemat RAM/disk
        done += x.shape[0]
        n_batch += 1
        if n_batch % 100 == 0 or done == len(file_paths):
            print(f"  [{name}] {done}/{len(file_paths)}", flush=True)
    return np.concatenate(out, axis=0)


# Tanda pengenal cache: kalau daftar gambar/split/ukuran berubah, cache lama tidak dipakai.
signature = hashlib.md5(
    ("\n".join(paths.tolist()) + str(labels.tolist()) + str(IMG_SIZE) + str(SEED)).encode()
).hexdigest()

os.makedirs(CACHE_DIR, exist_ok=True)
meta_path = os.path.join(CACHE_DIR, "meta.json")
cache_valid = False
if os.path.exists(meta_path):
    with open(meta_path) as f:
        cache_valid = json.load(f).get("signature") == signature
if not cache_valid:
    for fn in os.listdir(CACHE_DIR):
        if fn.endswith(".npy"):
            os.remove(os.path.join(CACHE_DIR, fn))
    with open(meta_path, "w") as f:
        json.dump({"signature": signature, "num_classes": NUM_CLASSES}, f)
    print("\nCache lama tidak cocok / belum ada, ekstraksi dimulai dari awal.")

splits = [("train_orig", p_train, False, "latih asli"),
          ("train_aug", p_train, True, "latih augmentasi"),
          ("val", p_val, False, "validasi"),
          ("test", p_test, False, "uji")]

base = None
for key, plist, aug, label in splits:
    fpath = os.path.join(CACHE_DIR, f"{key}.npy")
    if os.path.exists(fpath):
        print(f"Cache '{key}' ditemukan, dilewati.")
        continue
    if base is None:
        print("\nMengekstrak fitur VGG19 (sekali saja)...")
        base = VGG19(include_top=False, weights="imagenet", input_shape=IMG_SIZE + (3,))
        base.trainable = False
    arr = extract_features(base, plist, aug, label)
    np.save(fpath, arr)                 # simpan tiap bagian, aman kalau terputus
    del arr                             # lepas dari RAM
if base is not None:
    del base
    tf.keras.backend.clear_session()

# Fitur latih dibaca langsung dari disk (memmap) per batch, TIDAK digabung di RAM.
# Ini mencegah "Killed" (RAM habis) di WSL.
X_orig = np.load(os.path.join(CACHE_DIR, "train_orig.npy"), mmap_mode="r")
X_aug = np.load(os.path.join(CACHE_DIR, "train_aug.npy"), mmap_mode="r")
X_val = np.load(os.path.join(CACHE_DIR, "val.npy"))      # kecil (±130 MB)
X_test = np.load(os.path.join(CACHE_DIR, "test.npy"))    # kecil (±130 MB)
N_ORIG = len(X_orig)
N_TRAIN = N_ORIG + len(X_aug)
FEAT_SHAPE = tuple(X_orig.shape[1:])
y_train_all = np.concatenate([y_train, y_train]).astype("int32")
STEPS_PER_EPOCH = int(np.ceil(N_TRAIN / BATCH_SIZE))
print("Bentuk fitur:", FEAT_SHAPE, "| Data latih (setelah augmentasi):", N_TRAIN)


def train_batches():
    order = np.random.permutation(N_TRAIN)
    for s in range(0, N_TRAIN, BATCH_SIZE):
        idx = np.sort(order[s:s + BATCH_SIZE])
        from_orig = idx < N_ORIG
        xb = np.empty((len(idx),) + FEAT_SHAPE, dtype=np.float16)
        if from_orig.any():
            xb[from_orig] = X_orig[idx[from_orig]]
        if (~from_orig).any():
            xb[~from_orig] = X_aug[idx[~from_orig] - N_ORIG]
        yield xb, y_train_all[idx]


def make_train_ds():
    spec = (tf.TensorSpec((None,) + FEAT_SHAPE, tf.float16),
            tf.TensorSpec((None,), tf.int32))
    ds = tf.data.Dataset.from_generator(train_batches, output_signature=spec)
    ds = ds.apply(tf.data.experimental.assert_cardinality(STEPS_PER_EPOCH))
    return ds.prefetch(2)


# ----------------------------------------------------------------------
# 4. KOMPONEN VIT
# ----------------------------------------------------------------------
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
    x = layers.Rescaling(1.0)(inputs)                       # float16 -> float32
    # Fitur VGG19 skalanya besar (bisa ratusan); normalisasi per posisi supaya latihan stabil.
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

    model = models.Model(inputs, outputs, name=mode)
    model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE, clipnorm=1.0),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


# ----------------------------------------------------------------------
# 5. LATIH + EVALUASI UNTUK SETIAP MODE
# ----------------------------------------------------------------------
def run(mode):
    print(f"\n{'=' * 60}\nMODE: {mode}\n{'=' * 60}")
    out_dir = f"hasil_fast_{mode}"
    os.makedirs(out_dir, exist_ok=True)

    model = build_head(mode)
    model.summary()

    best_path = os.path.join(out_dir, "best.weights.h5")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            best_path, monitor="val_accuracy", save_best_only=True, save_weights_only=True),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1),
    ]
    history = model.fit(make_train_ds(), validation_data=(X_val, y_val),
                        epochs=EPOCHS, callbacks=callbacks)

    # Kurva training
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, key, title in zip(ax, ["accuracy", "loss"], ["Accuracy", "Loss"]):
        a.plot(history.history[key], label="Train")
        a.plot(history.history["val_" + key], label="Validation")
        a.set_title(f"{title} - {mode}")
        a.set_xlabel("Epoch")
        a.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "kurva_training.png"), dpi=150)
    plt.close()

    # Evaluasi data uji dengan bobot terbaik
    model.load_weights(best_path)
    y_pred = np.argmax(model.predict(X_test, batch_size=64, verbose=0), axis=1)
    test_acc = float(np.mean(y_pred == y_test))
    test_loss = float(model.evaluate(X_test, y_test, batch_size=64, verbose=0)[0])
    report = classification_report(
        y_test, y_pred, labels=list(range(NUM_CLASSES)),
        target_names=class_names, digits=4, zero_division=0)
    print(f"\nTest accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f}")
    print(report)
    with open(os.path.join(out_dir, "laporan_klasifikasi.txt"), "w", encoding="utf-8") as f:
        f.write(f"Mode: {mode}\nTest accuracy: {test_acc:.4f}\nTest loss: {test_loss:.4f}\n\n{report}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion matrix - {mode}")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150)
    plt.close()

    best_val = max(history.history["val_accuracy"])
    return test_acc, test_loss, best_val


results = {}
for m in ["tlmvit", "baseline"]:
    results[m] = run(m)
    tf.keras.backend.clear_session()

summary_lines = ["PERBANDINGAN AKHIR",
                 f"{'Model':<24}{'Val acc terbaik':>16}{'Test acc':>12}{'Test loss':>12}"]
names = {"tlmvit": "VGG19 + ViT (TLMViT)", "baseline": "VGG19 saja (baseline)"}
for m, (ta, tl, bv) in results.items():
    summary_lines.append(f"{names[m]:<24}{bv:>16.4f}{ta:>12.4f}{tl:>12.4f}")
summary = "\n".join(summary_lines)

print("\n" + "=" * 60)
print(summary)
print("=" * 60)
with open("perbandingan_akhir.txt", "w", encoding="utf-8") as f:
    f.write(summary + "\n")
print("\nSelesai. Lihat folder hasil_fast_tlmvit, hasil_fast_baseline, dan perbandingan_akhir.txt")