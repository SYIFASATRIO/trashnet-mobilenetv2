import os
import json
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf

DATASET = Path(os.environ.get(
    "TRASHNET_DIR",
    str(Path.home() / "Downloads/dataset mesin learning/Garbage classification/Garbage classification"),
))
MODEL_PATH = Path("models/mobilenetv2_trashnet.keras")
CLASSES_PATH = Path("models/classes.json")

classes = json.loads(CLASSES_PATH.read_text())
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
_, H, W, _ = model.input_shape
print("classes:", classes)
print("input  :", model.input_shape, "| output:", model.output_shape)

# Kontrak model (sama dengan app.py baris 32): RGB 0-255, 128x128.
# Rescaling MobileNetV2 ada DI DALAM model -> jangan normalisasi di luar.
def to_array(path):
    img = Image.open(path).convert("RGB").resize((W, H), Image.BILINEAR)
    return np.asarray(img, dtype="float32")

def predict(paths, bs=32):
    out = []
    for i in range(0, len(paths), bs):
        batch = np.stack([to_array(p) for p in paths[i:i + bs]])
        out.append(model(batch, training=False).numpy())
    return np.concatenate(out)

# Gerbang sanity check: probe harus glass, kalau tidak, hentikan
probe = DATASET / "glass" / "glass2.jpg"
pp = predict([probe])[0]
k = int(pp.argmax())
print(f"probe: {classes[k]} p={pp[k]:.3f}")
assert classes[k] == "glass", "pipeline salah, jangan lanjut"

exts = {".jpg", ".jpeg", ".png"}
paths, y_true = [], []
for i, c in enumerate(classes):
    files = sorted(p for p in (DATASET / c).iterdir() if p.suffix.lower() in exts)
    paths += files
    y_true += [i] * len(files)
y_true = np.array(y_true)

print(f"\nmemprediksi {len(paths)} citra ...")
proba = predict(paths)
y_pred = proba.argmax(axis=1)

n = len(classes)
C = np.zeros((n, n), dtype=int)
for t, p in zip(y_true, y_pred):
    C[t, p] += 1

acc = float((y_pred == y_true).mean())
print(f"\nAkurasi ({len(paths)} citra): {acc:.4f}")
print("\nCM (baris=true, kolom=prediksi):")
print("           " + " ".join(f"{c[:8]:>8s}" for c in classes))
for i, c in enumerate(classes):
    row = " ".join(f"{C[i, j]:8d}" for j in range(n))
    rec = C[i, i] / C[i].sum() if C[i].sum() else 0.0
    print(f"{c[:10]:10s} {row}  R={rec:.2f}")

print("\nPer kelas:")
f1s = []
for i, c in enumerate(classes):
    tp = C[i, i]
    fn = C[i].sum() - tp
    fp = C[:, i].sum() - tp
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    f1s.append(f1)
    print(f"  {c:10s} n={C[i].sum():4d} P={prec:.3f} R={rec:.3f} F1={f1:.3f}")
print(f"\nmacro-F1 = {np.mean(f1s):.4f}")

np.save("confusion_matrix.npy", C)
np.savetxt("confusion_matrix.csv", C, fmt="%d", delimiter=",")
print("files: confusion_matrix.npy, confusion_matrix.csv")
