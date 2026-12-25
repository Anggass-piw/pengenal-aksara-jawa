"""Preprocessing citra aksara Jawa: crop bounding box, resize 32x32, normalisasi."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
IMG_SIZE = 32
CLASSES = ["ba", "ca", "da", "dha", "ga", "ha", "ja", "ka", "la", "ma", "na", "nga", "nya", "pa", "ra", "sa", "ta", "tha", "wa", "ya"]


def preprocess_image(img, size=IMG_SIZE):
    """Terima PIL.Image / ndarray / path. Mengembalikan array float32 (size, size) 0..1 (tinta = 1)."""
    if isinstance(img, (str, Path)):
        img = Image.open(img)
    if isinstance(img, np.ndarray):
        img = Image.fromarray((img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8))
    img = img.convert("L")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    ink = 1.0 - arr  # background putih -> tinta bernilai tinggi
    ys, xs = np.where(ink > 0.35)
    if len(xs) > 0:
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        ink = ink[y0:y1, x0:x1]
    h, w = ink.shape
    side = max(h, w)
    pad = np.zeros((side, side), dtype=np.float32)
    pad[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = ink
    # tambahkan margin 10% agar tidak terlalu mepet
    m = max(1, int(side * 0.1))
    pad = np.pad(pad, ((m, m), (m, m)))
    out = np.asarray(Image.fromarray((pad * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    return out


def load_dataset(data_dir=ROOT / "dataset/aksara_classes", size=IMG_SIZE):
    root = Path(data_dir)
    classes = sorted([d.name for d in root.iterdir() if d.is_dir()])
    X, y = [], []
    for ci, cls in enumerate(classes):
        for p in sorted((root / cls).glob("*.png")):
            X.append(preprocess_image(p, size)); y.append(ci)
    return np.stack(X)[:, None, :, :], np.array(y, dtype=np.int64), classes


if __name__ == "__main__":
    X, y, classes = load_dataset()
    print("dataset:", X.shape, "| kelas:", len(classes), classes)
