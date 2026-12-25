"""Aplikasi pengenal aksara Jawa: upload gambar (Flask) + demo CLI."""
import io
import sys
from pathlib import Path
from flask import Flask, jsonify, request
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent / "src"))
from predict_canvas import predict_array, load_model, ROOT

app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/predict")
def predict():
    if "file" not in request.files:
        return jsonify({"error": "unggah gambar dengan field 'file'"}), 400
    try:
        img = Image.open(io.BytesIO(request.files["file"].read()))
    except Exception:
        return jsonify({"error": "file gambar tidak valid"}), 400
    return jsonify(predict_array(img))


if __name__ == "__main__":
    model, classes = load_model()
    root = ROOT / "dataset/aksara_classes"
    for cls in ["ka", "da", "ta", "sa"]:
        p = sorted((root / cls).glob("*.png"))[2]
        r = predict_array(p, model, classes)
        print(f"aktual={cls:3s} -> prediksi={r['prediksi']:3s} ({r['confidence']:.3f})")
    print("Jalankan server: flask --app app run --port 5000")
