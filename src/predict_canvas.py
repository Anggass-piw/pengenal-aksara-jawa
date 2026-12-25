"""Prediksi aksara Jawa dari citra (file PNG / array kanvas)."""
from pathlib import Path
import numpy as np
import torch
from preprocess_img import ROOT, preprocess_image, load_dataset
from train_cnn import AksaraCNN

_MODEL = None
_CLASSES = None


def load_model(path=ROOT / "models/aksara_cnn.pt"):
    global _MODEL, _CLASSES
    if _MODEL is None:
        ckpt = torch.load(path, weights_only=False)
        _CLASSES = ckpt["classes"]
        _MODEL = AksaraCNN(len(_CLASSES)); _MODEL.load_state_dict(ckpt["state_dict"]); _MODEL.eval()
    return _MODEL, _CLASSES


def predict_array(img, model=None, classes=None):
    model, classes = (model, classes) if model is not None else load_model()
    arr = preprocess_image(img)[None, None, :, :].astype(np.float32)
    with torch.no_grad():
        prob = torch.softmax(model(torch.tensor(arr)), dim=1)[0].numpy()
    top = prob.argsort()[::-1][:3]
    return {"prediksi": classes[int(top[0])], "confidence": round(float(prob[top[0]]), 4),
            "top3": [{"aksara": classes[int(i)], "prob": round(float(prob[i]), 4)} for i in top]}


if __name__ == "__main__":
    model, classes = load_model()
    root = ROOT / "dataset/aksara_classes"
    files = []
    for cls in ["ha", "na", "ca", "ra"]:
        files.append((cls, sorted((root / cls).glob("*.png"))[0]))
    for true_cls, path in files:
        r = predict_array(path, model, classes)
        print(f"aktual={true_cls:4s} prediksi={r['prediksi']:4s} conf={r['confidence']:.3f} | {path.name}")
