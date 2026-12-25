"""Latih CNN pengenal aksara Jawa dari citra 32x32."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from preprocess_img import load_dataset

ROOT = Path(__file__).resolve().parents[1]


class AksaraCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(2),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(64 * 4, 96), nn.ReLU(), nn.Dropout(0.2), nn.Linear(96, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def train(epochs=15, seed=42, lr=1e-3, test_size=0.2):
    torch.manual_seed(seed); np.random.seed(seed)
    X, y, classes = load_dataset()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    model = AksaraCNN(len(classes))
    opt = torch.optim.Adam(model.parameters(), lr=lr); loss_fn = nn.CrossEntropyLoss()
    Xtr_t = torch.tensor(Xtr); ytr_t = torch.tensor(ytr); Xte_t = torch.tensor(Xte); yte_t = torch.tensor(yte)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), 32):
            idx = perm[i:i + 32]
            opt.zero_grad(); loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx]); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        acc_tr = float((model(Xtr_t).argmax(1) == ytr_t).float().mean())
        logits = model(Xte_t); acc_te = float((logits.argmax(1) == yte_t).float().mean())
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": classes}, ROOT / "models/aksara_cnn.pt")
    metrics = {"accuracy_train": round(acc_tr, 4), "accuracy_test": round(acc_te, 4), "n_train": int(len(Xtr)),
               "n_test": int(len(Xte)), "n_classes": len(classes), "epochs": epochs}
    (ROOT / "models/metrics.json").write_text(json.dumps(metrics, indent=2))
    return model, classes, metrics


if __name__ == "__main__":
    _, classes, m = train()
    print("metrik CNN:", m)
