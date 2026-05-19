"""
src/models.py
Four ML models: Random Forest, SVM, Isolation Forest, Neural Network (PyTorch).
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


# ── 1. Random Forest ────────────────────────────────────────────
def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=20,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


# ── 2. Support Vector Machine ───────────────────────────────────
def train_svm(X_train, y_train):
    model = SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        probability=True,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


# ── 3. Isolation Forest (anomaly detection — unsupervised) ──────
def train_isolation_forest(X_train, contamination=0.25):
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train)
    return model


def isolation_forest_predict(model, X):
    """Convert IsolationForest output (-1/1) to binary: 1=anomaly, 0=normal"""
    raw = model.predict(X)
    return np.where(raw == -1, 1, 0)   # -1 → anomaly(1), 1 → normal(0)


# ── 4. Neural Network (PyTorch) ─────────────────────────────────
class AttackClassifierNN(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def train_neural_network(X_train, y_train, num_classes, epochs=40, lr=1e-3):
    device = torch.device("cpu")
    X_t = torch.FloatTensor(X_train).to(device)
    y_t = torch.LongTensor(y_train).to(device)

    model = AttackClassifierNN(X_train.shape[1], num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

    model.train()
    losses = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        out  = model(X_t)
        loss = criterion(out, y_t)
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
        if (epoch + 1) % 10 == 0:
            print(f"      Epoch [{epoch+1:2d}/{epochs}]  Loss: {loss.item():.4f}")

    return model, losses


def nn_predict(model, X):
    model.eval()
    with torch.no_grad():
        X_t  = torch.FloatTensor(X)
        logits = model(X_t)
        preds  = torch.argmax(logits, dim=1).numpy()
    return preds
