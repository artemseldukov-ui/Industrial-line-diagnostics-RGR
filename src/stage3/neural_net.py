"""Создание MLP и обучение. Все эксперименты выполняются на CPU."""
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score

from ..config import SEED

BATCH_SIZE = 128
LEARNING_RATE = 0.001
MAX_EPOCHS = 80
PATIENCE = 12

# Один эксперимент меняет глубину, другой — наличие Dropout.
ARCHITECTURES = {
    "MLP 32": ([32], 0.0),
    "MLP 64-32": ([64, 32], 0.0),
    "MLP 64-32 Dropout": ([64, 32], 0.2),
}


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)


def build_model(input_dim, hidden_sizes, dropout):
    layers = []
    previous_size = input_dim

    for size in hidden_sizes:
        layers.append(nn.Linear(previous_size, size))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        previous_size = size

    # Один выходной нейрон: логит положительного класса.
    layers.append(nn.Linear(previous_size, 1))
    return nn.Sequential(*layers)


def make_loader(X, y):
    dataset = TensorDataset(X, y)
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator)


def make_loss(y):
    # Вес редкого класса = количество нормальных записей / количество отказов.
    positives = int(y.sum().item())
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("В обучающей части должны присутствовать оба класса.")
    weight = torch.tensor([negatives / positives], dtype=torch.float32)
    return nn.BCEWithLogitsLoss(pos_weight=weight)


def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0.0

    for X_batch, y_batch in loader:
        optimizer.zero_grad()
        logits = model(X_batch).squeeze(1)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y_batch)

    return total_loss / len(loader.dataset)


def predict_probabilities(model, X):
    model.eval()
    with torch.no_grad():
        logits = model(X).squeeze(1)
        return torch.sigmoid(logits).numpy()


def compare_architectures(X_train, y_train, X_val, y_val):
    experiments = []
    history = []

    for name, (hidden, dropout) in ARCHITECTURES.items():
        set_seed()
        model = build_model(X_train.shape[1], hidden, dropout)
        criterion = make_loss(y_train)
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        loader = make_loader(X_train, y_train)

        best_ap = -1.0
        best_epoch = 0

        print(f"\nАрхитектура: {name}", flush=True)

        for epoch in range(1, MAX_EPOCHS + 1):
            train_loss = train_epoch(model, loader, criterion, optimizer)

            model.eval()
            with torch.no_grad():
                val_logits = model(X_val).squeeze(1)
                val_loss = criterion(val_logits, y_val).item()

            train_ap = average_precision_score(
                y_train.numpy(), predict_probabilities(model, X_train)
            )
            val_ap = average_precision_score(
                y_val.numpy(), predict_probabilities(model, X_val)
            )

            history.append({
                "architecture": name,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_ap": train_ap,
                "val_ap": val_ap,
            })

            if val_ap > best_ap:
                best_ap = float(val_ap)
                best_epoch = epoch

            if epoch == 1 or epoch % 10 == 0:
                print(f"Эпоха {epoch:2d}: loss={train_loss:.4f}, val AP={val_ap:.4f}")

            # Останавливаемся, когда качество на валидации перестало улучшаться.
            if epoch - best_epoch >= PATIENCE:
                print(f"Early stopping: эпоха {epoch}")
                break

        experiments.append({
            "architecture": name,
            "hidden_sizes": str(hidden),
            "dropout": dropout,
            "parameters": sum(p.numel() for p in model.parameters()),
            "best_val_ap": best_ap,
            "best_epoch": best_epoch,
            "epochs_run": epoch,
        })

    results = pd.DataFrame(experiments)
    best = results.loc[results["best_val_ap"].idxmax()]
    return best, results, pd.DataFrame(history)


def fit_final(X, y, architecture, epochs):
    # После выбора архитектуры обучаем её заново на всех обучающих данных.
    set_seed()
    hidden, dropout = ARCHITECTURES[architecture]
    model = build_model(X.shape[1], hidden, dropout)
    criterion = make_loss(y)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loader = make_loader(X, y)

    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, loader, criterion, optimizer)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"Финальное обучение, эпоха {epoch}/{epochs}: loss={loss:.4f}")

    model.eval()
    return model
