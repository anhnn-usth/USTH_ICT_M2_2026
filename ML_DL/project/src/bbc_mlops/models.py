"""Classical ML and PyTorch BiLSTM model definitions and training routines."""

from __future__ import annotations

import copy
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from torch.utils.data import DataLoader, TensorDataset


def build_logreg(model_cfg: DictConfig, seed: int) -> LogisticRegression:
    """Create a Logistic Regression classifier configured solely from Hydra."""
    return LogisticRegression(
        C=float(model_cfg.C),
        max_iter=int(model_cfg.max_iter),
        solver=str(model_cfg.solver),
        class_weight=model_cfg.class_weight,
        random_state=seed,
    )


def build_naive_bayes(model_cfg: DictConfig) -> MultinomialNB:
    """Create a Multinomial Naive Bayes classifier configured solely from Hydra."""
    return MultinomialNB(
        alpha=float(model_cfg.alpha),
        fit_prior=bool(model_cfg.fit_prior),
    )


class WordVocab:
    """Simple deterministic word-to-index vocabulary fitted strictly on training documents."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"

    def __init__(self, max_size: int = 15000) -> None:
        self.max_size = max_size
        self.token_to_id: dict[str, int] = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}

    def fit(self, texts: list[str]) -> WordVocab:
        """Build vocabulary from training texts ordered by descending frequency (ties alphabetical)."""
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(str(text).split())
        # Deterministic ordering: highest frequency first, then alphabetical
        ranked = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
        limit = max(0, self.max_size - 2)
        for token, _ in ranked[:limit]:
            self.token_to_id[token] = len(self.token_to_id)
        return self

    def encode_one(self, text: str, max_len: int) -> list[int]:
        """Encode a single whitespace-tokenized string into a padded/truncated integer sequence."""
        unk = self.token_to_id[self.UNK_TOKEN]
        ids = [self.token_to_id.get(tok, unk) for tok in str(text).split()[:max_len]]
        if len(ids) < max_len:
            ids.extend([0] * (max_len - len(ids)))
        return ids

    def encode_batch(self, texts: list[str], max_len: int) -> np.ndarray:
        """Encode a batch of texts into a (N, max_len) int64 array."""
        return np.asarray([self.encode_one(t, max_len) for t in texts], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.token_to_id)

    def to_dict(self) -> dict[str, Any]:
        return {"max_size": self.max_size, "token_to_id": self.token_to_id}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> WordVocab:
        vocab = cls(max_size=int(payload["max_size"]))
        vocab.token_to_id = {str(k): int(v) for k, v in payload["token_to_id"].items()}
        return vocab


class BiLSTMClassifier(nn.Module):
    """1-layer (or configurable) BiLSTM document classifier with mask-aware mean+max pooling."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 1,
        bidirectional: bool = True,
        spatial_dropout: float = 0.3,
        dropout: float = 0.4,
        dense_dim: int = 64,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.spatial_dropout = nn.Dropout1d(p=spatial_dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        lstm_out_dim = hidden_dim * (2 if bidirectional else 1)
        # Concatenate mask-aware mean pooling and max pooling over non-padded positions
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(lstm_out_dim * 2, dense_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(dense_dim, num_classes),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = (input_ids != 0).unsqueeze(-1)  # (B, T, 1)
        emb = self.embedding(input_ids)  # (B, T, E)
        # SpatialDropout1D drops entire embedding channels across the sequence
        emb = self.spatial_dropout(emb.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(emb)  # (B, T, H*dirs)

        mask_f = mask.float()
        lengths = mask_f.sum(dim=1).clamp(min=1.0)
        mean_pool = (out * mask_f).sum(dim=1) / lengths

        masked_out = out.masked_fill(~mask, -1e9)
        max_pool = masked_out.max(dim=1).values
        # Guard against all-pad edge cases
        has_tokens = (mask.sum(dim=1) > 0).float()
        max_pool = max_pool * has_tokens

        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        return self.head(pooled)


@dataclass
class LSTMTrainResult:
    """Outputs of a PyTorch BiLSTM training run."""

    model: BiLSTMClassifier
    vocab: WordVocab
    arch_config: dict[str, Any]
    history: dict[str, list[float]]
    best_epoch: int
    best_val_acc: float
    best_val_loss: float
    y_pred: np.ndarray
    y_proba: np.ndarray
    device_used: str
    train_seconds: float


def train_lstm_classifier(
    train_texts: list[str],
    y_train: np.ndarray,
    test_texts: list[str],
    num_classes: int,
    model_cfg: DictConfig,
    seed: int,
) -> LSTMTrainResult:
    """Train a BiLSTM with an internal stratified validation split (no test-set leakage)."""
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Hold out internal validation split from train_texts ONLY (fixes leakage in legacy Main_DL.py)
    idx_all = np.arange(len(train_texts))
    tr_idx, val_idx = train_test_split(
        idx_all,
        test_size=float(model_cfg.val_split),
        random_state=seed,
        stratify=y_train,
    )
    tr_texts = [train_texts[i] for i in tr_idx]
    val_texts = [train_texts[i] for i in val_idx]
    y_tr = y_train[tr_idx]
    y_val = y_train[val_idx]

    # Fit vocabulary strictly on internal training texts (no val/test vocab leakage)
    vocab = WordVocab(max_size=int(model_cfg.vocab_size)).fit(tr_texts)
    max_len = int(model_cfg.max_text_len)
    X_tr = vocab.encode_batch(tr_texts, max_len)
    X_val = vocab.encode_batch(val_texts, max_len)
    X_te = vocab.encode_batch(test_texts, max_len)

    gen = torch.Generator()
    gen.manual_seed(seed)

    batch_size = int(model_cfg.batch_size)
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=batch_size,
        shuffle=False,
    )
    te_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_te)),
        batch_size=batch_size,
        shuffle=False,
    )

    arch_config: dict[str, Any] = {
        "vocab_size": len(vocab),
        "embed_dim": int(model_cfg.embed_dim),
        "hidden_dim": int(model_cfg.hidden_dim),
        "num_classes": int(num_classes),
        "num_layers": int(model_cfg.num_layers),
        "bidirectional": bool(model_cfg.bidirectional),
        "spatial_dropout": float(model_cfg.spatial_dropout),
        "dropout": float(model_cfg.dropout),
        "dense_dim": int(model_cfg.dense_dim),
        "max_text_len": max_len,
    }
    model = BiLSTMClassifier(
        vocab_size=arch_config["vocab_size"],
        embed_dim=arch_config["embed_dim"],
        hidden_dim=arch_config["hidden_dim"],
        num_classes=arch_config["num_classes"],
        num_layers=arch_config["num_layers"],
        bidirectional=arch_config["bidirectional"],
        spatial_dropout=arch_config["spatial_dropout"],
        dropout=arch_config["dropout"],
        dense_dim=arch_config["dense_dim"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(model_cfg.learning_rate),
        weight_decay=float(model_cfg.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(model_cfg.lr_factor),
        patience=int(model_cfg.lr_patience),
    )

    epochs = int(model_cfg.epochs)
    patience = int(model_cfg.patience)
    grad_clip = float(model_cfg.grad_clip)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_macro_f1": [],
    }
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        tr_preds: list[int] = []
        tr_targets: list[int] = []

        for batch_x, batch_y in tr_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            running_loss += float(loss.item()) * len(batch_y)
            tr_preds.extend(logits.argmax(dim=-1).cpu().tolist())
            tr_targets.extend(batch_y.cpu().tolist())

        train_loss = running_loss / len(tr_targets)
        train_acc = float(accuracy_score(tr_targets, tr_preds))

        model.eval()
        val_running_loss = 0.0
        val_preds: list[int] = []
        val_targets: list[int] = []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                val_running_loss += float(loss.item()) * len(batch_y)
                val_preds.extend(logits.argmax(dim=-1).cpu().tolist())
                val_targets.extend(batch_y.cpu().tolist())

        val_loss = val_running_loss / len(val_targets)
        val_acc = float(accuracy_score(val_targets, val_preds))
        val_f1 = float(f1_score(val_targets, val_preds, average="macro"))

        history["train_loss"].append(round(train_loss, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["train_acc"].append(round(train_acc, 5))
        history["val_acc"].append(round(val_acc, 5))
        history["val_macro_f1"].append(round(val_f1, 5))

        scheduler.step(val_loss)

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    # Single final evaluation pass on the held-out test set
    proba_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for (batch_x,) in te_loader:
            batch_x = batch_x.to(device)
            logits = model(batch_x)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            proba_chunks.append(probs)

    y_proba = np.vstack(proba_chunks)
    y_pred = y_proba.argmax(axis=1)
    train_seconds = time.perf_counter() - t0

    return LSTMTrainResult(
        model=model.cpu(),
        vocab=vocab,
        arch_config=arch_config,
        history=history,
        best_epoch=best_epoch,
        best_val_acc=best_val_acc,
        best_val_loss=best_val_loss,
        y_pred=y_pred,
        y_proba=y_proba,
        device_used=str(device),
        train_seconds=train_seconds,
    )
