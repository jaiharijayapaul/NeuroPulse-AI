"""PyTorch LSTM Volatility Sequence Modeler (10-day rolling OHLCV + FinBERT windows)."""

from __future__ import annotations

from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    LSTM_FEATURE_COLUMNS,
    LSTM_MODEL_PATH,
    LSTM_SEQ_LEN,
    LSTM_SIGNALS_PATH,
    RANDOM_STATE,
    SEQ_SCALER_PATH,
    get_engine,
    get_logger,
)

logger = get_logger(__name__)


class VolatilityLSTM(nn.Module):
    """2-layer PyTorch LSTM network predicting next-day volatility spike logits."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = self.norm(out[:, -1, :])
        return self.head(last_hidden).squeeze(-1)


class LSTMVolatilityScorer:
    """Inference wrapper loading saved LSTM weights and sequence scaler."""

    def __init__(
        self,
        model: VolatilityLSTM,
        scaler: StandardScaler,
        seq_len: int,
        feature_cols: List[str],
        device: torch.device,
    ) -> None:
        self.model = model
        self.scaler = scaler
        self.seq_len = seq_len
        self.feature_cols = feature_cols
        self.device = device
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def load_from_artifacts(cls) -> "LSTMVolatilityScorer":
        """Load lstm_vol.pt and seq_scaler.pkl from data/processed/."""
        if not (LSTM_MODEL_PATH.exists() and SEQ_SCALER_PATH.exists()):
            raise FileNotFoundError(
                "LSTM artifacts not found in data/processed/. Run src/run_pipeline.py first."
            )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(LSTM_MODEL_PATH, map_location=device, weights_only=True)
        scaler: StandardScaler = joblib.load(SEQ_SCALER_PATH)
        model = VolatilityLSTM(
            input_size=int(checkpoint["input_size"]),
            hidden_size=int(checkpoint["hidden_size"]),
            num_layers=int(checkpoint["num_layers"]),
            dropout=float(checkpoint.get("dropout", 0.2)),
        )
        model.load_state_dict(checkpoint["state_dict"])
        return cls(
            model=model,
            scaler=scaler,
            seq_len=int(checkpoint["seq_len"]),
            feature_cols=list(checkpoint["feature_cols"]),
            device=device,
        )

    def score_sequences(self, seq_array: np.ndarray, batch_size: int = 512) -> np.ndarray:
        """Score a 3D numpy array (N, seq_len, n_features) into probabilities [0, 1]."""
        if seq_array.ndim != 3 or seq_array.shape[0] == 0:
            return np.array([], dtype=float)
        n_samples, seq_len, n_features = seq_array.shape
        scaled = self.scaler.transform(seq_array.reshape(-1, n_features)).reshape(
            n_samples, seq_len, n_features
        )
        probs: List[float] = []
        with torch.no_grad():
            for start in range(0, n_samples, batch_size):
                batch_tensor = torch.tensor(
                    scaled[start : start + batch_size], dtype=torch.float32, device=self.device
                )
                logits = self.model(batch_tensor)
                batch_probs = torch.sigmoid(logits).cpu().numpy().tolist()
                probs.extend(batch_probs)
        return np.asarray(probs, dtype=float)

    def score_single_dataframe(self, history_df: pd.DataFrame) -> float:
        """Build a padded/truncated seq_len window from DataFrame and return signal."""
        df = history_df[self.feature_cols].astype(float).fillna(0.0)
        if len(df) >= self.seq_len:
            window = df.iloc[-self.seq_len :].to_numpy(dtype=np.float32)
        else:
            pad_rows = np.repeat(df.iloc[[0]].to_numpy(dtype=np.float32), self.seq_len - len(df), axis=0)
            window = np.vstack([pad_rows, df.to_numpy(dtype=np.float32)])
        prob = self.score_sequences(window[np.newaxis, :, :])[0]
        return float(np.clip(prob, 0.0, 1.0))


def _build_sequences(
    df: pd.DataFrame, seq_len: int = LSTM_SEQ_LEN
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Construct sliding 10-day windows per ticker preserving chronological integrity."""
    df = df.sort_values(["ticker", "trade_date"]).reset_index(drop=True)
    sequences: List[np.ndarray] = []
    targets: List[float] = []
    meta_rows: List[dict] = []

    for ticker, grp in df.groupby("ticker", sort=False):
        grp = grp.sort_values("trade_date").reset_index(drop=True)
        feat_vals = grp[LSTM_FEATURE_COLUMNS].astype(float).fillna(0.0).to_numpy(dtype=np.float32)
        y_vals = grp["is_volatility_spike"].to_numpy()
        dates = grp["trade_date"].tolist()

        if len(grp) < seq_len:
            continue

        for end_idx in range(seq_len - 1, len(grp)):
            start_idx = end_idx - seq_len + 1
            sequences.append(feat_vals[start_idx : end_idx + 1])
            y_val = y_vals[end_idx]
            targets.append(float(y_val) if pd.notna(y_val) else np.nan)
            meta_rows.append({"ticker": ticker, "trade_date": dates[end_idx]})

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        pd.DataFrame(meta_rows),
    )


def run_lstm_pipeline(epochs: int = 16, batch_size: int = 256) -> pd.DataFrame:
    """Train PyTorch VolatilityLSTM on vw_market_feature_mart and save signals."""
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    engine = get_engine(include_db=True)
    try:
        cols_sql = ", ".join(["ticker", "trade_date", "is_volatility_spike"] + LSTM_FEATURE_COLUMNS)
        mart_df = pd.read_sql(
            text(f"SELECT {cols_sql} FROM vw_market_feature_mart ORDER BY ticker, trade_date"),
            engine,
        )
    finally:
        engine.dispose()

    if mart_df.empty:
        raise ValueError("vw_market_feature_mart returned no rows. Run ingestion and NLP first.")

    mart_df["trade_date"] = pd.to_datetime(mart_df["trade_date"]).dt.strftime("%Y-%m-%d")
    X_all, y_all, meta_df = _build_sequences(mart_df, seq_len=LSTM_SEQ_LEN)
    if len(X_all) == 0:
        raise ValueError("Insufficient historical days per ticker to construct 10-day LSTM windows.")

    valid_mask = ~np.isnan(y_all)
    X_sup = X_all[valid_mask]
    y_sup = y_all[valid_mask]
    meta_sup = meta_df.loc[valid_mask].reset_index(drop=True)

    # Chronological 80/20 split by date across all tickers
    sorted_dates = sorted(meta_sup["trade_date"].unique())
    split_idx = max(1, int(len(sorted_dates) * 0.80))
    cutoff_date = sorted_dates[split_idx - 1]
    train_mask = (meta_sup["trade_date"] <= cutoff_date).to_numpy()
    val_mask = ~train_mask

    X_train_raw, y_train = X_sup[train_mask], y_sup[train_mask]
    X_val_raw, y_val = X_sup[val_mask], y_sup[val_mask]

    n_features = X_train_raw.shape[-1]
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw.reshape(-1, n_features)).reshape(X_train_raw.shape)
    X_val = scaler.transform(X_val_raw.reshape(-1, n_features)).reshape(X_val_raw.shape)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pos_count = max(1.0, float((y_train == 1).sum()))
    neg_count = max(1.0, float((y_train == 0).sum()))
    pos_weight = torch.tensor([min(neg_count / pos_count, 5.0)], dtype=torch.float32, device=device)

    model = VolatilityLSTM(input_size=n_features, hidden_size=64, num_layers=2, dropout=0.2).to(
        device
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)

    best_val_loss = float("inf")
    best_state = None

    logger.info(
        "Training PyTorch VolatilityLSTM on %d train / %d val sequences (device=%s).",
        len(X_train),
        len(X_val),
        device,
    )
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss_sum += loss.item() * len(bx)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())

        scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 4 == 0 or epoch == 1 or epoch == epochs:
            logger.info(
                "LSTM Epoch %02d/%02d | train_loss=%.4f | val_loss=%.4f",
                epoch,
                epochs,
                train_loss_sum / max(1, len(X_train)),
                val_loss,
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    # Save checkpoint & scaler
    joblib.dump(scaler, SEQ_SCALER_PATH)
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "input_size": n_features,
            "hidden_size": 64,
            "num_layers": 2,
            "dropout": 0.2,
            "seq_len": LSTM_SEQ_LEN,
            "feature_cols": LSTM_FEATURE_COLUMNS,
        },
        LSTM_MODEL_PATH,
    )
    logger.info("Saved LSTM weights to %s and scaler to %s", LSTM_MODEL_PATH, SEQ_SCALER_PATH)

    scorer = LSTMVolatilityScorer(
        model=model,
        scaler=scaler,
        seq_len=LSTM_SEQ_LEN,
        feature_cols=LSTM_FEATURE_COLUMNS,
        device=device,
    )
    signals = scorer.score_sequences(X_all)
    signals_df = meta_df.copy()
    signals_df["lstm_volatility_signal"] = np.round(signals, 6)
    signals_df.to_csv(LSTM_SIGNALS_PATH, index=False)
    logger.info("Saved %d LSTM sequence signals to %s", len(signals_df), LSTM_SIGNALS_PATH)
    return signals_df


if __name__ == "__main__":
    out = run_lstm_pipeline()
    logger.info("LSTM pipeline finished. Signal stats:\n%s", out["lstm_volatility_signal"].describe())
