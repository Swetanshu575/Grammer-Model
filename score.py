"""Predict a 0-5 spoken-grammar score from audio.

    python score.py --data dataset                  # cross-validate
    python score.py --data dataset --submit out.csv # also predict the test set

The folder needs train.csv (filename,label), test.csv (filename), audios_train/ and audios_test/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict


def summarise(frames: np.ndarray) -> np.ndarray:
    """Mean and standard deviation of each coefficient, so every clip gives the same number of features."""
    return np.concatenate([frames.mean(axis=0), frames.std(axis=0)])


def features(path: Path, coefficients: int = 20) -> np.ndarray:
    import librosa

    audio, rate = librosa.load(path, sr=16_000)
    if audio.size == 0:
        raise ValueError(f"{path} is empty.")
    return summarise(librosa.feature.mfcc(y=audio, sr=rate, n_mfcc=coefficients).T)


def make_model() -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1)


def cross_validate(x: np.ndarray, y: np.ndarray, folds: int = 5) -> dict[str, float]:
    """Score clips the model has not seen, next to a baseline that always predicts the average."""
    splitter = KFold(folds, shuffle=True, random_state=42)
    predicted = np.clip(cross_val_predict(make_model(), x, y, cv=splitter), 0, 5)
    return {
        "rmse": root_mean_squared_error(y, predicted),
        "pearson": float(np.corrcoef(y, predicted)[0, 1]),
        "baseline_rmse": float(np.std(y)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score spoken grammar from audio.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--submit", type=Path, help="write predictions for the test set to this CSV")
    args = parser.parse_args()

    train = pd.read_csv(args.data / "train.csv")
    x = np.stack([features(args.data / "audios_train" / name) for name in train["filename"]])
    y = train["label"].to_numpy(dtype=float)
    for name, value in cross_validate(x, y).items():
        print(f"{name:<15}{value:.3f}")

    if args.submit:
        test = pd.read_csv(args.data / "test.csv")
        x_test = np.stack([features(args.data / "audios_test" / name) for name in test["filename"]])
        test["label"] = np.clip(make_model().fit(x, y).predict(x_test), 0, 5)
        test[["filename", "label"]].to_csv(args.submit, index=False)
        print(f"Wrote {len(test)} predictions to {args.submit}")


if __name__ == "__main__":
    main()
