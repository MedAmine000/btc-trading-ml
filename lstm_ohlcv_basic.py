#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LSTM basique pour OHLCV (BTC/USD)
- Lecture CSV: colonnes attendues (au minimum): date|unix, symbol (optionnel), open, high, low, close, Volume BTC, Volume USD
- Fenêtrage glissant (LOOK_BACK) -> LSTM -> Dense(1)
- Split temporel: train/val/test (70/15/15 par défaut)
- Normalisation sans fuite (fit scaler sur train seulement)
- Sauvegardes: modèle .keras, scaler.pkl, metrics.json, courbes PNG

Exemples d'usage:
    python lstm_ohlcv_basic.py --csv data.csv --symbol "BTC/USD"
    python lstm_ohlcv_basic.py --csv data.csv --look_back 60 --epochs 50

"""

import os
import json
import math
import pickle
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# backend sans écran pour savefig
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Add, Lambda
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras import backend as K
from tensorflow.keras import Input, Model
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # moins de logs verbeux
tf.config.optimizer.set_jit(True)          # XLA JIT global

# (optionnel) Limiter les threads CPU pour plus de stabilité
tf.config.threading.set_inter_op_parallelism_threads(4)
tf.config.threading.set_intra_op_parallelism_threads(4)


# Sklearn
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ---------- Utils ----------
def set_gpu_growth():
    """Active le GPU (si dispo) et memory growth pour cartes NVIDIA (GTX/RTX)."""
    try:
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"[INFO] GPU détecté: {gpus}")
        else:
            print("[INFO] Aucun GPU détecté: calcul CPU.")
    except Exception as e:
        print("[WARN] Impossible de configurer le GPU:", e)


def mape(y_true, y_pred):
    y_true = np.array(y_true).astype(float)
    y_pred = np.array(y_pred).astype(float)
    eps = 1e-8
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def create_sequences(arr, look_back=60, horizon=1, target_col_idx=0):
    """Fenêtre glissante: retourne X:(n, look_back, n_features) et y:(n, horizon)."""
    X, y = [], []
    n = len(arr)
    for i in range(n - look_back - horizon + 1):
        X.append(arr[i:i + look_back, :])
        y.append(arr[i + look_back:i + look_back + horizon, target_col_idx])
    return np.array(X), np.array(y).reshape(-1, horizon)


def split_train_val_test(df_sorted, train_size=0.70, val_size=0.15):
    """Découpage chronologique (sans shuffle)."""
    n = len(df_sorted)
    n_train = int(n * train_size)
    n_val = int(n * val_size)
    train = df_sorted.iloc[:n_train]
    val   = df_sorted.iloc[n_train:n_train + n_val]
    test  = df_sorted.iloc[n_train + n_val:]
    return train, val, test


def inverse_target(vec, scaler, feature_index=0):
    """Inverse-transform d'un vecteur cible à partir d'un scaler multi-features."""
    out = []
    for row in vec:
        tmp = np.zeros((1, scaler.n_features_in_))
        # On met la cible à la bonne position, le reste à 0 (valeurs minmax-scalées)
        tmp[0, feature_index] = row[0]
        inv = scaler.inverse_transform(tmp)[0, feature_index]
        out.append(inv)
    return np.array(out)


def eval_metrics(y_true, y_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(math.sqrt(mean_squared_error(y_true, y_pred)))
    mp = mape(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mp}


# ---------- Pipeline ----------
def run(args):
    set_gpu_growth()

    # Sorties
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir or f"./outputs_lstm_ohlcv_{run_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[INFO] Dossier de sortie:", out_dir.resolve())

    # Lecture CSV
    if not Path(args.csv).exists():
        raise FileNotFoundError(f"Fichier introuvable: {args.csv}")

    df = pd.read_csv(args.csv)
    df.columns = [c.strip() for c in df.columns]

    # Parsing du temps
    if args.date_col in df.columns:
        df[args.date_col] = pd.to_datetime(df[args.date_col], errors="coerce")
    elif args.unix_col in df.columns:
        df[args.date_col] = pd.to_datetime(df[args.unix_col], unit="s", errors="coerce")
    else:
        raise ValueError("Aucune colonne temporelle valide (date ou unix).")

    df = df.dropna(subset=[args.date_col]).sort_values(args.date_col)

    # Filtrage symbole (si présent)
    if "symbol" in df.columns and args.symbol:
        df = df[df["symbol"] == args.symbol].copy()
        if df.empty:
            raise ValueError(f"Aucune ligne pour le symbole {args.symbol}")

    # Features (version initiale simple: multivarié standard OHLCV)
    feature_cols_default = ["open", "high", "low", "close", "Volume BTC", "Volume USD"]
    feature_cols = [c for c in feature_cols_default if c in df.columns]
    if args.target_col not in feature_cols:
        feature_cols = [args.target_col] + feature_cols

    cols_keep = [args.date_col] + feature_cols
    dfa = df[cols_keep].dropna().copy()
    dfa = dfa.drop_duplicates(subset=[args.date_col]).set_index(args.date_col).sort_index()

    # (optionnel) resample pour avoir une série régulière
    if args.freq:
        dfa = dfa.resample(args.freq).ffill()

    print("[INFO] Forme finale des données:", dfa.shape)
    if dfa.shape[0] < (args.look_back + 50):
        print("[WARN] Peu de données vs look_back. Envisage de réduire --look_back.")

    # Split temporel
    train_df, val_df, test_df = split_train_val_test(dfa, args.train_size, args.val_size)
    print("[INFO] Splits -> train:", train_df.shape, "val:", val_df.shape, "test:", test_df.shape)

    if train_df.empty or val_df.empty or test_df.empty:
        raise RuntimeError("Un des splits est vide. Ajuste train/val ou vérifie le CSV.")

    # Normalisation sans fuite
    scaler = MinMaxScaler().fit(train_df.values)
    train_s = scaler.transform(train_df.values)
    val_s   = scaler.transform(val_df.values)
    test_s  = scaler.transform(test_df.values)

    # Indice de la cible (close)
    feature_names = list(dfa.columns)
    target_idx = feature_names.index(args.target_col)

    # Séquences
    X_train, y_train = create_sequences(train_s, args.look_back, args.horizon, target_idx)
    X_val,   y_val   = create_sequences(val_s,   args.look_back, args.horizon, target_idx)
    X_test,  y_test  = create_sequences(test_s,  args.look_back, args.horizon, target_idx)

    print("[INFO] Seq shapes ->",
          "X_train", X_train.shape, "X_val", X_val.shape, "X_test", X_test.shape)

    if min(len(X_train), len(X_val), len(X_test)) == 0:
        raise RuntimeError("Pas assez de séquences. Réduis --look_back.")

    # Modèle LSTM (initial basique)
    # n_features = train_s.shape[1]
    # model = Sequential([
    #     LSTM(args.lstm_units, input_shape=(args.look_back, n_features)),
    #     Dense(args.horizon)
    # ])
    # model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    # model.summary(print_fn=lambda x: print("[MODEL]", x))


    # Modèle LSTM rapide cuDNN + résidu (ŷ = last_close + delta)
    n_features = train_s.shape[1]
    inputs = Input(shape=(args.look_back, n_features))

    x = LSTM(args.lstm_units, return_sequences=False)(inputs)

    # Si tu veux de la régularisation, mets un Dropout ici (après la LSTM)
    x = tf.keras.layers.Dropout(0.3)(x)

    delta = Dense(args.horizon, name="delta")(x)  # delta en espace normalisé

    last_close = Lambda(lambda t: t[:, -1:, target_idx], name="last_close")(inputs)
    if args.horizon > 1:
        last_close = Lambda(lambda t: tf.repeat(t, repeats=args.horizon, axis=1))(last_close)

    outputs = Add(name="residual_sum")([last_close, delta])

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer="adam",
                loss=tf.keras.losses.Huber(),   # plus robuste et souvent plus rapide
                metrics=["mae"],
                jit_compile=True)               # XLA au niveau compile
    model.summary(print_fn=lambda x: print("[MODEL]", x))
    



    # callbacks = []
    # if args.early_stopping:
    #     callbacks.append(EarlyStopping(monitor="val_loss",
    #                                    patience=args.patience,
    #                                    restore_best_weights=True))
    # Callbacks plus stricts
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=args.patience, 
                    restore_best_weights=True, min_delta=0.001),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', 
                                            patience=5, factor=0.3)
    ]
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1
    )

    # AUTOTUNE = tf.data.AUTOTUNE

    # def make_ds(X, y, bs, training=False):
    #     ds = tf.data.Dataset.from_tensor_slices((X, y))
    #     if training:
    #         ds = ds.shuffle(min(len(X), 20000), reshuffle_each_iteration=True)
    #     ds = ds.batch(bs, drop_remainder=True).prefetch(AUTOTUNE)
    #     return ds

    # train_ds = make_ds(X_train, y_train, args.batch_size, training=True)
    # val_ds   = make_ds(X_val,   y_val,   args.batch_size, training=False)

    # history = model.fit(
    #     train_ds,
    #     validation_data=val_ds,
    #     epochs=args.epochs,
    #     callbacks=callbacks,
    #     verbose=1
    # )


    # Courbes loss
    plt.figure(figsize=(9,4))
    plt.plot(history.history["loss"], label="loss")
    plt.plot(history.history.get("val_loss", []), label="val_loss")
    plt.title("Courbes de perte")
    plt.xlabel("Epoch"); plt.ylabel("MSE"); plt.legend(); plt.tight_layout()
    loss_png = out_dir / "training_curves.png"
    plt.savefig(loss_png, dpi=140)
    plt.close()

    # Prédictions + inverse transform vers l'échelle originale
    pred_val  = model.predict(X_val,  verbose=0)
    pred_test = model.predict(X_test, verbose=0)

    y_val_inv    = inverse_target(y_val, scaler, target_idx)
    y_test_inv   = inverse_target(y_test, scaler, target_idx)
    pred_val_inv = inverse_target(pred_val, scaler, target_idx)
    pred_test_inv= inverse_target(pred_test, scaler, target_idx)

    # Baseline naïve = "dernière valeur connue"
    baseline_scaled = np.array([row[-1, target_idx] for row in X_test])
    baseline_inv = inverse_target(baseline_scaled.reshape(-1, 1), scaler, target_idx)

    # Scores
    scores_val  = eval_metrics(y_val_inv,  pred_val_inv)
    scores_test = eval_metrics(y_test_inv, pred_test_inv)
    scores_base = eval_metrics(y_test_inv, baseline_inv)

    print("[SCORES] Validation:", scores_val)
    print("[SCORES] Test      :", scores_test)
    print("[SCORES] Baseline  :", scores_base)

    # Tracé Vrai vs Prédit (test)
    plt.figure(figsize=(10,4))
    plt.plot(y_test_inv,  label="Vrai")
    plt.plot(pred_test_inv, label="Prédit")
    # plt.plot(baseline_inv, label="Baseline", alpha=0.6)
    plt.title("Test — Vrai vs Prédit (close)")
    plt.xlabel("Pas de temps"); plt.ylabel("Prix (USD)"); plt.legend(); plt.tight_layout()
    comp_png = out_dir / "test_true_vs_pred.png"
    plt.savefig(comp_png, dpi=140)
    plt.close()

    # Résidus
    residuals = y_test_inv - pred_test_inv
    plt.figure(figsize=(10,3))
    plt.plot(residuals)
    plt.title("Résidus (Test)"); plt.xlabel("Pas"); plt.tight_layout()
    resid_png = out_dir / "residuals.png"
    plt.savefig(resid_png, dpi=140)
    plt.close()

    # Sauvegardes
    model_path  = out_dir / "model_lstm_basic.keras"
    scaler_path = out_dir / "scaler.pkl"
    config_path = out_dir / "metrics_and_config.json"

    model.save(model_path)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    config = {
        "csv": str(Path(args.csv).resolve()),
        "symbol": args.symbol,
        "date_col": args.date_col,
        "look_back": args.look_back,
        "horizon": args.horizon,
        "train_size": args.train_size,
        "val_size": args.val_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lstm_units": args.lstm_units,
        "freq": args.freq,
        "scores_val": scores_val,
        "scores_test": scores_test,
        "scores_baseline_test": scores_base,
        "n_samples": int(dfa.shape[0]),
        "features": feature_names
    }
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print("\n[OK] Terminé.")
    print(" - Modèle   :", model_path)
    print(" - Scaler   :", scaler_path)
    print(" - Courbes  :", loss_png, comp_png, resid_png)
    print(" - Résumé   :", config_path)


def parse_args():
    p = argparse.ArgumentParser(description="LSTM basique pour OHLCV (prochain close)")
    p.add_argument("--csv", type=str, required=True, help="Chemin vers le CSV OHLCV")
    p.add_argument("--symbol", type=str, default="BTC/USD", help="Symbole à filtrer (si la colonne 'symbol' existe)")
    p.add_argument("--date_col", type=str, default="date", help="Nom de la colonne temporelle (ou 'unix')")
    p.add_argument("--unix_col", type=str, default="unix", help="Nom de la colonne UNIX (fallback si absence de 'date')")
    p.add_argument("--target_col", type=str, default="close", help="Colonne cible à prédire")
    p.add_argument("--freq", type=str, default=None, help="Ex: 'T' pour minute, '5T' pour 5 minutes (None pour désactiver)")
    p.add_argument("--look_back", type=int, default=60, help="Taille de la fenêtre")
    p.add_argument("--horizon", type=int, default=1, help="Nombre de pas à prédire (1 = prochain)")
    p.add_argument("--train_size", type=float, default=0.70)
    p.add_argument("--val_size", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lstm_units", type=int, default=8)
    p.add_argument("--early_stopping", action="store_true", help="Active EarlyStopping(patience=8)")
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--out_dir", type=str, default=None, help="Dossier de sortie (par défaut: ./outputs_lstm_ohlcv_<timestamp>)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)
