"""
Full experiment pipeline: deterministic splits, baselines, MLP, multi-seed.
All evaluation is done on a held-out TEST set; VAL is used only for
threshold/hyperparameter selection.

Usage:
    cd hallucinations_detector
    python run_experiment.py [--seeds 42 123 777]
"""
import argparse
import json
import csv
import os
import sys
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
SPLITS_DIR = ROOT.parent / "splits"
RESULTS_DIR = ROOT.parent / "results"
FIGURES_DIR = ROOT / "outputs" / "figures"

for d in [SPLITS_DIR, RESULTS_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
from utils import load_cache
from nn_classifier import HallucinationMLP
from metrics import calculate_metrics


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_all_features():
    """Load combined (train+val) feature arrays from cache."""
    cache_path = ROOT / "cached_features.json"
    with open(cache_path) as f:
        cache = json.load(f)

    def extract(split):
        return (
            cache[split]["kl"],
            cache[split]["max"],
            cache[split]["p90"],
            cache[split]["std"],
            cache[split]["labels"],
        )

    kl_t, mx_t, p90_t, std_t, lbl_t = extract("train")
    kl_v, mx_v, p90_v, std_v, lbl_v = extract("val")

    kl  = kl_t  + kl_v
    mx  = mx_t  + mx_v
    p90 = p90_t + p90_v
    std = std_t + std_v
    lbl = lbl_t + lbl_v

    return np.array(kl), np.array(mx), np.array(p90), np.array(std), np.array(lbl)


def make_splits(n: int, seed: int, train_frac=0.70, val_frac=0.15):
    """Return (train_idx, val_idx, test_idx) for n samples."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)
    return (
        idx[:n_train].tolist(),
        idx[n_train:n_train + n_val].tolist(),
        idx[n_train + n_val:].tolist(),
    )


def save_split(seed: int, train_idx, val_idx, test_idx, n_total: int):
    path = SPLITS_DIR / f"split_v1_seed{seed}.json"
    payload = {
        "seed": seed,
        "n_total": n_total,
        "train_frac": round(len(train_idx) / n_total, 4),
        "val_frac":   round(len(val_idx)   / n_total, 4),
        "test_frac":  round(len(test_idx)  / n_total, 4),
        "n_train": len(train_idx),
        "n_val":   len(val_idx),
        "n_test":  len(test_idx),
        "train_indices": train_idx,
        "val_indices":   val_idx,
        "test_indices":  test_idx,
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return path


def check_no_leakage(train_idx, val_idx, test_idx):
    t, v, s = set(train_idx), set(val_idx), set(test_idx)
    assert not (t & v), "LEAKAGE: train ∩ val"
    assert not (t & s), "LEAKAGE: train ∩ test"
    assert not (v & s), "LEAKAGE: val ∩ test"


def build_features(kl, mx, p90, std, idx):
    X = np.stack([kl[idx], mx[idx], p90[idx], std[idx]], axis=1).astype(np.float32)
    y = np.array([kl[0] for kl in [[lbl] for lbl in (kl * 0 + mx * 0 + p90 * 0 + std * 0)[idx]]])
    # Actually just return correctly:
    return X


def get_split_data(kl, mx, p90, std, lbl, idx):
    X = np.stack([kl[idx], mx[idx], p90[idx], std[idx]], axis=1).astype(np.float32)
    y = lbl[idx]
    return X, y


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def baseline_majority(y_train, y_val, y_test):
    """Always predict the majority class from train."""
    pos_rate = y_train.mean()
    maj = 1 if pos_rate >= 0.5 else 0
    preds = np.full(len(y_test), maj, dtype=int)
    # AUC undefined for constant predictor — set to 0.5
    probs = np.full(len(y_test), float(maj))
    return preds, probs, {"majority_class": maj, "train_pos_rate": float(pos_rate)}


def baseline_random(y_train, y_test, seed: int):
    """Bernoulli(p=train_positive_rate), fixed seed."""
    rng = np.random.default_rng(seed)
    p = y_train.mean()
    preds = rng.binomial(1, p, len(y_test))
    probs = np.full(len(y_test), p)
    return preds.astype(int), probs, {"p": float(p)}


def baseline_single_feature_threshold(X_train, y_train, X_val, y_val, X_test, feature_idx=1):
    """Max-KL (feature 1) threshold chosen on VAL."""
    feat_val = X_val[:, feature_idx]
    feat_test = X_test[:, feature_idx]
    # Higher max-KL → more hallucination → lower probability of FACT
    # We want prob(Fact) so use negative of feature
    # Sweep thresholds on val (invert: prob_fact = 1 - norm(feature))
    feat_all = np.concatenate([X_train[:, feature_idx], X_val[:, feature_idx]])
    mn, mx_v = feat_all.min(), feat_all.max()

    # Normalize to [0,1] then invert (high KL → low prob of fact)
    def to_prob(x):
        return 1.0 - (x - mn) / (mx_v - mn + 1e-9)

    val_probs = to_prob(feat_val)
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.arange(0.1, 0.9, 0.05):
        preds_val = (val_probs >= thr).astype(int)
        f1 = calculate_metrics(preds_val.tolist(), y_val.tolist())[0]
        if f1 > best_f1:
            best_f1, best_thr = f1, thr

    test_probs = to_prob(feat_test)
    preds_test = (test_probs >= best_thr).astype(int)
    return preds_test, test_probs, {"best_threshold_on_val": float(best_thr), "feature": "max_kl"}


def baseline_logistic_regression(X_train, y_train, X_val, y_val, X_test, seed: int):
    """Logistic regression on 4 features, threshold tuned on VAL."""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-6
    Xtr = (X_train - mean) / std
    Xvl = (X_val   - mean) / std
    Xte = (X_test  - mean) / std

    lr = LogisticRegression(random_state=seed, max_iter=1000)
    lr.fit(Xtr, y_train.astype(int))

    val_probs = lr.predict_proba(Xvl)[:, 1]
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.arange(0.1, 0.9, 0.05):
        preds_val = (val_probs >= thr).astype(int)
        f1 = calculate_metrics(preds_val.tolist(), y_val.tolist())[0]
        if f1 > best_f1:
            best_f1, best_thr = f1, thr

    test_probs = lr.predict_proba(Xte)[:, 1]
    preds_test = (test_probs >= best_thr).astype(int)
    return preds_test, test_probs, {"best_threshold_on_val": float(best_thr)}


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------

def train_mlp(X_train, y_train, X_val, y_val, seed: int, epochs=500, lr=1e-3):
    set_seed(seed)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-6

    def scale(X):
        return torch.tensor((X - mean) / std, dtype=torch.float32)

    xtr, ytr = scale(X_train), torch.tensor(y_train, dtype=torch.float32)
    xvl, yvl = scale(X_val),   torch.tensor(y_val,   dtype=torch.float32)

    model = HallucinationMLP(input_dim=4)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    train_losses, val_losses = [], []
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        l = loss_fn(model(xtr), ytr)
        l.backward()
        opt.step()
        train_losses.append(l.item())
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(xvl), yvl)
            val_losses.append(vl.item())

    # Threshold on val
    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(xvl)).numpy()

    best_thr, best_f1 = 0.5, -1.0
    for thr in np.arange(0.1, 0.9, 0.05):
        preds_val = (val_probs >= thr).astype(int)
        f1 = calculate_metrics(preds_val.tolist(), y_val.tolist())[0]
        if f1 > best_f1:
            best_f1, best_thr = f1, thr

    return model, mean, std, best_thr, train_losses, val_losses


def eval_mlp_on_test(model, mean, std, X_test, y_test, best_thr):
    def scale(X):
        return torch.tensor((X - mean) / std, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(scale(X_test))).numpy()

    preds = (probs >= best_thr).astype(int)
    return preds, probs


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def compute_all_metrics(preds, probs, labels):
    f1, prec, rec, acc, bal_acc, mcc = calculate_metrics(preds.tolist(), labels.tolist())
    try:
        auc = roc_auc_score(labels, probs)
    except Exception:
        auc = float("nan")
    return {
        "MCC": round(mcc, 4),
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "Balanced_Accuracy": round(bal_acc, 4),
        "AUC": round(auc, 4),
        "F1": round(f1, 4),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def save_plots(train_losses, val_losses, test_probs, test_labels, thr, seed, suffix=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    tag = f"_seed{seed}{suffix}"

    # Training curve
    fig, ax = plt.subplots()
    ax.plot(train_losses, label="Train BCE")
    ax.plot(val_losses, label="Val BCE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE Loss")
    ax.set_title(f"Training Curve (seed={seed})")
    ax.legend()
    fig.savefig(FIGURES_DIR / f"train_curve{tag}.pdf", bbox_inches="tight")
    plt.close(fig)

    # ROC
    fpr, tpr, _ = roc_curve(test_labels, test_probs)
    auc = roc_auc_score(test_labels, test_probs)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"AUC={auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title(f"ROC Curve — Test Set (seed={seed})")
    ax.legend()
    fig.savefig(FIGURES_DIR / f"roc_test{tag}.pdf", bbox_inches="tight")
    plt.close(fig)

    # Histogram
    probs_fact = [test_probs[i] for i in range(len(test_labels)) if test_labels[i] == 1]
    probs_hall = [test_probs[i] for i in range(len(test_labels)) if test_labels[i] == 0]
    fig, ax = plt.subplots()
    ax.hist(probs_fact, bins=20, alpha=0.6, color="green", label="Fact (1)")
    ax.hist(probs_hall, bins=20, alpha=0.6, color="red",   label="Hallucination (0)")
    ax.axvline(thr, color="black", linestyle="--", label=f"Threshold={thr:.2f}")
    ax.set_xlabel("Detector Score")
    ax.set_ylabel("Count")
    ax.set_title(f"Score Distribution — Test Set (seed={seed})")
    ax.legend()
    fig.savefig(FIGURES_DIR / f"hist_test{tag}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_one_seed(seed: int, kl, mx, p90, std, lbl, save_plots_flag=False):
    train_idx, val_idx, test_idx = make_splits(len(lbl), seed)
    check_no_leakage(train_idx, val_idx, test_idx)
    split_path = save_split(seed, train_idx, val_idx, test_idx, len(lbl))

    X_train, y_train = get_split_data(kl, mx, p90, std, lbl, train_idx)
    X_val,   y_val   = get_split_data(kl, mx, p90, std, lbl, val_idx)
    X_test,  y_test  = get_split_data(kl, mx, p90, std, lbl, test_idx)

    results = {}

    # --- Baselines ---
    # A: Majority
    preds_maj, probs_maj, _ = baseline_majority(y_train, y_val, y_test)
    results["majority_class"] = compute_all_metrics(preds_maj, probs_maj, y_test)

    # B: Random
    preds_rnd, probs_rnd, _ = baseline_random(y_train, y_test, seed)
    results["random_predictor"] = compute_all_metrics(preds_rnd, probs_rnd, y_test)

    # C: Single feature (max-KL)
    preds_sf, probs_sf, sf_meta = baseline_single_feature_threshold(X_train, y_train, X_val, y_val, X_test)
    results["single_feature_maxKL"] = compute_all_metrics(preds_sf, probs_sf, y_test)
    results["single_feature_maxKL"]["threshold_on_val"] = sf_meta["best_threshold_on_val"]

    # D: Logistic Regression
    preds_lr, probs_lr, lr_meta = baseline_logistic_regression(X_train, y_train, X_val, y_val, X_test, seed)
    results["logistic_regression"] = compute_all_metrics(preds_lr, probs_lr, y_test)
    results["logistic_regression"]["threshold_on_val"] = lr_meta["best_threshold_on_val"]

    # --- Main MLP ---
    model, feat_mean, feat_std, best_thr, train_losses, val_losses = train_mlp(
        X_train, y_train, X_val, y_val, seed
    )
    preds_mlp, probs_mlp = eval_mlp_on_test(model, feat_mean, feat_std, X_test, y_test, best_thr)
    results["mlp"] = compute_all_metrics(preds_mlp, probs_mlp, y_test)
    results["mlp"]["threshold_on_val"] = float(best_thr)

    # Confusion matrix
    tp = int(((preds_mlp == 1) & (y_test == 1)).sum())
    fp = int(((preds_mlp == 1) & (y_test == 0)).sum())
    fn = int(((preds_mlp == 0) & (y_test == 1)).sum())
    tn = int(((preds_mlp == 0) & (y_test == 0)).sum())
    results["mlp"]["confusion_matrix"] = {"TP": tp, "FP": fp, "FN": fn, "TN": tn}

    split_info = {
        "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
        "train_pos": int(y_train.sum()), "val_pos": int(y_val.sum()), "test_pos": int(y_test.sum()),
    }
    results["split_info"] = split_info

    if save_plots_flag:
        save_plots(train_losses, val_losses, probs_mlp, y_test, best_thr, seed)

    return results, train_losses, val_losses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777])
    args = parser.parse_args()

    kl, mx, p90, std, lbl = load_all_features()
    print(f"Loaded {len(lbl)} samples. Label distribution: {int(lbl.sum())} facts, {int((1-lbl).sum())} hallucinations")

    all_results = {}
    seed_rows = []

    for i, seed in enumerate(args.seeds):
        print(f"\n=== Seed {seed} ===")
        res, train_losses, val_losses = run_one_seed(
            seed, kl, mx, p90, std, lbl,
            save_plots_flag=(i == 0)  # only save plots for first seed
        )
        all_results[seed] = res

        row = {"seed": seed}
        for k in ["MCC", "AUC", "Recall", "Accuracy", "Balanced_Accuracy", "Precision", "F1"]:
            row[f"mlp_{k}"] = res["mlp"][k]
            row[f"lr_{k}"] = res["logistic_regression"][k]
            row[f"sf_{k}"] = res["single_feature_maxKL"][k]
        seed_rows.append(row)

        m = res["mlp"]
        print(f"  MLP  → MCC={m['MCC']:.4f}  AUC={m['AUC']:.4f}  Recall={m['Recall']:.4f}  Acc={m['Accuracy']:.4f}")
        print(f"  LR   → MCC={res['logistic_regression']['MCC']:.4f}  AUC={res['logistic_regression']['AUC']:.4f}")
        print(f"  Maj  → MCC={res['majority_class']['MCC']:.4f}")

    # Save per-seed CSV
    csv_path = RESULTS_DIR / "seed_summaries.csv"
    if seed_rows:
        keys = list(seed_rows[0].keys())
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(seed_rows)
    print(f"\nSaved {csv_path}")

    # Aggregate mean±std
    agg = {}
    metrics_of_interest = ["MCC", "AUC", "Recall", "Accuracy", "Balanced_Accuracy"]
    models = ["mlp", "logistic_regression", "majority_class", "random_predictor", "single_feature_maxKL"]
    for mdl in models:
        agg[mdl] = {}
        for k in metrics_of_interest:
            vals = [all_results[s][mdl][k] for s in args.seeds if k in all_results[s].get(mdl, {})]
            if vals:
                agg[mdl][k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    agg_path = RESULTS_DIR / "aggregate_mean_std.json"
    with open(agg_path, "w") as f:
        json.dump(agg, f, indent=2)
    print(f"Saved {agg_path}")

    # Save first-seed main model metrics
    first_seed = args.seeds[0]
    main_metrics_path = RESULTS_DIR / "main_model_metrics.json"
    with open(main_metrics_path, "w") as f:
        json.dump(all_results[first_seed]["mlp"], f, indent=2)
    print(f"Saved {main_metrics_path}")

    # Save baselines table CSV
    baseline_rows = []
    for mdl in ["majority_class", "random_predictor", "single_feature_maxKL", "logistic_regression", "mlp"]:
        row = {"model": mdl}
        for k in ["MCC", "Accuracy", "Precision", "Recall", "Balanced_Accuracy", "AUC"]:
            vals = [all_results[s][mdl].get(k, float("nan")) for s in args.seeds]
            row[k] = f"{np.mean(vals):.4f}±{np.std(vals):.4f}"
        baseline_rows.append(row)

    bl_path = RESULTS_DIR / "baselines_table.csv"
    with open(bl_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "MCC", "Accuracy", "Precision", "Recall", "Balanced_Accuracy", "AUC"])
        w.writeheader()
        w.writerows(baseline_rows)
    print(f"Saved {bl_path}")

    print("\n=== Aggregate Results (mean±std over seeds) ===")
    for mdl in models:
        if "MCC" in agg.get(mdl, {}):
            mcc = agg[mdl]["MCC"]
            auc = agg[mdl].get("AUC", {})
            rec = agg[mdl].get("Recall", {})
            print(f"  {mdl:35s} MCC={mcc['mean']:.4f}±{mcc['std']:.4f}  "
                  f"AUC={auc.get('mean', float('nan')):.4f}±{auc.get('std', float('nan')):.4f}  "
                  f"Recall={rec.get('mean', float('nan')):.4f}±{rec.get('std', float('nan')):.4f}")

    return all_results, agg


if __name__ == "__main__":
    main()
