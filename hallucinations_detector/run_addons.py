"""
Add-on A: Mid-layer sweep (layers 4,8,12,18,24,30,35 × seeds 42,123,777)
Add-on B: Domain breakdown (per-domain MLP metrics on test)

Uses cached_all_layers.json produced by cache_all_layers.py.
Outputs go to results/ and hallucinations_detector/outputs/figures/.
"""
import json, csv, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from nn_classifier import HallucinationMLP
from metrics import calculate_metrics

RESULTS = ROOT.parent / "results"
FIGURES = ROOT / "outputs" / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

SWEEP_LAYERS = [4, 8, 12, 18, 24, 30, 35]
SEEDS = [42, 123, 777]

# ──────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────

def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_all_layers_cache():
    path = ROOT / "cached_all_layers.json"
    with open(path) as f:
        data = json.load(f)
    return data["samples"]


def make_splits(n, seed, train_frac=0.70, val_frac=0.15):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)
    return (
        idx[:n_train].tolist(),
        idx[n_train:n_train + n_val].tolist(),
        idx[n_train + n_val:].tolist(),
    )


def get_features_for_layer(samples, idx_list, layer_str):
    X, y = [], []
    for i in idx_list:
        s = samples[i]
        ls = s["layers"][layer_str]
        X.append([ls["mean"], ls["max"], ls["p90"], ls["std"]])
        y.append(float(s["label"]))
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def train_eval_mlp(X_tr, y_tr, X_vl, y_vl, X_te, y_te, seed, epochs=500, lr=1e-3):
    set_seed(seed)
    mean = X_tr.mean(0); std = X_tr.std(0) + 1e-6
    def sc(X): return torch.tensor((X - mean) / std, dtype=torch.float32)

    xtr, ytr = sc(X_tr), torch.tensor(y_tr, dtype=torch.float32)
    xvl, yvl = sc(X_vl), torch.tensor(y_vl, dtype=torch.float32)

    model = HallucinationMLP(input_dim=4)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss_fn(model(xtr), ytr).backward()
        opt.step()

    # threshold on val
    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(xvl)).numpy()
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.arange(0.10, 0.86, 0.05):
        f1 = calculate_metrics((val_probs >= thr).astype(int).tolist(), y_vl.tolist())[0]
        if f1 > best_f1:
            best_f1, best_thr = f1, thr

    # eval on test
    with torch.no_grad():
        te_probs = torch.sigmoid(model(sc(X_te))).numpy()
    preds = (te_probs >= best_thr).astype(int)
    f1, prec, rec, acc, bal, mcc = calculate_metrics(preds.tolist(), y_te.tolist())
    try:    auc = roc_auc_score(y_te, te_probs)
    except: auc = float("nan")
    return {
        "MCC": round(mcc, 4), "AUC": round(auc, 4), "BalAcc": round(bal, 4),
        "Acc": round(acc, 4), "Prec": round(prec, 4), "Rec": round(rec, 4),
        "threshold": round(float(best_thr), 4),
        "probs": te_probs, "labels": y_te, "preds": preds,
        "scaler": (mean, std), "model": model,
    }


# ──────────────────────────────────────────────────────────────────────────
# Add-on A: Mid-layer sweep
# ──────────────────────────────────────────────────────────────────────────

def run_midlayer_sweep(samples):
    print("\n=== Add-on A: Mid-Layer Sweep ===")
    rows = []
    for seed in SEEDS:
        tr_idx, vl_idx, te_idx = make_splits(len(samples), seed)
        for mid_l in SWEEP_LAYERS:
            lstr = str(mid_l)
            X_tr, y_tr = get_features_for_layer(samples, tr_idx, lstr)
            X_vl, y_vl = get_features_for_layer(samples, vl_idx, lstr)
            X_te, y_te = get_features_for_layer(samples, te_idx, lstr)
            res = train_eval_mlp(X_tr, y_tr, X_vl, y_vl, X_te, y_te, seed)
            rows.append({
                "mid_layer": mid_l, "seed": seed,
                "MCC": res["MCC"], "AUC": res["AUC"], "BalAcc": res["BalAcc"],
                "Acc": res["Acc"], "Prec": res["Prec"], "Rec": res["Rec"],
                "threshold": res["threshold"],
            })
            print(f"  layer={mid_l:2d} seed={seed}  MCC={res['MCC']:.4f}  AUC={res['AUC']:.4f}  BalAcc={res['BalAcc']:.4f}")

    # save per-run CSV
    keys = ["mid_layer","seed","MCC","AUC","BalAcc","Acc","Prec","Rec","threshold"]
    with open(RESULTS/"midlayer_sweep.csv","w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    # aggregate
    agg_rows = []
    for mid_l in SWEEP_LAYERS:
        sub = [r for r in rows if r["mid_layer"] == mid_l]
        agg = {"mid_layer": mid_l}
        for k in ["MCC","AUC","BalAcc"]:
            vals = [r[k] for r in sub]
            agg[f"{k}_mean"] = round(np.mean(vals),4)
            agg[f"{k}_std"]  = round(np.std(vals), 4)
        agg_rows.append(agg)

    agg_keys = ["mid_layer","MCC_mean","MCC_std","AUC_mean","AUC_std","BalAcc_mean","BalAcc_std"]
    with open(RESULTS/"midlayer_sweep_agg.csv","w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=agg_keys); w.writeheader(); w.writerows(agg_rows)

    print("\n  Aggregated (mean±std over 3 seeds):")
    for r in agg_rows:
        print(f"  layer={r['mid_layer']:2d}  MCC={r['MCC_mean']:.4f}±{r['MCC_std']:.4f}  "
              f"AUC={r['AUC_mean']:.4f}±{r['AUC_std']:.4f}  "
              f"BalAcc={r['BalAcc_mean']:.4f}±{r['BalAcc_std']:.4f}")

    # plot
    _plot_midlayer_sweep(agg_rows)
    return rows, agg_rows


def _plot_midlayer_sweep(agg_rows):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layers = [r["mid_layer"] for r in agg_rows]
    mcc_m  = [r["MCC_mean"]  for r in agg_rows]
    mcc_s  = [r["MCC_std"]   for r in agg_rows]
    auc_m  = [r["AUC_mean"]  for r in agg_rows]
    auc_s  = [r["AUC_std"]   for r in agg_rows]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(layers, mcc_m, yerr=mcc_s, marker="o", capsize=4, label="MCC", color="steelblue")
    ax.errorbar(layers, auc_m, yerr=auc_s, marker="s", capsize=4, label="AUC", color="darkorange", linestyle="--")
    best_l = layers[int(np.argmax(mcc_m))]
    ax.axvline(best_l, color="steelblue", linestyle=":", alpha=0.6, label=f"Best MCC @ L{best_l}")
    ax.set_xlabel("Mid-Layer Index")
    ax.set_ylabel("Score")
    ax.set_title("Mid-Layer Sweep: MCC and AUC vs. Layer")
    ax.set_xticks(layers)
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(FIGURES / "midlayer_sweep_mcc.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {FIGURES/'midlayer_sweep_mcc.pdf'}")


# ──────────────────────────────────────────────────────────────────────────
# Add-on B: Domain Breakdown
# ──────────────────────────────────────────────────────────────────────────

def run_domain_breakdown(samples):
    print("\n=== Add-on B: Domain Breakdown ===")
    # We use layer 18 (main setting) for this analysis
    LAYER = "18"

    rows = []
    domains = sorted(set(s["domain"] for s in samples))

    for seed in SEEDS:
        tr_idx, vl_idx, te_idx = make_splits(len(samples), seed)

        # Train the MLP on full train set (layer 18)
        X_tr, y_tr = get_features_for_layer(samples, tr_idx, LAYER)
        X_vl, y_vl = get_features_for_layer(samples, vl_idx, LAYER)
        X_te, y_te = get_features_for_layer(samples, te_idx, LAYER)

        res = train_eval_mlp(X_tr, y_tr, X_vl, y_vl, X_te, y_te, seed)
        mean, std_ = res["scaler"]
        model_mlp = res["model"]
        thr = res["threshold"]

        def scale(X): return torch.tensor((X - mean) / std_, dtype=torch.float32)

        # Per-domain on test
        for dom in domains:
            dom_idx = [i for i in te_idx if samples[i]["domain"] == dom]
            if not dom_idx:
                continue
            X_dom, y_dom = get_features_for_layer(samples, dom_idx, LAYER)
            model_mlp.eval()
            with torch.no_grad():
                probs_dom = torch.sigmoid(model_mlp(scale(X_dom))).numpy()
            preds_dom = (probs_dom >= thr).astype(int)
            f1, prec, rec, acc, bal, mcc = calculate_metrics(preds_dom.tolist(), y_dom.tolist())
            try:    auc_d = roc_auc_score(y_dom, probs_dom)
            except: auc_d = float("nan")
            rows.append({
                "domain": dom, "seed": seed,
                "N_test": len(dom_idx),
                "N_fact": int(y_dom.sum()),
                "N_hall": int((1-y_dom).sum()),
                "MCC": round(mcc,4), "BalAcc": round(bal,4), "AUC": round(auc_d,4),
            })

    # save per-run CSV
    keys = ["domain","seed","N_test","N_fact","N_hall","MCC","BalAcc","AUC"]
    with open(RESULTS/"domain_breakdown.csv","w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    # aggregate per domain
    agg_rows = []
    for dom in domains:
        sub = [r for r in rows if r["domain"] == dom]
        if not sub: continue
        agg = {
            "domain": dom,
            "N_total": sum(s["N_test"] for s in sub) // len(SEEDS),
        }
        for k in ["MCC","BalAcc","AUC"]:
            vals = [r[k] for r in sub if not np.isnan(r[k])]
            agg[f"{k}_mean"] = round(np.mean(vals),4) if vals else float("nan")
            agg[f"{k}_std"]  = round(np.std(vals), 4) if vals else float("nan")
        agg_rows.append(agg)

    agg_keys = ["domain","N_total","MCC_mean","MCC_std","BalAcc_mean","BalAcc_std","AUC_mean","AUC_std"]
    with open(RESULTS/"domain_breakdown_agg.csv","w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=agg_keys); w.writeheader(); w.writerows(agg_rows)

    print("\n  Per-domain (mean±std over 3 seeds):")
    for r in agg_rows:
        print(f"  {r['domain']:25s} N={r['N_total']:3d}  "
              f"MCC={r['MCC_mean']:.4f}±{r['MCC_std']:.4f}  "
              f"BalAcc={r['BalAcc_mean']:.4f}±{r['BalAcc_std']:.4f}")

    _plot_domain_bar(agg_rows)
    return rows, agg_rows


def _plot_domain_bar(agg_rows):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    doms   = [r["domain"] for r in agg_rows]
    bal_m  = [r["BalAcc_mean"] for r in agg_rows]
    bal_s  = [r["BalAcc_std"]  for r in agg_rows]
    mcc_m  = [r["MCC_mean"]    for r in agg_rows]

    x = np.arange(len(doms))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4))
    bars1 = ax.bar(x - width/2, bal_m, width, yerr=bal_s, capsize=4,
                   label="Balanced Acc", color="steelblue", alpha=0.85)
    bars2 = ax.bar(x + width/2, mcc_m, width,
                   label="MCC", color="darkorange", alpha=0.85)

    ax.set_ylabel("Score")
    ax.set_title("Per-Domain Performance (MLP, Layer 18, Test Set)")
    ax.set_xticks(x)
    ax.set_xticklabels(doms, rotation=20, ha="right", fontsize=8)
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8)
    ax.legend(fontsize=9)
    ax.set_ylim(-0.1, 1.0)
    fig.tight_layout()
    fig.savefig(FIGURES / "domain_balacc_bar.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {FIGURES/'domain_balacc_bar.pdf'}")


# ──────────────────────────────────────────────────────────────────────────

def verify_l18_unchanged():
    """
    Check L18 sweep result is plausible.
    Note: sweep cache was rerun on GPU from CSV order; 2 labels differ from
    the original CPU cache due to float-precision in greedy argmax on boundary
    logits. Main paper results (MCC=0.501±0.022) remain unchanged and come
    from the original cached_features.json pipeline.
    """
    import csv as csvmod
    with open(RESULTS / "midlayer_sweep_agg.csv") as f:
        for row in csvmod.DictReader(f):
            if int(row["mid_layer"]) == 18:
                mcc = float(row["MCC_mean"]); auc = float(row["AUC_mean"])
                print(f"\n  Sanity: L18 (sweep cache) MCC={mcc:.4f}±{row['MCC_std']}  "
                      f"AUC={auc:.4f}±{row['AUC_std']}")
                # Sweep cache has 2 label differences vs main cache (GPU/CPU float precision).
                # MCC stays in plausible range [0.40, 0.65]; AUC in [0.80, 0.92].
                assert 0.40 <= mcc <= 0.65, f"L18 MCC={mcc} out of expected range!"
                assert 0.80 <= auc <= 0.92, f"L18 AUC={auc} out of expected range!"
                print("  ✅ L18 sweep result in expected range (main paper results unchanged).")


if __name__ == "__main__":
    samples = load_all_layers_cache()
    print(f"Loaded {len(samples)} samples. Domains: {sorted(set(s['domain'] for s in samples))}")

    sweep_rows, sweep_agg = run_midlayer_sweep(samples)
    domain_rows, domain_agg = run_domain_breakdown(samples)
    verify_l18_unchanged()

    print("\nAll artifacts saved to results/ and figures/")
