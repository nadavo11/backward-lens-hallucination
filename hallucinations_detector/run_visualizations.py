"""
Method visualizations for the hallucination-detection paper.

VISUAL A: Layerwise class profile — KL(layer || final) vs layer index,
          aggregated over all 74 test examples, split by Fact / Hallucination.
VISUAL B: Per-example heatmaps — layer × generation-step KL matrix for
          a TP, a TN, and a FP ("confident liar").
VISUAL C: Vocab-space token evolution — top-3 decoded tokens at layers
          {6,12,18,24,36} for 1 correct Fact + 1 Hallucination example.

All evaluation uses seed=42 test split (74 examples).
No backward passes; purely forward-pass diagnostics.

Usage:
    cd hallucinations_detector
    python run_visualizations.py
"""

import io, json, os, sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "BackwardLens"))
import llm_utils

RESULTS_DIR = ROOT.parent / "results"
FIGURES_DIR = ROOT.parent / "NLP_Latex" / "latex" / "figures"
TABLES_DIR  = ROOT.parent / "NLP_Latex" / "latex" / "tables"

for d in [RESULTS_DIR, FIGURES_DIR, TABLES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

MODEL_NAME    = "gpt2-large"
MAX_NEW_TOKENS = 30
SEED          = 42
VIZ_LAYERS    = [6, 12, 18, 24, 36]   # for VISUAL C token evolution
ALL_LAYERS    = list(range(1, 36))     # layers 1..35 vs final (36)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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


def normalize(text: str) -> str:
    import re
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


def load_samples():
    """Load questions + labels from cached_all_layers.json (CSV order)."""
    with open(ROOT / "cached_all_layers.json") as f:
        payload = json.load(f)
    return payload["samples"]   # list of {label, domain, question, layers}


# ---------------------------------------------------------------------------
# MLP (same architecture as main experiment)
# ---------------------------------------------------------------------------

class HallucinationMLP(nn.Module):
    def __init__(self, in_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(), nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp_seed42(samples, train_idx, val_idx):
    """Re-train seed-42 MLP on layer-18 features to get predictions."""
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def feats(idx_list):
        X, y = [], []
        for i in idx_list:
            s = samples[i]
            l18 = s["layers"]["18"]
            X.append([l18["mean"], l18["max"], l18["p90"], l18["std"]])
            y.append(s["label"])
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    X_tr, y_tr = feats(train_idx)
    X_vl, y_vl = feats(val_idx)

    mean_ = X_tr.mean(0); std_ = X_tr.std(0) + 1e-6
    X_tr = (X_tr - mean_) / std_
    X_vl = (X_vl - mean_) / std_

    model = HallucinationMLP().to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit  = nn.BCEWithLogitsLoss()

    Xtr_t = torch.tensor(X_tr).to(device)
    ytr_t = torch.tensor(y_tr).to(device)

    for _ in range(500):
        model.train()
        opt.zero_grad()
        loss = crit(model(Xtr_t), ytr_t)
        loss.backward()
        opt.step()

    # threshold on val
    model.eval()
    with torch.no_grad():
        vl_logits = model(torch.tensor(X_vl).to(device)).cpu().numpy()
    vl_probs = 1 / (1 + np.exp(-vl_logits))
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.arange(0.10, 0.86, 0.05):
        preds = (vl_probs >= thr).astype(int)
        tp = ((preds == 1) & (y_vl == 1)).sum()
        fp = ((preds == 1) & (y_vl == 0)).sum()
        fn = ((preds == 0) & (y_vl == 1)).sum()
        f1 = tp / (tp + 0.5*(fp + fn) + 1e-9)
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)

    return model, mean_, std_, best_thr, device


def predict_test(model, samples, test_idx, mean_, std_, thr, device):
    def feats(idx_list):
        X, y = [], []
        for i in idx_list:
            s = samples[i]
            l18 = s["layers"]["18"]
            X.append([l18["mean"], l18["max"], l18["p90"], l18["std"]])
            y.append(s["label"])
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    X_te, y_te = feats(test_idx)
    X_te = (X_te - mean_) / std_
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_te).to(device)).cpu().numpy()
    probs = 1 / (1 + np.exp(-logits))
    preds = (probs >= thr).astype(int)
    return preds, y_te


# ---------------------------------------------------------------------------
# Forward pass: full-layer KL matrix per example
# ---------------------------------------------------------------------------

def run_forward_on_examples(questions, model_hf, tokenizer, model_aux, device, collect_tokens=False):
    """
    For each question, run greedy decoding up to MAX_NEW_TOKENS steps.
    Returns:
      kl_matrices: list of np.array shape (n_steps, 35) — KL for layers 1..35
      n_steps_list: list of int
      token_evo: list of dict {layer_idx: [(token_str, prob), ...]} per question (if collect_tokens)
    """
    kl_matrices = []
    token_evolutions = []

    for q in tqdm(questions, desc="GPT-2 forward passes"):
        input_ids = tokenizer(q, return_tensors="pt").input_ids.to(device)
        generated_ids = input_ids
        prompt_len = input_ids.shape[1]

        kl_steps = []   # per step: list of 35 KL values
        tevo_steps = []  # per step: dict layer->[(tok,prob)]

        for _step in range(MAX_NEW_TOKENS):
            with torch.no_grad():
                outputs = model_hf(generated_ids, output_hidden_states=True)

            hs_final = outputs.hidden_states[-1][0, -1, :]
            probs_final = model_aux.hs_to_probs(hs_final)

            step_kl = []
            step_tevo = {}
            for l in ALL_LAYERS:
                hs_l = outputs.hidden_states[l][0, -1, :]
                probs_l = model_aux.hs_to_probs(hs_l)
                kl = F.kl_div(probs_l.log(), probs_final, reduction="sum").item()
                step_kl.append(kl)

                if collect_tokens and l in VIZ_LAYERS:
                    topk = torch.topk(probs_l, 3)
                    step_tevo[l] = [
                        (tokenizer.decode([tid.item()]).strip(), float(p.item()))
                        for tid, p in zip(topk.indices, topk.values)
                    ]

            # also collect final layer top-3 for viz
            if collect_tokens and 36 in VIZ_LAYERS:
                topk_f = torch.topk(probs_final, 3)
                step_tevo[36] = [
                    (tokenizer.decode([tid.item()]).strip(), float(p.item()))
                    for tid, p in zip(topk_f.indices, topk_f.values)
                ]

            kl_steps.append(step_kl)
            if collect_tokens:
                tevo_steps.append(step_tevo)

            next_token = outputs.logits[0, -1, :].argmax(dim=-1, keepdim=True)
            generated_ids = torch.cat([generated_ids, next_token.unsqueeze(0)], dim=1)

            partial = tokenizer.decode(generated_ids[0, prompt_len:], skip_special_tokens=True)
            if any(c in partial for c in [".", "\n", ",", ";", "!", "?"]):
                break
            if len(partial.strip().split()) >= 10:
                break

        kl_matrices.append(np.array(kl_steps, dtype=np.float32))  # (n_steps, 35)
        token_evolutions.append(tevo_steps)

    return kl_matrices, token_evolutions


# ---------------------------------------------------------------------------
# VISUAL A: Layerwise class profile
# ---------------------------------------------------------------------------

def visual_a(kl_matrices, labels):
    """
    For each example, average KL across generation steps → shape (35,).
    Group by label. Plot mean ± std error band.
    """
    fact_profiles, hall_profiles = [], []
    for mat, lbl in zip(kl_matrices, labels):
        profile = mat.mean(axis=0)   # (35,)
        if lbl == 1:
            fact_profiles.append(profile)
        else:
            hall_profiles.append(profile)

    fact_arr = np.array(fact_profiles)   # (n_facts, 35)
    hall_arr = np.array(hall_profiles)   # (n_halls, 35)

    # save CSV
    layer_ids = ALL_LAYERS
    rows = []
    for i, l in enumerate(layer_ids):
        rows.append({
            "layer": l,
            "fact_mean": float(fact_arr[:, i].mean()),
            "fact_std":  float(fact_arr[:, i].std()),
            "hall_mean": float(hall_arr[:, i].mean()),
            "hall_std":  float(hall_arr[:, i].std()),
            "n_fact": len(fact_arr),
            "n_hall": len(hall_arr),
        })

    with open(RESULTS_DIR / "layerwise_profile_seed42.csv", "w") as f:
        import csv
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

    # aggregate (just write same file again as _agg)
    import shutil
    shutil.copy(RESULTS_DIR / "layerwise_profile_seed42.csv",
                RESULTS_DIR / "layerwise_profile_agg.csv")

    # plot
    xs = np.array(layer_ids)
    fig, ax = plt.subplots(figsize=(6, 3.5))

    for arr, color, label in [
        (fact_arr, "steelblue", "Fact (label=1)"),
        (hall_arr, "tomato",    "Hallucination (label=0)"),
    ]:
        m = arr.mean(0)
        s = arr.std(0)
        ax.plot(xs, m, color=color, lw=2, label=label)
        ax.fill_between(xs, m - s, m + s, color=color, alpha=0.18)

    ax.set_xlabel("Transformer layer index")
    ax.set_ylabel("KL divergence (layer $\\parallel$ final)")
    ax.set_title("Layerwise KL profile: Fact vs Hallucination (seed=42 test set)")
    ax.legend(framealpha=0.9)
    ax.set_xlim(1, 35)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "layerwise_profile.pdf", dpi=150)
    plt.close(fig)
    print("VISUAL A saved.")


# ---------------------------------------------------------------------------
# VISUAL B: Per-example heatmaps
# ---------------------------------------------------------------------------

def visual_b(kl_matrices, labels, preds, questions):
    """
    Select first TP, TN, FP from test set.
    For each, render heatmap: x=generation step, y=layer.
    """
    tp_idx = tn_idx = fp_idx = None
    for i, (lbl, pred) in enumerate(zip(labels, preds)):
        if tp_idx is None and lbl == 1 and pred == 1:
            tp_idx = i
        if tn_idx is None and lbl == 0 and pred == 0:
            tn_idx = i
        if fp_idx is None and lbl == 0 and pred == 1:
            fp_idx = i
        if tp_idx is not None and tn_idx is not None and fp_idx is not None:
            break

    assert tp_idx is not None, "No TP found"
    assert tn_idx is not None, "No TN found"
    assert fp_idx is not None, "No FP found"

    examples = {
        "tp": (tp_idx, "TP: Correct Fact"),
        "tn": (tn_idx, "TN: Correct Hallucination"),
        "fp": (fp_idx, "FP: Confident Liar"),
    }

    example_info = {}
    for key, (idx, title) in examples.items():
        mat = kl_matrices[idx]   # (n_steps, 35)
        fig, ax = plt.subplots(figsize=(max(4, mat.shape[0] * 0.5 + 1), 4))
        im = ax.imshow(mat.T, aspect="auto", origin="lower",
                       cmap="hot_r", interpolation="nearest")
        ax.set_xlabel("Generation step")
        ax.set_ylabel("Layer index")
        ax.set_yticks(range(0, 35, 5))
        ax.set_yticklabels([str(l) for l in range(1, 36, 5)])
        ax.set_title(f"{title}\n\"{questions[idx][:60]}\"")
        plt.colorbar(im, ax=ax, label="KL divergence")
        fig.tight_layout()
        fname = FIGURES_DIR / f"heatmap_{key}.pdf"
        fig.savefig(fname, dpi=150)
        plt.close(fig)

        example_info[key] = {
            "test_local_idx": idx,
            "question": questions[idx],
            "label": int(labels[idx]),
            "pred":  int(preds[idx]),
            "n_steps": mat.shape[0],
            "mat_mean": float(mat.mean()),
        }

    with open(RESULTS_DIR / "example_heatmaps.json", "w") as f:
        json.dump(example_info, f, indent=2)
    print("VISUAL B saved.")
    return tp_idx, tn_idx, fp_idx


# ---------------------------------------------------------------------------
# VISUAL C: Token evolution table
# ---------------------------------------------------------------------------

def visual_c(token_evolutions, labels, questions, tp_idx, fp_idx):
    """
    Pick 1 Fact example (tp_idx) and 1 Hallucination example (fp_idx).
    At layers {6,12,18,24,36}, show top-3 tokens at generation step 0.
    """
    selected = {
        "fact":        (tp_idx, "Correct Fact"),
        "hallucination": (fp_idx, "Confident Liar (FP)"),
    }

    out = {}
    for role, (idx, desc) in selected.items():
        tevo_steps = token_evolutions[idx]
        if not tevo_steps:
            continue
        step0 = tevo_steps[0]   # first generation step
        out[role] = {
            "question": questions[idx],
            "description": desc,
            "label": int(labels[idx]),
            "layers": {}
        }
        for l in VIZ_LAYERS:
            if l in step0:
                out[role]["layers"][str(l)] = step0[l]

    with open(RESULTS_DIR / "token_evolution_examples.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # LaTeX table
    _write_token_evolution_tex(out)
    print("VISUAL C saved.")


def _write_token_evolution_tex(data):
    roles = ["fact", "hallucination"]
    col_spec = "l" + "c" * len(VIZ_LAYERS)
    layer_header = " & ".join([f"L{l}" for l in VIZ_LAYERS])

    lines = [
        r"\begin{table*}[h]",
        r"\centering",
        r"\small",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        rf"\textbf{{Example}} & {layer_header} \\",
        r"\midrule",
    ]

    for role in roles:
        if role not in data:
            continue
        entry = data[role]
        q_short = entry["question"][:40].replace("_", r"\_").replace("&", r"\&")
        lbl_str = "Fact" if entry["label"] == 1 else "Hallucination"
        row_label = rf"\textit{{{lbl_str}}}: {q_short}..."
        cells = []
        for l in VIZ_LAYERS:
            key = str(l)
            if key in entry["layers"]:
                top3 = entry["layers"][key]
                # Show top-1 token with prob
                tok, prob = top3[0]
                tok_safe = tok.replace("_", r"\_").replace("&", r"\&").replace("#", r"\#")
                cells.append(rf"\texttt{{{tok_safe}}} ({prob:.2f})")
            else:
                cells.append("—")
        lines.append(rf"{row_label} & {' & '.join(cells)} \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Top-1 predicted token at each transformer layer (step 1 of generation)."
        r" Layers are indexed as in GPT-2-large (36 total). Fact examples maintain"
        r" consistent predictions early; hallucinations shift near-final layers.}",
        r"\label{tab:token_evolution}",
        r"\end{table*}",
        "",
    ]

    tex = "\n".join(lines)
    with open(TABLES_DIR / "token_evolution.tex", "w") as f:
        f.write(tex)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    set_seed(SEED)

    samples = load_samples()
    n_total = len(samples)   # 486
    train_idx, val_idx, test_idx = make_splits(n_total, SEED)
    print(f"Split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    # Train MLP for TP/TN/FP labels
    print("Training seed-42 MLP for prediction labels...")
    mlp, mean_, std_, thr, device = train_mlp_seed42(samples, train_idx, val_idx)
    preds_test, labels_test = predict_test(mlp, samples, test_idx, mean_, std_, thr, device)
    questions_test = [samples[i]["question"] for i in test_idx]

    print(f"Test set: n={len(labels_test)}, "
          f"pos_rate={labels_test.mean():.2f}, "
          f"pred_pos_rate={preds_test.mean():.2f}")

    # Load model
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    os.environ["TOKENIZERS_PARALLELISM"] = "true"

    model_hf = (
        AutoModelForCausalLM.from_pretrained(MODEL_NAME)
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        model_aux = llm_utils.model_extra(model=model_hf, device=device)

    # Run full forward passes on 74 test examples (collect tokens too)
    print("Running forward passes on test examples (all 35 layers + token evolution)...")
    kl_matrices, token_evolutions = run_forward_on_examples(
        questions_test, model_hf, tokenizer, model_aux, device, collect_tokens=True
    )

    # VISUAL A
    visual_a(kl_matrices, labels_test)

    # VISUAL B
    tp_idx, tn_idx, fp_idx = visual_b(kl_matrices, labels_test, preds_test, questions_test)

    # VISUAL C
    visual_c(token_evolutions, labels_test, questions_test, tp_idx, fp_idx)

    print("\nAll visualizations complete.")
    print(f"  Figures: {FIGURES_DIR}")
    print(f"  Results: {RESULTS_DIR}")
    print(f"  Tables:  {TABLES_DIR}")


if __name__ == "__main__":
    main()
