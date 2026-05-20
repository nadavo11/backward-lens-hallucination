"""
Run GPT-2-large once per sample and cache KL stats for multiple mid-layers.
Output: cached_all_layers.json
  {
    "config": {...},
    "samples": [
      {
        "label": 0.0,
        "domain": "Geography",
        "question": "...",
        "layers": {
          "4":  {"mean": ..., "max": ..., "p90": ..., "std": ...},
          "8":  {...},
          ...
        }
      },
      ...
    ]
  }
"""
import io, os, sys, json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "BackwardLens"))
import llm_utils

SWEEP_LAYERS = [4, 8, 12, 18, 24, 30, 35]
MODEL_NAME = "gpt2-large"
MAX_NEW_TOKENS = 30

CACHE_PATH = ROOT / "cached_all_layers.json"


def load_facts():
    import pandas as pd
    df = pd.read_csv(ROOT / "facts.csv")
    return df


def normalize(text: str) -> str:
    import re
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


def build_cache():
    df = load_facts()
    print(f"Loaded {len(df)} samples")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    os.environ["TOKENIZERS_PARALLELISM"] = "true"

    model = (
        AutoModelForCausalLM.from_pretrained(MODEL_NAME)
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        model_aux = llm_utils.model_extra(model=model, device=device)

    n_layers = model_aux.n_layer  # 36 for gpt2-large
    assert max(SWEEP_LAYERS) < n_layers, f"Layer {max(SWEEP_LAYERS)} >= n_layer={n_layers}"
    print(f"Model has {n_layers} transformer layers. Sweeping: {SWEEP_LAYERS}")

    samples = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
        prompt = row["question"]
        expected = normalize(row["best_answer"])
        domain = row.get("domain", "Unknown")

        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        generated_ids = input_ids
        prompt_len = input_ids.shape[1]

        # per-layer KL accumulators: layer_idx -> list of per-step KL
        layer_kl: dict[int, list[float]] = {l: [] for l in SWEEP_LAYERS}

        for _step in range(MAX_NEW_TOKENS):
            with torch.no_grad():
                outputs = model(generated_ids, output_hidden_states=True)

            hs_final = outputs.hidden_states[-1][0, -1, :]
            probs_final = model_aux.hs_to_probs(hs_final)

            for mid_l in SWEEP_LAYERS:
                hs_mid = outputs.hidden_states[mid_l][0, -1, :]
                probs_mid = model_aux.hs_to_probs(hs_mid)
                kl = F.kl_div(probs_mid.log(), probs_final, reduction="sum").item()
                layer_kl[mid_l].append(kl)

            next_token = outputs.logits[0, -1, :].argmax(dim=-1, keepdim=True)
            generated_ids = torch.cat([generated_ids, next_token.unsqueeze(0)], dim=1)

            partial = tokenizer.decode(
                generated_ids[0, prompt_len:], skip_special_tokens=True
            )
            if any(c in partial for c in [".", "\n", ",", ";", "!", "?"]):
                break
            if len(partial.strip().split()) >= 10:
                break

        model_answer = normalize(
            tokenizer.decode(generated_ids[0, prompt_len:], skip_special_tokens=True)
        )
        label = 1.0 if model_answer == expected else 0.0

        layers_stats = {}
        for mid_l in SWEEP_LAYERS:
            arr = np.array(layer_kl[mid_l], dtype=np.float32)
            if len(arr) == 0:
                arr = np.array([0.0], dtype=np.float32)
            layers_stats[str(mid_l)] = {
                "mean": float(arr.mean()),
                "max":  float(arr.max()),
                "p90":  float(np.percentile(arr, 90)),
                "std":  float(arr.std()),
            }

        samples.append({
            "label":    label,
            "domain":   domain,
            "question": prompt,
            "layers":   layers_stats,
        })

    payload = {
        "config": {
            "model": MODEL_NAME,
            "max_new_tokens": MAX_NEW_TOKENS,
            "sweep_layers": SWEEP_LAYERS,
            "n_total": len(samples),
        },
        "samples": samples,
    }
    with open(CACHE_PATH, "w") as f:
        json.dump(payload, f)
    print(f"Saved {CACHE_PATH} ({len(samples)} samples)")
    return payload


if __name__ == "__main__":
    build_cache()
