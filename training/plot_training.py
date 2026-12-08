"""Plot training progress and the before/after test scores.

    python training/plot_training.py                                   # reads models/gemma4-e2b-etl-lora/metrics.jsonl
    python training/plot_training.py --metrics path/to/metrics.jsonl --out plots

Writes, into the output folder:
  training_curves.png  loss and token accuracy against optimizer step (training: raw + smoothed, validation: markers)
  test_comparison.png  base model vs fine-tuned accuracy on "Testing Data", overall and by intent
                       (needs "Testing Data/score_base.json" and "Testing Data/score_model.json" from score_model.py)

metrics.jsonl is written live by training/train_lora.py, so this can be run while training is still going.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INDIGO, PINK, GRAY = "#4f46e5", "#db2777", "#9ca3af"


def read_metrics(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a half-written last line while training is running
    return rows


def smooth(values: List[float], window: int) -> List[float]:
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1): i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def plot_training(rows: List[Dict[str, Any]], out: Path) -> Path:
    train = [r for r in rows if "loss" in r]
    val = [r for r in rows if "eval_loss" in r]
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, key_train, key_val, title, ylabel in (
            (ax_loss, "loss", "eval_loss", "Loss", "cross-entropy on assistant tokens"),
            (ax_acc, "train_token_accuracy", "eval_token_accuracy", "Token accuracy", "share of assistant tokens exactly right")):
        points = [r for r in train if key_train in r]
        if points:
            steps, values = [r["step"] for r in points], [r[key_train] for r in points]
            ax.plot(steps, values, color=INDIGO, alpha=0.22, linewidth=1)
            ax.plot(steps, smooth(values, 10), color=INDIGO, linewidth=2, label="training (smoothed)")
        vpoints = [r for r in val if key_val in r]
        if vpoints:
            ax.plot([r["step"] for r in vpoints], [r[key_val] for r in vpoints], color=PINK, marker="o",
                    linewidth=2, markersize=5, label="validation")
        epochs = sorted({int(r["epoch"]) for r in rows if r.get("epoch")})
        for e in epochs[1:]:
            first = next((r["step"] for r in rows if r.get("epoch") and r["epoch"] >= e), None)
            if first:
                ax.axvline(first, color=GRAY, linestyle=":", linewidth=1)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("optimizer step")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend()
        if "loss" in key_train:
            ax.set_yscale("log")
    fig.suptitle("Gemma 4 E2B ETL LoRA: training progress", fontsize=13)
    fig.tight_layout()
    path = out / "training_curves.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_comparison(base_path: Path, tuned_path: Path, out: Path) -> Path:
    base, tuned = (json.loads(p.read_text(encoding="utf-8"))["summary"] for p in (base_path, tuned_path))
    labels = ["overall"] + list(base["by_intent"])
    get = lambda s, k: (s["overall"] if k == "overall" else s["by_intent"][k])["accuracy"] or 0  # noqa: E731
    xs = range(len(labels))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar([x - 0.2 for x in xs], [100 * get(base, k) for k in labels], 0.4, color=GRAY, label="base Gemma 4 E2B")
    ax.bar([x + 0.2 for x in xs], [100 * get(tuned, k) for k in labels], 0.4, color=INDIGO, label="fine-tuned (+LoRA)")
    for x, k in zip(xs, labels):
        for dx, s in ((-0.2, base), (0.2, tuned)):
            ax.text(x + dx, 100 * get(s, k) + 1, f"{100 * get(s, k):.0f}%", ha="center", fontsize=9)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("correct on the held-out test set (%)")
    n = base["overall"]["n"]
    ax.set_title(f"Test accuracy, base vs fine-tuned ({n} requests)", fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = out / "test_comparison.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics", default="models/gemma4-e2b-etl-lora/metrics.jsonl")
    parser.add_argument("--test-dir", default="Testing Data")
    parser.add_argument("--out", default="plots")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if Path(args.metrics).is_file():
        print("wrote", plot_training(read_metrics(Path(args.metrics)), out))
    else:
        print(f"no training metrics at {args.metrics} yet")
    base, tuned = Path(args.test_dir) / "score_base.json", Path(args.test_dir) / "score_model.json"
    if base.is_file() and tuned.is_file():
        print("wrote", plot_comparison(base, tuned, out))
    else:
        print("test comparison needs score_base.json and score_model.json in", args.test_dir)


if __name__ == "__main__":
    main()
