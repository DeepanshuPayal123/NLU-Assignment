"""
================================================================================
EVALUATION SCRIPT
CSL 7640: NLU - Assignment 2, Problem 2, Tasks 2 & 3

Quantitative evaluation:
  - Novelty Rate (% of generated names not in training set)
  - Diversity (unique / total generated names)

Qualitative analysis:
  - Realism assessment, failure modes, representative samples

Saves evaluation plots to plots/ and results to results/.

Author: B23CS1012
================================================================================
"""

import os
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GEN_DIR = os.path.join(BASE_DIR, "generated_names")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


def load_names(filepath):
    """Load names from a text file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return [l.strip() for l in f if l.strip()]


def quantitative_eval(generated, training, model_name):
    """Compute novelty rate and diversity."""
    train_set = set(n.lower() for n in training)
    gen_lower = [n.lower() for n in generated]

    novel = sum(1 for n in gen_lower if n not in train_set)
    novelty_rate = (novel / len(gen_lower) * 100) if gen_lower else 0
    unique = len(set(gen_lower))
    diversity = (unique / len(gen_lower)) if gen_lower else 0

    print(f"\n  {model_name}:")
    print(f"    Generated: {len(generated)}, Novel: {novel} ({novelty_rate:.1f}%), "
          f"Unique: {unique}, Diversity: {diversity:.4f}")

    return {'novelty': novelty_rate, 'diversity': diversity,
            'total': len(generated), 'novel': novel, 'unique': unique}


def qualitative_eval(generated, model_name):
    """Analyze failure modes and name characteristics."""
    print(f"\n  {model_name} - Samples: {generated[:15]}")

    lengths = [len(n) for n in generated]
    failures = []
    for n in generated:
        if re.search(r'(.)\1{2,}', n.lower()): failures.append(f"Repeated: {n}")
        if len(n) < 3: failures.append(f"Short: {n}")
        if len(n) > 15: failures.append(f"Long: {n}")
        if re.search(r'[bcdfghjklmnpqrstvwxyz]{4,}', n.lower()): failures.append(f"Consonants: {n}")

    print(f"    Length: min={min(lengths)}, max={max(lengths)}, avg={np.mean(lengths):.1f}")
    print(f"    Failures: {len(failures)}")
    for f in failures[:5]:
        print(f"      - {f}")

    return lengths, failures


def plot_evaluation(all_metrics, all_lengths, model_names):
    """Generate evaluation comparison plots."""
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Bar chart: novelty & diversity
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Novelty
    novelty = [all_metrics[m]['novelty'] for m in model_names]
    axes[0].bar(model_names, novelty, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    axes[0].set_ylabel('Novelty Rate (%)')
    axes[0].set_title('Novelty Rate Comparison')
    axes[0].set_ylim(0, 110)

    # Diversity
    div = [all_metrics[m]['diversity'] for m in model_names]
    axes[1].bar(model_names, div, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    axes[1].set_ylabel('Diversity')
    axes[1].set_title('Diversity Comparison')
    axes[1].set_ylim(0, 1.15)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'evaluation_comparison.png'), dpi=200)
    plt.close()

    # Length distribution
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, lengths in zip(model_names, all_lengths):
        ax.hist(lengths, bins=range(1, 22), alpha=0.5, label=name, edgecolor='black')
    ax.set_xlabel('Name Length')
    ax.set_ylabel('Count')
    ax.set_title('Name Length Distribution')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'length_distribution.png'), dpi=200)
    plt.close()

    print("\n  Plots saved to plots/")


def main():
    print("=" * 60)
    print("TASKS 2 & 3: EVALUATION")
    print("=" * 60)

    training = load_names(os.path.join(BASE_DIR, "TrainingNames.txt"))
    model_names = ["Vanilla_RNN", "BLSTM", "Attention_RNN"]

    all_metrics = {}
    all_lengths = []

    for name in model_names:
        gen_path = os.path.join(GEN_DIR, f"generated_{name}.txt")
        if not os.path.exists(gen_path):
            print(f"  [WARNING] {gen_path} not found. Run generate.py first.")
            continue
        generated = load_names(gen_path)
        all_metrics[name] = quantitative_eval(generated, training, name)
        lengths, _ = qualitative_eval(generated, name)
        all_lengths.append(lengths)

    if all_metrics:
        plot_evaluation(all_metrics, all_lengths, list(all_metrics.keys()))

    # Save results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "evaluation_results.txt"), 'w') as f:
        f.write(f"{'Model':<20} {'Novelty%':<12} {'Diversity':<12} {'Total':<8} {'Unique':<8}\n")
        f.write("-" * 60 + "\n")
        for name, m in all_metrics.items():
            f.write(f"{name:<20} {m['novelty']:<12.2f} {m['diversity']:<12.4f} "
                    f"{m['total']:<8} {m['unique']:<8}\n")


if __name__ == "__main__":
    main()
