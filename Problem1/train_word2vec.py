"""
================================================================================
WORD2VEC TRAINING SCRIPT
CSL 7640: NLU - Assignment 2, Problem 1, Task 2

Trains Word2Vec models (CBOW and Skip-gram) with hyperparameter experiments:
  (i)   Embedding dimensions: [50, 100, 200]
  (ii)  Context window sizes: [3, 5, 7]
  (iii) Negative samples: [5, 10, 15]

Saves trained models to models/ directory.

Author: B23CS1012
================================================================================
"""

import os
import numpy as np
from gensim.models import Word2Vec

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CORPUS_PATH = os.path.join(BASE_DIR, "visualizations", "corpus.txt")


def load_corpus():
    """Loads tokenized corpus from file."""
    corpus = []
    with open(CORPUS_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            tokens = line.strip().split()
            if len(tokens) >= 2:
                corpus.append(tokens)
    return corpus


def compute_avg_similarity(model):
    """Compute average top-1 similarity for first 100 vocab words."""
    vocab_words = list(model.wv.key_to_index.keys())[:100]
    sims = []
    for w in vocab_words:
        neighbors = model.wv.most_similar(w, topn=1)
        if neighbors:
            sims.append(model.wv.similarity(w, neighbors[0][0]))
    return np.mean(sims) if sims else 0.0


def run_experiments(corpus):
    """Run hyperparameter experiments and return results."""
    print("\n--- Hyperparameter Experiments ---")

    dims = [50, 100, 200]
    windows = [3, 5, 7]
    negatives = [5, 10, 15]
    epochs = 100
    min_count = 2

    results = []

    # Experiment 1: Varying Embedding Dimensions
    print("\nExp 1: Varying Embedding Dimensions (window=5, neg=10)")
    for dim in dims:
        for name, sg in [("CBOW", 0), ("Skip-gram", 1)]:
            m = Word2Vec(corpus, vector_size=dim, window=5, min_count=min_count,
                         sg=sg, negative=10, epochs=epochs, workers=4, seed=42)
            sim = compute_avg_similarity(m)
            results.append({'model': name, 'dim': dim, 'window': 5, 'neg': 10, 'sim': sim})
            print(f"  {name:10s} | dim={dim:3d} | sim={sim:.4f}")

    # Experiment 2: Varying Window Size
    print("\nExp 2: Varying Window Size (dim=100, neg=10)")
    for win in windows:
        for name, sg in [("CBOW", 0), ("Skip-gram", 1)]:
            m = Word2Vec(corpus, vector_size=100, window=win, min_count=min_count,
                         sg=sg, negative=10, epochs=epochs, workers=4, seed=42)
            sim = compute_avg_similarity(m)
            results.append({'model': name, 'dim': 100, 'window': win, 'neg': 10, 'sim': sim})
            print(f"  {name:10s} | window={win} | sim={sim:.4f}")

    # Experiment 3: Varying Negative Samples
    print("\nExp 3: Varying Negative Samples (dim=100, window=5)")
    for neg in negatives:
        for name, sg in [("CBOW", 0), ("Skip-gram", 1)]:
            m = Word2Vec(corpus, vector_size=100, window=5, min_count=min_count,
                         sg=sg, negative=neg, epochs=epochs, workers=4, seed=42)
            sim = compute_avg_similarity(m)
            results.append({'model': name, 'dim': 100, 'window': 5, 'neg': neg, 'sim': sim})
            print(f"  {name:10s} | neg={neg:2d} | sim={sim:.4f}")

    return results


def train_final_models(corpus):
    """Train final CBOW and Skip-gram models with best config."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("\n--- Training Final Models (dim=100, window=5, neg=10) ---")

    cbow = Word2Vec(corpus, vector_size=100, window=5, min_count=2,
                    sg=0, negative=10, epochs=100, workers=4, seed=42)
    cbow.save(os.path.join(MODELS_DIR, "cbow_model.model"))
    print(f"  CBOW saved. Vocab size: {len(cbow.wv)}")

    skipgram = Word2Vec(corpus, vector_size=100, window=5, min_count=2,
                        sg=1, negative=10, epochs=100, workers=4, seed=42)
    skipgram.save(os.path.join(MODELS_DIR, "skipgram_model.model"))
    print(f"  Skip-gram saved. Vocab size: {len(skipgram.wv)}")

    return cbow, skipgram


def main():
    print("=" * 60)
    print("TASK-2: MODEL TRAINING")
    print("=" * 60)

    corpus = load_corpus()
    print(f"Loaded corpus: {len(corpus)} sentences")

    results = run_experiments(corpus)

    # Save experiment results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "experiment_results.txt"), 'w') as f:
        f.write(f"{'Model':<12} {'Dim':<6} {'Window':<8} {'Neg':<6} {'Sim':<10}\n")
        f.write("-" * 45 + "\n")
        for r in results:
            f.write(f"{r['model']:<12} {r['dim']:<6} {r['window']:<8} {r['neg']:<6} {r['sim']:<10.4f}\n")

    cbow, skipgram = train_final_models(corpus)
    return cbow, skipgram


if __name__ == "__main__":
    main()
