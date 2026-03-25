"""
================================================================================
SEMANTIC ANALYSIS SCRIPT
CSL 7640: NLU - Assignment 2, Problem 1, Task 3

Performs semantic analysis using trained Word2Vec models:
  1. Top-5 nearest neighbors for selected words
  2. Word analogy experiments (at least 3)

Author: B23CS1012
================================================================================
"""

import os
from gensim.models import Word2Vec

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


def load_models():
    """Load trained CBOW and Skip-gram models."""
    cbow = Word2Vec.load(os.path.join(MODELS_DIR, "cbow_model.model"))
    skipgram = Word2Vec.load(os.path.join(MODELS_DIR, "skipgram_model.model"))
    return cbow, skipgram


def nearest_neighbors(cbow, skipgram):
    """Report top-5 nearest neighbors for selected query words."""
    query_words = ['research', 'student', 'phd', 'exam']

    print("\n--- Top 5 Nearest Neighbors ---")
    results = {}

    for word in query_words:
        results[word] = {}
        print(f"\n  Query: '{word}'")
        for name, model in [("CBOW", cbow), ("Skip-gram", skipgram)]:
            if word in model.wv:
                neighbors = model.wv.most_similar(word, topn=5)
                results[word][name] = neighbors
                print(f"    {name}: {', '.join(f'{w}({s:.3f})' for w, s in neighbors)}")
            else:
                print(f"    {name}: '{word}' not in vocabulary")

    return results


def analogy_experiments(cbow, skipgram):
    """Perform word analogy experiments."""
    print("\n--- Analogy Experiments ---")

    analogies = [
        {'desc': 'UG : BTech :: PG : ?', 'pos': ['btech', 'pg'], 'neg': ['ug']},
        {'desc': 'student : learn :: faculty : ?', 'pos': ['learn', 'faculty'], 'neg': ['student']},
        {'desc': 'department : cse :: engineering : ?', 'pos': ['cse', 'engineering'], 'neg': ['department']},
        {'desc': 'theory : mathematics :: application : ?', 'pos': ['mathematics', 'application'], 'neg': ['theory']},
    ]

    results = {}
    for a in analogies:
        print(f"\n  {a['desc']}")
        results[a['desc']] = {}
        for name, model in [("CBOW", cbow), ("Skip-gram", skipgram)]:
            all_words = a['pos'] + a['neg']
            missing = [w for w in all_words if w not in model.wv]
            if missing:
                print(f"    {name}: Missing words: {missing}")
                continue
            try:
                result = model.wv.most_similar(positive=a['pos'], negative=a['neg'], topn=5)
                results[a['desc']][name] = result
                print(f"    {name}: {', '.join(f'{w}({s:.3f})' for w, s in result)}")
            except Exception as e:
                print(f"    {name}: Error - {e}")

    return results


def main():
    print("=" * 60)
    print("TASK-3: SEMANTIC ANALYSIS")
    print("=" * 60)

    cbow, skipgram = load_models()
    nn_results = nearest_neighbors(cbow, skipgram)
    analogy_results = analogy_experiments(cbow, skipgram)

    # Save results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "semantic_analysis.txt"), 'w') as f:
        f.write("=== Nearest Neighbors ===\n")
        for word, models in nn_results.items():
            f.write(f"\n{word}:\n")
            for model, neighbors in models.items():
                f.write(f"  {model}: {neighbors}\n")
        f.write("\n=== Analogies ===\n")
        for desc, models in analogy_results.items():
            f.write(f"\n{desc}:\n")
            for model, result in models.items():
                f.write(f"  {model}: {result}\n")


if __name__ == "__main__":
    main()
