"""
================================================================================
VISUALIZATION SCRIPT
CSL 7640: NLU - Assignment 2, Problem 1, Task 4

Generates visualizations of word embeddings:
  1. WordCloud of corpus word frequencies
  2. PCA projections (CBOW and Skip-gram)
  3. t-SNE projections (CBOW and Skip-gram)

Saves all plots to visualizations/ directory.

Author: B23CS1012
================================================================================
"""

import os
import warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter
from gensim.models import Word2Vec
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from wordcloud import WordCloud

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
VIS_DIR = os.path.join(BASE_DIR, "visualizations")
CORPUS_PATH = os.path.join(VIS_DIR, "corpus.txt")


def load_word_freq():
    """Load corpus and compute word frequencies."""
    tokens = []
    with open(CORPUS_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            tokens.extend(line.strip().split())
    return Counter(tokens)


def generate_wordcloud(word_freq):
    """Generate and save WordCloud visualization."""
    wc = WordCloud(width=1200, height=600, background_color='white',
                   max_words=150, colormap='viridis',
                   contour_width=2, contour_color='steelblue')
    wc.generate_from_frequencies(word_freq)

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    ax.set_title('WordCloud: IIT Jodhpur Corpus', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, 'wordcloud.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  WordCloud saved.")


def visualize_embeddings(model, model_name):
    """Generate PCA and t-SNE plots for a model."""
    word_groups = {
        'Academic Programs': ['btech', 'mtech', 'phd', 'undergraduate', 'postgraduate',
                              'doctoral', 'degree', 'diploma', 'semester', 'course'],
        'Departments':       ['cse', 'electrical', 'mechanical', 'physics', 'chemistry',
                              'mathematics', 'civil', 'bioscience', 'engineering', 'department'],
        'Research':          ['research', 'publication', 'journal', 'conference', 'paper',
                              'project', 'thesis', 'innovation', 'technology', 'patent'],
        'Campus Life':       ['student', 'faculty', 'campus', 'hostel', 'library',
                              'examination', 'grade', 'attendance', 'curriculum', 'academic'],
    }
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']

    words, word_colors, word_gids = [], [], []
    for gid, (gname, gwords) in enumerate(word_groups.items()):
        for w in gwords:
            if w in model.wv:
                words.append(w)
                word_colors.append(colors[gid])
                word_gids.append(gid)

    if len(words) < 5:
        print(f"  Not enough words for {model_name}. Skipping.")
        return

    vectors = np.array([model.wv[w] for w in words])
    group_names = list(word_groups.keys())

    # PCA
    pca = PCA(n_components=2, random_state=42)
    pca_r = pca.fit_transform(vectors)
    fig, ax = plt.subplots(figsize=(12, 9))
    for gid, gname in enumerate(group_names):
        mask = [i for i, g in enumerate(word_gids) if g == gid]
        if mask:
            ax.scatter(pca_r[mask, 0], pca_r[mask, 1], c=colors[gid], label=gname,
                       s=120, alpha=0.8, edgecolors='white', linewidth=1.5)
            for idx in mask:
                ax.annotate(words[idx], (pca_r[idx, 0], pca_r[idx, 1]),
                            fontsize=9, fontweight='bold', xytext=(5, 5), textcoords='offset points')
    ax.set_title(f'PCA — {model_name}', fontsize=16, fontweight='bold')
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, f'pca_{model_name.lower().replace("-","")}.png'), dpi=200)
    plt.close()

    # t-SNE
    perp = min(5, len(words) - 1)
    tsne = TSNE(n_components=2, random_state=42, perplexity=perp, max_iter=1000)
    tsne_r = tsne.fit_transform(vectors)
    fig, ax = plt.subplots(figsize=(12, 9))
    for gid, gname in enumerate(group_names):
        mask = [i for i, g in enumerate(word_gids) if g == gid]
        if mask:
            ax.scatter(tsne_r[mask, 0], tsne_r[mask, 1], c=colors[gid], label=gname,
                       s=120, alpha=0.8, edgecolors='white', linewidth=1.5)
            for idx in mask:
                ax.annotate(words[idx], (tsne_r[idx, 0], tsne_r[idx, 1]),
                            fontsize=9, fontweight='bold', xytext=(5, 5), textcoords='offset points')
    ax.set_title(f't-SNE — {model_name}', fontsize=16, fontweight='bold')
    ax.set_xlabel('Dim 1'); ax.set_ylabel('Dim 2')
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, f'tsne_{model_name.lower().replace("-","")}.png'), dpi=200)
    plt.close()

    print(f"  PCA & t-SNE saved for {model_name}.")


def main():
    os.makedirs(VIS_DIR, exist_ok=True)
    print("=" * 60)
    print("TASK-4: VISUALIZATION")
    print("=" * 60)

    word_freq = load_word_freq()
    generate_wordcloud(word_freq)

    cbow = Word2Vec.load(os.path.join(MODELS_DIR, "cbow_model.model"))
    skipgram = Word2Vec.load(os.path.join(MODELS_DIR, "skipgram_model.model"))

    visualize_embeddings(cbow, "CBOW")
    visualize_embeddings(skipgram, "Skip-gram")

    print("\nAll visualizations saved to visualizations/")


if __name__ == "__main__":
    main()
