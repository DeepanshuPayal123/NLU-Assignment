"""
================================================================================
PREPROCESSING SCRIPT
CSL 7640: NLU - Assignment 2, Problem 1, Task 1

Preprocesses the raw scraped data into a clean tokenized corpus:
  (i)   Boilerplate text removal
  (ii)  Tokenization (sentence + word level)
  (iii) Lowercasing
  (iv)  Stopword and punctuation removal

Saves the cleaned corpus to visualizations/corpus.txt

Author: B23CS1012
================================================================================
"""

import os
import re
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from collections import Counter

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_DIR = os.path.join(BASE_DIR, "raw_data")
VIS_DIR = os.path.join(BASE_DIR, "visualizations")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


def preprocess_text(text):
    """
    Preprocesses raw text:
      (i)   Remove boilerplate, URLs, emails, formatting artifacts
      (ii)  Tokenize into sentences, then words
      (iii) Lowercase
      (iv)  Remove stopwords, non-alpha tokens, single-char tokens
    Returns list of tokenized sentences (each = list of words).
    """
    # (i) Remove boilerplate
    text = re.sub(r'http[s]?://\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'©.*?reserved', '', text, flags=re.I)
    text = re.sub(r'\d{4}-\d{2}-\d{2}', '', text)
    text = re.sub(r'Click here|Download file|Read more|View All', '', text, flags=re.I)

    boilerplate = [
        r'Important links.*?Intranet Links', r'Copyright.*?IIT Jodhpur',
        r'CCCD @ IITJ', r'NCCR Portal', r'Web Policy',
        r'Web Information Manager', r'CERT-IN',
        r'For any comments.*?WIM', r'N\.H\. 62.*?India',
    ]
    for pattern in boilerplate:
        text = re.sub(pattern, '', text, flags=re.I | re.DOTALL)

    # (iii) Lowercase
    text = text.lower()

    # (iv) Keep only letters and basic punctuation
    text = re.sub(r'[^a-z\s\.\,\;\:]', ' ', text)
    text = re.sub(r'\.{2,}', '.', text)
    text = re.sub(r'\s+', ' ', text)

    # (ii) Tokenize
    sentences = sent_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokenized = []

    for sent in sentences:
        tokens = word_tokenize(sent)
        tokens = [t for t in tokens if t.isalpha() and len(t) > 1 and t not in stop_words]
        if len(tokens) >= 2:
            tokenized.append(tokens)

    return tokenized


def load_raw_documents():
    """Loads all raw text files from raw_data/ directory."""
    documents = []
    if not os.path.exists(RAW_DATA_DIR):
        print(f"  [WARNING] raw_data/ not found. Run data_collection.py first.")
        return documents
    for fname in sorted(os.listdir(RAW_DATA_DIR)):
        if fname.endswith('.txt'):
            with open(os.path.join(RAW_DATA_DIR, fname), 'r', encoding='utf-8') as f:
                documents.append(f.read())
    return documents


def compute_statistics(tokenized_corpus, num_docs):
    """Reports dataset statistics and returns word frequency counter."""
    all_tokens = [t for sent in tokenized_corpus for t in sent]
    vocab = set(all_tokens)
    word_freq = Counter(all_tokens)

    print(f"\n--- Dataset Statistics ---")
    print(f"  Documents:   {num_docs}")
    print(f"  Sentences:   {len(tokenized_corpus)}")
    print(f"  Tokens:      {len(all_tokens)}")
    print(f"  Vocabulary:  {len(vocab)}")
    print(f"  Top 15 words:")
    for w, c in word_freq.most_common(15):
        print(f"    {w:20s} -> {c}")

    # Save statistics
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "corpus_statistics.txt"), 'w') as f:
        f.write(f"Documents: {num_docs}\n")
        f.write(f"Sentences: {len(tokenized_corpus)}\n")
        f.write(f"Tokens: {len(all_tokens)}\n")
        f.write(f"Vocabulary: {len(vocab)}\n")
        f.write(f"\nTop 50 words:\n")
        for w, c in word_freq.most_common(50):
            f.write(f"  {w}: {c}\n")

    return word_freq


def run_preprocessing():
    """Main preprocessing pipeline."""
    print("=" * 60)
    print("TASK-1: PREPROCESSING")
    print("=" * 60)

    documents = load_raw_documents()
    if not documents:
        print("No documents found!")
        return [], Counter()

    print(f"\nLoaded {len(documents)} raw documents")
    print("Preprocessing corpus...")

    all_tokenized = []
    for doc in documents:
        all_tokenized.extend(preprocess_text(doc))

    # Save cleaned corpus
    os.makedirs(VIS_DIR, exist_ok=True)
    corpus_path = os.path.join(VIS_DIR, "corpus.txt")
    with open(corpus_path, 'w', encoding='utf-8') as f:
        for sent in all_tokenized:
            f.write(' '.join(sent) + '\n')
    print(f"  Corpus saved to: {corpus_path}")

    word_freq = compute_statistics(all_tokenized, len(documents))
    return all_tokenized, word_freq


if __name__ == "__main__":
    run_preprocessing()
