"""
================================================================================
NAME GENERATION SCRIPT
CSL 7640: NLU - Assignment 2, Problem 2

Generates names using trained models via autoregressive sampling.
Saves generated names to generated_names/ directory.

Author: B23CS1012
================================================================================
"""

import os
import torch
from models import (CharVocab, VanillaRNN, BidirectionalLSTM, RNNWithAttention,
                    DEVICE, SOS_TOKEN, EOS_TOKEN, PAD_TOKEN)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
GEN_DIR = os.path.join(BASE_DIR, "generated_names")

HIDDEN_SIZE = 128
NUM_LAYERS = 2
EMBEDDING_DIM = 64
NUM_GENERATE = 200


def generate_names(model, vocab, num_names=200, max_len=20, temperature=0.8):
    """Generate names using autoregressive sampling with temperature."""
    model.eval()
    generated = []
    with torch.no_grad():
        for _ in range(num_names):
            current = torch.tensor([[vocab.char2idx[SOS_TOKEN]]]).to(DEVICE)
            hidden = model.init_hidden(1)
            chars = []
            for _ in range(max_len):
                out, hidden = model(current, hidden)
                logits = out[:, -1, :] / temperature
                probs = torch.softmax(logits, dim=-1)
                idx = torch.multinomial(probs, 1).item()
                if idx == vocab.char2idx[EOS_TOKEN]: break
                if idx == vocab.char2idx[PAD_TOKEN]: continue
                c = vocab.idx2char.get(idx, '')
                if c not in [SOS_TOKEN, EOS_TOKEN, PAD_TOKEN]:
                    chars.append(c)
                if isinstance(model, BidirectionalLSTM):
                    current = torch.tensor([[idx]]).to(DEVICE)
                    hidden = None
                else:
                    current = torch.tensor([[idx]]).to(DEVICE)
            name = ''.join(chars).capitalize()
            if len(name) >= 2:
                generated.append(name)
    model.train()
    return generated


def main():
    print("=" * 60)
    print("NAME GENERATION")
    print("=" * 60)

    # Load names and vocab
    names_path = os.path.join(BASE_DIR, "TrainingNames.txt")
    with open(names_path, 'r') as f:
        names = [l.strip() for l in f if l.strip()]
    vocab = CharVocab(names)

    os.makedirs(GEN_DIR, exist_ok=True)

    models_info = [
        ("Vanilla_RNN", VanillaRNN(vocab.vocab_size, EMBEDDING_DIM, HIDDEN_SIZE, NUM_LAYERS)),
        ("BLSTM", BidirectionalLSTM(vocab.vocab_size, EMBEDDING_DIM, HIDDEN_SIZE, NUM_LAYERS)),
        ("Attention_RNN", RNNWithAttention(vocab.vocab_size, EMBEDDING_DIM, HIDDEN_SIZE, NUM_LAYERS)),
    ]

    for model_name, model in models_info:
        model.to(DEVICE)
        weights_path = os.path.join(MODELS_DIR, f"{model_name}.pt")
        if os.path.exists(weights_path):
            model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
        else:
            print(f"  [WARNING] No weights for {model_name}. Run train.py first.")
            continue

        print(f"\n  Generating {NUM_GENERATE} names with {model_name}...")
        generated = generate_names(model, vocab, NUM_GENERATE)

        gen_path = os.path.join(GEN_DIR, f"generated_{model_name}.txt")
        with open(gen_path, 'w') as f:
            for n in generated:
                f.write(n + '\n')
        print(f"  Saved {len(generated)} names to {gen_path}")
        print(f"  Samples: {generated[:10]}")


if __name__ == "__main__":
    main()
