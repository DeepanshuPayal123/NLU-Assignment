"""
================================================================================
TRAINING SCRIPT
CSL 7640: NLU - Assignment 2, Problem 2, Task 1

Trains all three character-level models (Vanilla RNN, BLSTM, Attention RNN).
Saves models to saved_models/ and loss curves to plots/.

Author: B23CS1012
================================================================================
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from models import (CharVocab, VanillaRNN, BidirectionalLSTM, RNNWithAttention,
                    DEVICE, SOS_TOKEN, EOS_TOKEN, PAD_TOKEN)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_SAVE_DIR = os.path.join(BASE_DIR, "saved_models")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

# Hyperparameters
HIDDEN_SIZE = 128
NUM_LAYERS = 2
EMBEDDING_DIM = 64
LEARNING_RATE = 0.003
BATCH_SIZE = 64
NUM_EPOCHS = 100


class NamesDataset(Dataset):
    """PyTorch Dataset for character-level name sequences."""
    def __init__(self, names, vocab, max_len=25):
        self.vocab = vocab
        self.data = [vocab.encode(n) for n in names if len(vocab.encode(n)) <= max_len]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        enc = self.data[idx]
        return (torch.tensor(enc[:-1], dtype=torch.long),
                torch.tensor(enc[1:], dtype=torch.long))


def collate_fn(batch):
    """Pad sequences to same length in a batch."""
    inputs, targets = zip(*batch)
    max_len = max(len(s) for s in inputs)
    pad_inp = torch.zeros(len(inputs), max_len, dtype=torch.long)
    pad_tgt = torch.zeros(len(targets), max_len, dtype=torch.long)
    for i, (inp, tgt) in enumerate(zip(inputs, targets)):
        pad_inp[i, :len(inp)] = inp
        pad_tgt[i, :len(tgt)] = tgt
    return pad_inp, pad_tgt


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_model(model, dataloader, vocab, model_name):
    """Train a model and return loss history."""
    print(f"\n  Training {model_name}...")
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

    losses = []
    model.train()
    for epoch in range(NUM_EPOCHS):
        epoch_loss, n_batch = 0, 0
        for inp, tgt in dataloader:
            inp, tgt = inp.to(DEVICE), tgt.to(DEVICE)
            optimizer.zero_grad()
            out, _ = model(inp)
            loss = criterion(out.reshape(-1, vocab.vocab_size), tgt.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batch += 1
        scheduler.step()
        avg = epoch_loss / n_batch
        losses.append(avg)
        if (epoch + 1) % 10 == 0:
            print(f"    Epoch [{epoch+1:3d}/{NUM_EPOCHS}] Loss: {avg:.4f}")

    # Save model
    os.makedirs(MODELS_SAVE_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(MODELS_SAVE_DIR, f"{model_name}.pt"))
    print(f"  Model saved: {model_name}.pt")
    return losses


def main():
    print("=" * 60)
    print("TASK-1: MODEL TRAINING")
    print("=" * 60)

    # Load names
    names_path = os.path.join(BASE_DIR, "TrainingNames.txt")
    with open(names_path, 'r') as f:
        names = [line.strip() for line in f if line.strip()]

    vocab = CharVocab(names)
    dataset = NamesDataset(names, vocab)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    print(f"  Vocab size: {vocab.vocab_size}, Dataset: {len(dataset)} names")

    # Create models
    models_info = [
        ("Vanilla_RNN", VanillaRNN(vocab.vocab_size, EMBEDDING_DIM, HIDDEN_SIZE, NUM_LAYERS)),
        ("BLSTM", BidirectionalLSTM(vocab.vocab_size, EMBEDDING_DIM, HIDDEN_SIZE, NUM_LAYERS)),
        ("Attention_RNN", RNNWithAttention(vocab.vocab_size, EMBEDDING_DIM, HIDDEN_SIZE, NUM_LAYERS)),
    ]

    for name, model in models_info:
        model.to(DEVICE)
        print(f"\n  {name}: {count_parameters(model):,} trainable parameters")

    # Train all
    all_losses = {}
    for name, model in models_info:
        all_losses[name] = train_model(model, dataloader, vocab, name)

    # Plot loss curves
    os.makedirs(PLOTS_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, losses in all_losses.items():
        ax.plot(losses, label=name, linewidth=2)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.set_title('Training Loss Curves', fontsize=14, fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'training_loss_curves.png'), dpi=200)
    plt.close()
    print("\n  Loss curves saved to plots/training_loss_curves.png")


if __name__ == "__main__":
    main()
