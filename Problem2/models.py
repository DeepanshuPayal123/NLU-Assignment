"""
================================================================================
MODEL DEFINITIONS
CSL 7640: NLU - Assignment 2, Problem 2, Task 1

Defines three character-level name generation models (from scratch):
  1. Vanilla RNN
  2. Bidirectional LSTM (BLSTM)
  3. RNN with Bahdanau Attention

Author: B23CS1012
================================================================================
"""

import torch
import torch.nn as nn

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Special tokens
SOS_TOKEN = '<SOS>'
EOS_TOKEN = '<EOS>'
PAD_TOKEN = '<PAD>'


# ===========================================================================
# Character Vocabulary
# ===========================================================================
class CharVocab:
    """Character-level vocabulary with special tokens."""
    def __init__(self, names):
        chars = set()
        for name in names:
            chars.update(name.lower())
        self.char2idx = {PAD_TOKEN: 0, SOS_TOKEN: 1, EOS_TOKEN: 2}
        for i, c in enumerate(sorted(chars)):
            self.char2idx[c] = i + 3
        self.idx2char = {v: k for k, v in self.char2idx.items()}
        self.vocab_size = len(self.char2idx)

    def encode(self, name):
        return ([self.char2idx[SOS_TOKEN]] +
                [self.char2idx.get(c, 0) for c in name.lower()] +
                [self.char2idx[EOS_TOKEN]])

    def decode(self, indices):
        chars = []
        for idx in indices:
            c = self.idx2char.get(idx, '')
            if c == EOS_TOKEN: break
            if c not in [SOS_TOKEN, PAD_TOKEN]: chars.append(c)
        return ''.join(chars).capitalize()


# ===========================================================================
# Model 1: Vanilla RNN
# ===========================================================================
class VanillaRNN(nn.Module):
    """
    Vanilla RNN for character-level name generation.
    Architecture: Embedding -> RNN -> Linear
    """
    def __init__(self, vocab_size, embedding_dim, hidden_size, num_layers, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.rnn = nn.RNN(embedding_dim, hidden_size, num_layers,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        emb = self.dropout(self.embedding(x))
        out, hidden = self.rnn(emb, hidden)
        return self.fc(self.dropout(out)), hidden

    def init_hidden(self, batch_size):
        return torch.zeros(self.num_layers, batch_size, self.hidden_size).to(DEVICE)


# ===========================================================================
# Model 2: Bidirectional LSTM
# ===========================================================================
class BidirectionalLSTM(nn.Module):
    """
    BLSTM for character-level name generation.
    Architecture: Embedding -> BiLSTM -> Linear
    Output dim = 2*hidden_size due to bidirectional concatenation.
    """
    def __init__(self, vocab_size, embedding_dim, hidden_size, num_layers, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_size, num_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, x, hidden=None):
        emb = self.dropout(self.embedding(x))
        out, hidden = self.lstm(emb, hidden)
        return self.fc(self.dropout(out)), hidden

    def init_hidden(self, batch_size):
        h = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size).to(DEVICE)
        c = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size).to(DEVICE)
        return (h, c)


# ===========================================================================
# Model 3: RNN with Bahdanau Attention
# ===========================================================================
class AttentionLayer(nn.Module):
    """Bahdanau additive attention: score = v^T tanh(W1*h_t + W2*h_s)"""
    def __init__(self, hidden_size):
        super().__init__()
        self.W1 = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W2 = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, query, keys):
        scores = self.v(torch.tanh(self.W1(query) + self.W2(keys)))
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(weights * keys, dim=1, keepdim=True)
        return context, weights


class RNNWithAttention(nn.Module):
    """
    GRU + Bahdanau Attention for character-level name generation.
    Architecture: Embedding -> GRU(input+context) -> Attention -> Linear
    """
    def __init__(self, vocab_size, embedding_dim, hidden_size, num_layers, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(embedding_dim + hidden_size, hidden_size, num_layers,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.attention = AttentionLayer(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, x, hidden=None):
        batch_size, seq_len = x.size()
        if hidden is None:
            hidden = self.init_hidden(batch_size)

        emb = self.dropout(self.embedding(x))
        all_outputs, all_hidden = [], []
        context = torch.zeros(batch_size, 1, self.hidden_size).to(DEVICE)

        for t in range(seq_len):
            inp = torch.cat([emb[:, t:t+1, :], context], dim=2)
            out, hidden = self.gru(inp, hidden)
            all_hidden.append(out)
            if len(all_hidden) > 1:
                prev = torch.cat(all_hidden[:-1], dim=1)
                context, _ = self.attention(out, prev)
            else:
                context = torch.zeros(batch_size, 1, self.hidden_size).to(DEVICE)
            combined = torch.cat([out, context], dim=2)
            all_outputs.append(self.fc(self.dropout(combined)))

        return torch.cat(all_outputs, dim=1), hidden

    def init_hidden(self, batch_size):
        return torch.zeros(self.num_layers, batch_size, self.hidden_size).to(DEVICE)
