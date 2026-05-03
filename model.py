"""
ISY503 Assessment 3 – Sentiment Analysis NLP Project
Author: Tayab Din Memon
Dataset: Amazon Product Reviews (Blitzer et al., Multi-Domain Sentiment Dataset)
Model: LSTM-based Neural Network for binary sentiment classification
"""

import os
import re
import string
import pickle
import numpy as np
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ─── Reproducibility ──────────────────────────────────────────────────────────
torch.manual_seed(42)
np.random.seed(42)

# ─── Constants ────────────────────────────────────────────────────────────────
VOCAB_SIZE   = 10000
MAX_LEN      = 200
EMBED_DIM    = 128
HIDDEN_DIM   = 256
NUM_LAYERS   = 2
DROPOUT      = 0.5
BATCH_SIZE   = 64
EPOCHS       = 5
LR           = 0.001
TRAIN_SPLIT  = 0.8
VAL_SPLIT    = 0.1  # remaining 0.1 = test


# ─── 1. Data loading ──────────────────────────────────────────────────────────

def load_reviews_from_folder(folder_path, label):
    """Load all .review files and parse positive/negative examples."""
    reviews, labels = [], []
    for fname in os.listdir(folder_path):
        if not fname.endswith('.review'):
            continue
        fpath = os.path.join(folder_path, fname)
        with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        # Each review is wrapped in <review_text>...</review_text>
        # and rated <rating>...</rating>
        texts   = re.findall(r'<review_text>(.*?)</review_text>', content, re.DOTALL)
        ratings = re.findall(r'<rating>(.*?)</rating>', content, re.DOTALL)
        for text, rating in zip(texts, ratings):
            try:
                r = float(rating.strip())
            except ValueError:
                continue
            # ethical note: we re-label based on actual numeric rating
            # rather than trusting the folder label alone (addresses bias)
            if r >= 4.0:
                lbl = 1  # positive
            elif r <= 2.0:
                lbl = 0  # negative
            else:
                continue  # neutral reviews excluded (ambiguous)
            reviews.append(text.strip())
            labels.append(lbl)
    return reviews, labels


def load_dataset(data_dir):
    """
    Load positive and negative reviews from the multi-domain dataset.
    Falls back to synthetic data if the dataset is not present.
    """
    pos_files = []
    neg_files = []

    # Try to find .review files anywhere under data_dir
    for root, dirs, files in os.walk(data_dir):
        for f in files:
            if f == 'positive.review':
                pos_files.append(os.path.join(root, f))
            elif f == 'negative.review':
                neg_files.append(os.path.join(root, f))

    if not pos_files and not neg_files:
        print("[INFO] Dataset not found – using synthetic demo data.")
        return _synthetic_data()

    reviews, labels = [], []
    for path in pos_files:
        r, l = load_reviews_from_folder(os.path.dirname(path), 1)
        reviews.extend(r); labels.extend(l)
    for path in neg_files:
        r, l = load_reviews_from_folder(os.path.dirname(path), 0)
        reviews.extend(r); labels.extend(l)

    print(f"[INFO] Loaded {len(reviews)} reviews from dataset.")
    return reviews, labels


def _synthetic_data():
    """
    Synthetic dataset used when the Amazon dataset is unavailable.
    Covers a range of positive and negative sentiments.
    """
    positives = [
        "This product is absolutely amazing and I love it",
        "Excellent quality, highly recommend to everyone",
        "Best purchase I have ever made, works perfectly",
        "Fantastic item, fast shipping, very happy",
        "Outstanding product exceeded all my expectations",
        "Great value for money, will buy again",
        "Superb build quality and great customer service",
        "Very satisfied with this purchase, five stars",
        "Works exactly as described, no complaints at all",
        "Brilliant product, my whole family enjoys it",
        "Impressed by the quality and durability of this item",
        "Exactly what I needed, delivered on time",
        "Perfect gift, recipient was very pleased",
        "High quality materials and excellent craftsmanship",
        "Very happy with my purchase, would recommend",
    ] * 60

    negatives = [
        "Terrible product, broke after one day of use",
        "Complete waste of money, very disappointed",
        "Worst purchase I have ever made in my life",
        "Does not work as advertised, very misleading",
        "Poor quality and arrived completely damaged",
        "Would not recommend this to anyone at all",
        "Absolute rubbish, returned it immediately",
        "Very disappointed with this product overall",
        "Stopped working after a week, useless item",
        "Cheap materials that fell apart very quickly",
        "Misleading description, nothing like the photos",
        "Customer service was awful and unhelpful",
        "Broke on first use, total waste of money",
        "Would give zero stars if I could honestly",
        "Awful experience from start to finish sadly",
    ] * 60

    reviews = positives + negatives
    labels  = [1] * len(positives) + [0] * len(negatives)
    # Shuffle
    idx = np.random.permutation(len(reviews))
    return [reviews[i] for i in idx], [labels[i] for i in idx]


# ─── 2. Text preprocessing ────────────────────────────────────────────────────

def clean_text(text):
    """
    Clean review text:
    - lowercase
    - remove URLs, HTML tags
    - remove punctuation and digits
    - strip extra whitespace
    Ethical note: no stemming applied to preserve sentiment-bearing words.
    """
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)   # remove URLs
    text = re.sub(r'<.*?>', '', text)                    # remove HTML tags
    text = re.sub(r'[^a-z\s]', ' ', text)               # keep only letters
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tokenize(text):
    return text.split()


def outlier_removal(reviews, labels, min_len=5, max_len=500):
    """Remove reviews that are too short (noise) or too long (outliers)."""
    filtered_r, filtered_l = [], []
    for r, l in zip(reviews, labels):
        words = tokenize(r)
        if min_len <= len(words) <= max_len:
            filtered_r.append(r)
            filtered_l.append(l)
    print(f"[INFO] After outlier removal: {len(filtered_r)} reviews remain.")
    return filtered_r, filtered_l


def build_vocab(reviews, vocab_size=VOCAB_SIZE):
    counter = Counter()
    for review in reviews:
        counter.update(tokenize(review))
    # Reserve 0=<PAD>, 1=<UNK>
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for word, _ in counter.most_common(vocab_size - 2):
        vocab[word] = len(vocab)
    return vocab


def encode_reviews(reviews, vocab, max_len=MAX_LEN):
    """Encode and pad/truncate reviews to fixed length."""
    encoded = []
    for review in reviews:
        tokens = tokenize(review)
        ids = [vocab.get(w, vocab['<UNK>']) for w in tokens]
        # Truncate
        ids = ids[:max_len]
        # Pad
        ids += [vocab['<PAD>']] * (max_len - len(ids))
        encoded.append(ids)
    return np.array(encoded, dtype=np.int64)


# ─── 3. Model architecture ────────────────────────────────────────────────────

class SentimentLSTM(nn.Module):
    """
    LSTM-based sentiment classifier.
    Architecture:
        Embedding → LSTM (bidirectional, 2 layers) → Dropout → FC → Sigmoid
    """
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=dropout, bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, 1)  # *2 for bidirectional

    def forward(self, x):
        embedded = self.dropout(self.embedding(x))
        output, (hidden, _) = self.lstm(embedded)
        # Concatenate final forward and backward hidden states
        hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return torch.sigmoid(self.fc(self.dropout(hidden))).squeeze(1)


# ─── 4. Training & evaluation ─────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        preds = model(X)
        loss  = criterion(preds, y.float())
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        correct    += ((preds >= 0.5) == y).sum().item()
        total      += y.size(0)
    return total_loss / len(loader), correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            preds = model(X)
            loss  = criterion(preds, y.float())
            total_loss += loss.item()
            correct    += ((preds >= 0.5) == y).sum().item()
            total      += y.size(0)
    return total_loss / len(loader), correct / total


def train_model(data_dir='data'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")

    # Load and preprocess
    reviews, labels = load_dataset(data_dir)
    reviews = [clean_text(r) for r in reviews]
    reviews, labels = outlier_removal(reviews, labels)

    # Shuffle
    idx = np.random.permutation(len(reviews))
    reviews = [reviews[i] for i in idx]
    labels  = [labels[i]  for i in idx]

    # Build vocabulary on training portion only (avoid leakage)
    n_train = int(len(reviews) * TRAIN_SPLIT)
    vocab = build_vocab(reviews[:n_train])
    print(f"[INFO] Vocabulary size: {len(vocab)}")

    # Encode all
    X = encode_reviews(reviews, vocab)
    y = np.array(labels, dtype=np.int64)

    # Split
    n_val   = int(len(reviews) * VAL_SPLIT)
    X_train, y_train = X[:n_train],            y[:n_train]
    X_val,   y_val   = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_test,  y_test  = X[n_train+n_val:],        y[n_train+n_val:]

    print(f"[INFO] Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # DataLoaders
    def make_loader(X, y, shuffle):
        ds = TensorDataset(torch.tensor(X), torch.tensor(y))
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

    train_loader = make_loader(X_train, y_train, True)
    val_loader   = make_loader(X_val,   y_val,   False)
    test_loader  = make_loader(X_test,  y_test,  False)

    # Model
    model     = SentimentLSTM(VOCAB_SIZE, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.BCELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=1)

    best_val_acc = 0
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        print(f"Epoch {epoch}/{EPOCHS} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_model.pt')

    # Test evaluation
    model.load_state_dict(torch.load('best_model.pt', map_location=device))
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\n[RESULT] Test Accuracy: {test_acc:.4f} ({test_acc*100:.1f}%)")

    # Save vocab for inference
    with open('vocab.pkl', 'wb') as f:
        pickle.dump(vocab, f)

    print("[INFO] Model and vocabulary saved.")
    return model, vocab


# ─── 5. Inference function ────────────────────────────────────────────────────

def load_model_for_inference():
    device = torch.device('cpu')
    with open('vocab.pkl', 'rb') as f:
        vocab = pickle.load(f)
    model = SentimentLSTM(VOCAB_SIZE, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT)
    model.load_state_dict(torch.load('best_model.pt', map_location=device))
    model.eval()
    return model, vocab


def predict_sentiment(text, model=None, vocab=None):
    """
    Predict sentiment of a single text string.
    Returns: ('Positive review' or 'Negative review', confidence float)
    """
    if model is None or vocab is None:
        model, vocab = load_model_for_inference()
    cleaned = clean_text(text)
    encoded = encode_reviews([cleaned], vocab, MAX_LEN)
    tensor  = torch.tensor(encoded, dtype=torch.long)
    with torch.no_grad():
        prob = model(tensor).item()
    label = 'Positive review' if prob >= 0.5 else 'Negative review'
    confidence = prob if prob >= 0.5 else 1 - prob
    return label, round(confidence * 100, 1)


if __name__ == '__main__':
    train_model(data_dir='data')
