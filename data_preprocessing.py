import re
import collections
import numpy as np

def tokenize(text):
    return re.findall(r"[a-z]++", text.lower())

def build_vocab(tokens, min_count):
    freq = collections.Counter(tokens) 
    vocab = {w: i for i, (w, c) in enumerate(freq.most_common()) if c >= min_count}
    id2word = {i: w for w, i in vocab.items()}
    return vocab, id2word, freq

def subsample(tokens, vocab, freq, t=1e-3):
    total = sum(freq.values())
    keep_prob = {w: min(1.0, np.sqrt(t / (freq[w] / total))) for w in vocab}
    return [w for w in tokens if w in vocab and np.random.random() < keep_prob[w]]

def build_noise_distribution(vocab, freq, power=0.75):
    words = list(vocab.keys())
    counts = np.array([freq[w] ** power for w in words], dtype=np.float64)
    counts /= counts.sum()
    ids = np.array([vocab[w] for w in words])
    return ids, counts


