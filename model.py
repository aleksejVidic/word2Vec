import re
import collections
import numpy as np
import time

# training pair generator
def generate_pairs(tokens, vocab, window_size = 5):
    ids = [vocab[t] for t in tokens if t in vocab]

    for i, center in enumerate(ids):
        