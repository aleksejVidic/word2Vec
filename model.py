import numpy as np

# training pair generator
def generate_pairs(tokens, vocab, window_size = 5):
    ids = [vocab[t] for t in tokens if t in vocab]

    for i, center in enumerate(ids):
        win = np.random.randint(1, window_size + 1)
        for j in range(max(0, i - win), min(len(ids), i + win + 1)):
            if j != i:
                yield center, ids[j]


# Model

class Model:
    def __init__(self, vocab_size, embed_dim = 100):
        scale = 0.5 / embed_dim
        self.W_in = np.random.uniform(-scale, scale, (vocab_size, embed_dim))
        self.W_out = np.zeros((vocab_size, embed_dim), dtype=np.float32)
        self.embed_dim = embed_dim
    
    # forward pass

    @staticmethod
    def sigmoid(x):

        return np.where(x >= 0,
                        1.0 / (1.0 + np.exp(-x)),
                        np.exp(x) / (1.0 + np.exp(x)))
    
    def forward_and_loss(self, center_id, context_id, neg_ids):
        v_c = self.W_in[center_id]
        u_o = self.W_out[context_id]
        U_neg = self.W_out[neg_ids]

        pos_score = np.dot(v_c, u_o)
        neg_score = U_neg @ v_c

        sig_pos = self.sigmoid(pos_score)
        sig_neg = self.sigmoid(neg_score)

        loss = -(np.log(sig_pos + 1e-10) + np.sum(np.log(sig_neg + 1e-10)))

        # cache for backward
        self.cache = (center_id, context_id, neg_ids, v_c, u_o, U_neg, sig_pos, sig_neg)

        return float(loss)
    
    # backward pass
    def backward(self):
        (center_id, context_id, neg_ids, v_c, u_o, U_neg,
         sig_pos, sig_neg) = self.cache
        
        error_pos = sig_pos - 1.0
        error_neg = 1.0 - sig_neg

        grad_u_o = error_pos * v_c
        grad_U_neg = error_neg[:, None] * v_c[None, :]
        grad_v_c = error_pos * u_o + error_neg @ U_neg

        return center_id, context_id, neg_ids, grad_v_c, grad_u_o, grad_U_neg
    
    # SGD parameter update

    def update_sgd(self, lr: float):
        (center_id, context_id, neg_ids,
         grad_v_c, grad_u_o, grad_U_neg) = self.backward()
        
        self.W_in[center_id] -= lr * grad_v_c
        self.W_out[context_id] -= lr * grad_u_o

        # accumulate gradient contributions for repeated negative ids

        np.add.at(self.W_out, neg_ids, -lr * grad_U_neg)
    

 