from model import Model, generate_pairs
from data_preprocessing import build_noise_distribution, build_vocab, subsample, tokenize
import re
import time
import collections
import numpy as np


CORPUS_TEXT = """
The quick brown fox jumps over the lazy dog.
A fox is a cunning animal that lives in dens in the wild.
Dogs are loyal animals and make great companions for humans.
The brown bear walked slowly through the dense forest.
Bears eat berries fish and honey throughout the summer season.
The lazy cat slept all day on the warm sunny windowsill.
Cats are independent animals unlike dogs who need constant attention.
Birds fly high in the blue sky above the green trees.
A bird builds its nest carefully using twigs leaves and grass.
The green forest is home to many wild animals and insects.
Trees provide shelter and food for many creatures in the forest.
Fish swim swiftly in the cold clear rivers of the mountains.
The mountains are covered with snow during the long winter months.
Winter brings cold winds and heavy snowfall to the northern regions.
Summer is warm and sunny perfect for outdoor activities and travel.
The sun rises in the east and sets in the west every day.
Every day thousands of people travel to work by bus or train.
Trains are fast efficient and carry many passengers across long distances.
The city is busy with traffic noise and people all day long.
People enjoy walking in parks especially during spring and autumn seasons.
Spring brings flowers and warm breezes after the cold winter months.
Autumn leaves turn red orange and yellow before they fall from trees.
Scientists study animals plants and natural phenomena to understand our world.
The world is a complex system of ecosystems interdependent on each other.
Ecosystems can be forests deserts oceans grasslands or urban environments.
Oceans cover more than seventy percent of the surface of the earth.
The earth orbits the sun and takes one year to complete its orbit.
Astronomers observe stars planets and galaxies using powerful telescopes.
Galaxies contain billions of stars many of which have their own planets.
Planets orbit stars and some planets in the universe may support life.
Life on earth began billions of years ago in the ancient oceans.
Ancient civilizations built cities temples and roads that still exist today.
History teaches us about the past so we can make better decisions today.
Education is important for developing skills knowledge and critical thinking.
Knowledge gained through reading and experience shapes how people view the world.
Reading books expands vocabulary and helps people understand complex ideas.
Ideas and inventions have changed the course of human history dramatically.
Human beings are social creatures who live work and communicate together.
Communication through language is one of the most important human abilities.
Language allows people to share thoughts emotions and information with others.
Music art and literature are expressions of human creativity and culture.
Culture reflects the values beliefs and traditions of a community or society.
Society is built on cooperation trust and shared rules called laws.
Laws protect individual rights and ensure peaceful coexistence in communities.
Communities grow stronger when citizens help and support one another.
Support from friends and family makes difficult situations easier to handle.
Families are the basic unit of society providing love care and stability.
Stability and safety are essential needs for human growth and happiness.
Happiness often comes from meaningful relationships and a sense of purpose.
Purpose drives people to work hard achieve goals and contribute to society.
""".strip()


def train(embed_dim = 100,
          window = 5,
          neg_samples = 5,
          epochs = 10,
          lr_start = 0.025,
          lr_min = 0.0001):
    
    tokens = tokenize(CORPUS_TEXT)
    vocab, id2word, freq = build_vocab(tokens, min_count=2)
    V = len(vocab)
    print(f"Vocabulary size {V}")

    noise_ids, noise_probs = build_noise_distribution(vocab, freq)
    model = Model(vocab_size=V, embed_dim=embed_dim)

    # Pre-generate all training pairs (small corpus fits in memory)
    tokens_sub = subsample(tokens, vocab, freq)
    pairs = list(generate_pairs(tokens_sub, vocab, window))
    n_pairs = len(pairs)
    print(f"Training pairs: {n_pairs}  |  epochs: {epochs}")

    total_steps = epochs * n_pairs
    step = 0
    t0 = time.time()

    for epoch in range(epochs):
        np.random.shuffle(pairs)
        epochs_loss = 0
        for center_id, context_id in pairs:
            # Linar LR decay
            lr = max(lr_min, lr_start * (1.0 - step / total_steps))

            neg_ids = []
            while len(neg_ids) < neg_samples:
                  sample = np.random.choice(noise_ids, p=noise_probs)
                  if sample != context_id:
                        neg_ids.append(sample)
            neg_ids = np.array(neg_ids)

            loss = model.forward_and_loss(center_id, context_id, neg_ids)
            model.update_sgd(lr_start)

            epochs_loss += loss
            step += 1

        avg_loss = epochs_loss / n_pairs
        elapsed = time.time() - t0
        print(f"Epoch {epoch:2d}/{epochs}  |  avg loss: {avg_loss:.4f}  |  "
              f"lr: {lr:.5f}  |  elapsed: {elapsed:.1f}s")
    
    return model, vocab, id2word


# evaluation

def cosine_similarity(a, b):
     return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)


def most_similar(word, model, vocab, id2word, topn=5):
     if word not in vocab:
          print(f"'{word}' not in vocabulary.")
          return
     wid = vocab[word]
     vec = model.W_in[wid]

     norms = np.linalg.norm(model.W_in, axis=1, keepdims=True) + 1e-10
     sims = model.W_in @ vec / (norms.squeeze() * np.linalg.norm(vec))
     sims[wid] = -1
     top_ids = np.argsort(sims)[::-1][:topn]
     print(f"\nMost similar to '{word}':")

     for i in top_ids:
            print(f"  {id2word[i]:20s}  {sims[i]:.4f}")
      


      
np.random.seed(42)
model, vocab, id2word = train(
      embed_dim = 50,
      window = 3,
      neg_samples = 5,
      epochs = 30,
      lr_start = 0.025,
    )

    # Quick sanity checks
for probe in ["forest", "animal", "summer", "city", "ocean"]:
      most_similar(probe, model, vocab, id2word, topn=5)
     
    