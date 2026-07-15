"""Weighted blend search over top 4 voices."""
import torch
import numpy as np
import synth
import similarity as sim

VOICES = ["af_nova", "if_sara", "zm_yunxia", "hm_omega"]
REFERENCE_DIR = "../reference"
N_TRIALS = 300
SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "Please confirm your order number after the beep.",
]

def main():
    target = sim.target_embedding(REFERENCE_DIR)
    voices = synth.stock_voices()
    tensors = [voices[v] for v in VOICES]

    best_score = 0.0
    best_weights = None

    for i in range(N_TRIALS):
        # random weights that sum to 1
        w = np.random.dirichlet(np.ones(len(VOICES)))
        blend = sum(w[j] * tensors[j] for j in range(len(VOICES)))

        # score on 2 sentences, take average
        total = 0.0
        for text in SENTENCES:
            wav = synth.synthesize(text, blend)
            total += sim.similarity_to_target(wav, target)
        score = total / len(SENTENCES)

        if score > best_score:
            best_score = score
            best_weights = w
            print(f"trial {i+1:3d}  new best {score:.4f}  weights {np.round(w,3)}")

    # save best blend
    best_tensor = sum(best_weights[j] * tensors[j] for j in range(len(VOICES)))
    torch.save(best_tensor, "blend_weighted.pt")
    print(f"\nBest score: {best_score:.4f}")
    print(f"Best weights: {dict(zip(VOICES, np.round(best_weights, 3)))}")
    print("Saved to blend_weighted.pt")

if __name__ == "__main__":
    main()
