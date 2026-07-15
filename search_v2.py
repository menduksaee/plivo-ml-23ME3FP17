"""Improved search with better fitness function."""
import torch
import numpy as np
import synth
import similarity as sim
import soundfile as sf

REFERENCE_DIR = "../reference"
SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "Please confirm your order number after the beep.",
    "I will call you back tomorrow at three thirty.",
]

def fitness(voice, target_emb, anchor, penalty_weight=0.1):
    # score on all 3 sentences
    total = 0.0
    for t in SENTENCES:
        wav = synth.synthesize(t, voice)
        total += sim.similarity_to_target(wav, target_emb)
    score = total / len(SENTENCES)
    
    # penalty for drifting too far from anchor (real voice blend)
    drift = torch.norm(voice - anchor).item()
    return score - penalty_weight * drift

def main():
    target = sim.target_embedding(REFERENCE_DIR)
    anchor = synth.load_voice("blend_weighted.pt").clone()
    best = anchor.clone()
    best_f = fitness(best, target, anchor)
    print(f"start fitness: {best_f:.4f}")

    accepted = 0
    step = 0.02
    for i in range(1, 201):
        cand = best + step * torch.randn_like(best)
        f = fitness(cand, target, anchor)
        if f > best_f:
            best, best_f, accepted = cand, f, accepted + 1
            print(f"iter {i:4d}  accepted #{accepted}  fitness {best_f:.4f}")
            if accepted % 5 == 0:
                sf.write(f"listen_v2_{accepted}.wav",
                         synth.synthesize(SENTENCES[0], best), synth.SR)
                print(f"  -> wrote listen_v2_{accepted}.wav — GO LISTEN")

    torch.save(best, "voice_v2.pt")
    sf.write("listen_v2_final.wav", synth.synthesize(SENTENCES[0], best), synth.SR)
    print(f"final fitness {best_f:.4f} -> saved voice_v2.pt")

if __name__ == "__main__":
    main()
