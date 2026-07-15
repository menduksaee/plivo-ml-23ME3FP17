# NOTES.md

1. The fitness function combines Resemblyzer cosine similarity averaged over 3 sentences, minus a drift penalty (weight=0.3) proportional to L2 distance from the anchor blend tensor.

2. Pure similarity-only fitness caused the search to overfit — score kept rising past accepted step #10 but perceptual quality peaked there and then drifted toward slightly unnatural audio.

3. The drift penalty was added to keep the tensor anchored near the real-voice manifold, preventing the search from finding high-scoring but degraded candidates.

4. Best result: voice_v2.pt (search_v2.py), starting from a weighted blend of if_sara=0.385, zm_yunxia=0.294, hm_omega=0.258, af_nova=0.063.

5. af_nova scored highest as a single stock voice (0.6178) but sounded robotic and monotonous — the metric was fooled by timbre while missing pitch variation and natural rhythm.

6. The weighted blend search revealed that sara+yunxia+omega carry the perceptual similarity, with nova contributing almost nothing (weight 0.063) despite topping the single-voice ranking.

7. Similarity plateaued because further perturbations that raised the embedding score began degrading intelligibility and naturalness — the two objectives pulled against each other.

8. The 3-sentence evaluation in fitness reduces overfitting to specific phoneme rows in the 510x256 tensor, since different sentences activate different rows.

9. Listening checkpoints were used at every 5 accepted steps to catch quality degradation early, independently of the fitness score.

10. With more time, gradient descent through the frozen model with a spectral loss term would likely push past the current plateau by directly optimizing for audio quality alongside speaker similarity.
