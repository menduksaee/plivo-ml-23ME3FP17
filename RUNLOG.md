# Run 1 — Baseline (blend.py)

**Fitness:** raw Resemblyzer cosine similarity  
**Settings:** all 54 stock voices scored on one sentence  

**Scores:**
- af_nova: 0.6178 (best single voice — BASELINE)
- if_sara: 0.5973
- zm_yunxia: 0.5931
- naive 50/50 blend nova+sara: 0.6071 (worse than best single voice)

**What I heard:**
- af_nova: monotonous pitch and pace, sounds robotic — scores highest but least natural
- if_sara: closest accent, speed, timbre to reference — most natural overall
- zm_yunxia: closest pitch variation to reference, most human-sounding prosody
- None were degraded, but nova sounds unnatural despite topping the metric

**Conclusion:** similarity metric is already slightly misleading — nova wins on score but ears prefer sara/yunxia. Naive 50/50 blend hurt the score, suggesting equal weighting is wrong. Next: try weighted blends across top 3-4 voices, searching the weights properly.

**Additional listening — hm_omega (0.5889):**
- Closest to reference in pace/rhythm changes and accent
- Very far in timbre
- Hypothesis: nova+sara+omega blend may capture timbre (sara) + rhythm (omega) + metric score (nova)

---
# Run 2 — Weighted Blend Search (blend_search.py)

**Fitness:** avg Resemblyzer similarity over 2 sentences  
**Settings:** 300 random trials over af_nova, if_sara, zm_yunxia, hm_omega  

**Best score: 0.6698** (beats baseline 0.6178)  
**Best weights:** nova=0.063, sara=0.385, yunxia=0.294, omega=0.258  

**Conclusion:** nova barely contributes despite being the top single voice. Sara+yunxia+omega carry the blend. Matches listening observations — nova sounds robotic. Using blend_weighted.pt as starting point for perturbation search.

---
# Run 3 — Perturbation Search v1 (search.py)

**Fitness:** raw similarity on 1 sentence  
**Settings:** start=blend_weighted.pt, iters=200, step=0.02  
**Result: 0.7096** (up from blend 0.6698, baseline 0.6178)  

**What I heard:** listen_final definitely sounds much closer than listen_nova(the original closest voice)  

**Conclusion:** good score gain but fitness only tested 1 sentence — risk of overfitting to phoneme rows that sentence uses. Running v2 with penalty + 3 sentences next.

**Listening update:** listen_final.wav sounds good but listen_5.wav (score 0.6847) 
sounded closer to reference. Search overfit after step 5 — score kept rising but 
perceptual quality peaked early. Need stronger drift penalty in v2 to prevent this.

**Correction:** listen_10.wav (score ~0.7018) sounds closest to reference, 
not listen_5. Drift started after accepted #10. Will use 0.7018 region as 
target for v2 search with penalty.

---
# Run 4 — Perturbation Search v2 (search_v2.py)

**Fitness:** avg similarity over 3 sentences - 0.3 * drift penalty  
**Settings:** start=blend_weighted.pt, iters=200, step=0.02  
**Result:** no accepted steps in 200 iterations  

**Conclusion:** penalty weight 0.3 was too strong — search couldn't move at all. The anchor pull dominated the similarity signal completely. With more time would try penalty=0.05 or 0.1. Submitting voice.pt from Run 3 (0.7096).
