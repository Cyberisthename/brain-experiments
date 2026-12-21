# Male CX inspection — why real wiring gives ~2× memory but slightly worse NARMA

The pattern is a spectral outlier created by the real synaptic weights and inhibitory signs, not by density, reciprocity, or any one cell family. After the usual scaling to radius 0.95, almost all of the fly network's energy sits in a few slow, inhibition-shaped modes (a large real-negative eigenvalue, then a gap), which gives clean linear memory about twice that of random wiring. The same sparse spectrum leaves too little rich mixing for NARMA-10, so the identical networks are slightly worse at that harder task; shuffle the weights, keep the wiring, and the memory advantage disappears while NARMA improves to chance-wiring levels.

This note is exploratory (not preregistered). Mechanism and gain-match runs used 4 seeds. The locked 12-seed comparison is in RESULTS.md. MaleCNS v1.0 vs FlyWire v783; the male's extra synapses may be a reconstruction difference.

## What is already established (locked comparison)

In both sexes, real CX wiring beats an Erdős–Rényi graph of the same size by about 2× on memory capacity, and beats a degree-preserving shuffle by about 1.4× (all p ≤ 5e-5). Real wiring is slightly worse on NARMA-10 and T0. There is no meaningful sex difference once each network is compared to its own nulls, and pruning the male graph to the female edge count does not change the scores.

| network | Memory capacity ↑ | NARMA-10 NRMSE ↓ |
|---|---:|---:|
| Female REAL | 8.84 ± 0.41 | 0.504 ± 0.026 |
| Female degree shuffle | 6.49 ± 0.64 | 0.443 ± 0.037 |
| Female ER | 4.24 ± 0.33 | 0.465 ± 0.043 |
| Male REAL | 8.51 ± 0.43 | 0.514 ± 0.023 |
| Male degree shuffle | 5.95 ± 0.70 | 0.442 ± 0.037 |
| Male ER | 4.40 ± 0.90 | 0.469 ± 0.052 |

Means ± sd, 12 seeds, leak 0.5, spectral radius 0.95, untuned. Male 2,950 neurons / 2.79M synapses / reciprocity 0.457 / 20,036 mutual-inhibition pairs / mean path 2.23. Female 2,875 / 1.36M / 0.405 / 14,316 / 2.41. Reciprocity and mutual inhibition are far above a random-wiring baseline in both sexes.

## Evidence for the pattern

### 1. The real spectrum is an outlier; random and shuffled-weight spectra are not

After scaling every matrix to radius 0.95, the real graphs have one mode at the radius and almost nothing else nearby. Random graphs, and the real graph with its weights shuffled, are crowded with large modes.

| matrix (ρ = 0.95) | modes \|λ\| > 0.9 | modes \|λ\| > 0.5 | mean \|λ\| | Frobenius norm | leading mode |
|---|---:|---:|---:|---:|---|
| Female REAL | 1 | 15 | 0.035 | 7.8 | −0.95 (real) |
| Female ER | 38 | 1,727 | 0.55 | 49.0 | mixed, many near 0.95 |
| Female degree shuffle | 6 | 566 | 0.29 | 42.8 | mixed |
| Female, weights shuffled, same wiring | 19 | 844 | 0.37 | 40.9 | mixed, filled-in |
| Male REAL | 1 | 12 | 0.027 | 5.8 | −0.95 (real) |
| Male ER | 158 | 1,910 | 0.58 | 51.3 | mixed |
| Male degree shuffle | 5 | 637 | 0.30 | 44.8 | mixed |
| Male, weights shuffled, same wiring | 31 | 1,040 | 0.41 | 43.8 | mixed, filled-in |

The fly's leading mode is a real negative eigenvalue, which is the signature of strong inhibition (a flip / echo), not a slow positive integrator. Degree-preserving shuffle already fills the spectrum, so degree sequence alone is not enough. Henrici non-normality does not explain the gap: the degree shuffle is *more* non-normal than the real graph, but has worse memory.

### 2. The specific weights, not just who connects to whom, carry the memory advantage — and the NARMA cost

Keeping every edge and shuffling only the synaptic weights (mechanism, 4 seeds, mean ± 95% CI vs that run's REAL):

- Female: memory 5.49 vs 8.67 (Δ −3.19 ± 1.59); NARMA 0.436 vs 0.488 (Δ −0.052 ± 0.037, better).
- Male: memory 5.26 vs 8.20 (Δ −2.94 ± 1.27); NARMA 0.440 vs 0.504 (Δ −0.064 ± 0.058, better).

Memory falls to about the degree-shuffle level on every seed. NARMA improves toward the nulls on every seed. So the same weight pattern that creates the spectral outlier is also what slightly hurts NARMA. Topology without those weights is not the fly signature.

Shuffling partners only *within* cell type, which keeps type-to-type weights, does the opposite: memory goes *up* (female +0.86 ± 0.26, male +0.73 ± 0.27) and NARMA gets a little better. The useful structure is the type-level weight pattern. Exact neuron-to-neuron targeting inside a type is not required for these tasks, and may be slightly specialized in a way that costs generic reservoir scores.

### 3. It is not just overall gain

If the story were only "the fly is weaker / stronger coupled," matching total energy (Frobenius norm) would erase the difference. It does not.

- Scale ER or the degree shuffle *down* to the real graph's Frobenius: their radius collapses to about 0.11–0.18 (they have no outlier to sit on), memory stays poor (~4–5), and NARMA gets worse (~0.58–0.65). They become too dead, not more fly-like.
- Scale the real graph *up* to the degree shuffle's Frobenius: radius jumps to about 5–7, memory collapses to ~3, and NARMA breaks (~1.5–1.8). That is an unstable network, not a fair "same gain" copy of the fly.

So the useful object is the *shape* of the spectrum after radius scaling, not the raw coupling strength. Keep scaling to ρ ≈ 0.95; do not retune by matching Frobenius norms to random graphs.

### 4. Inhibition is necessary; reciprocity and extra male density are not

Removing inhibitory edges, or flipping them all to excitation, costs about 2 memory points and makes NARMA worse in both sexes (every seed). The leading eigenvalue flips from real-negative to real-positive, which is a different dynamical object. Shuffling which neurons are inhibitory, keeping the weight magnitudes, also cuts memory (male Δ −1.21 ± 0.39; female noisier). Inhibition and its placement matter for both tasks. They are not a tradeoff that buys memory at NARMA's expense.

Reciprocity looks like a candidate — it is high, and higher in the male — but cutting one direction of every reciprocal pair *improves* memory in both sexes (female +1.06 ± 0.20, male +0.88 ± 0.34) and slightly improves NARMA. Cutting the same number of non-reciprocal edges does almost nothing. Reciprocal loops are a real anatomical fact, and they slightly tax these reservoir scores. They are not the source of the 2× memory.

The male's extra connections also do not explain the scores: the density-matched male (strongest 300,234 edges kept) matches the full male on the locked tests.

### 5. No single cell family is the memory module — and the ER ring actually hurts these scores

Most family lesions (EPG, PEN, PEG, Delta7, PFL, ExR, fan-shaped-body tangentials, hΔ, vΔ, PFN, FC/FS/FR) move memory and NARMA by less than the 4-seed noise, and no lesion drops memory to the degree-shuffle or ER level. The 2× advantage is distributed in the weight pattern, not parked in one cell class. A random lesion of 50 or even 600 neurons also does not remove it.

The one clear family effect goes the other way. Ablating ellipsoid-body ring neurons (ER) *raises* memory and *improves* NARMA, strongly in the male (memory +1.70 ± 0.23, NARMA −0.043 ± 0.015) and in the same direction, more weakly, in the female (memory +0.36 ± 0.26, NARMA −0.010 ± 0.017). The male ER→ER block is a very large inhibitory motif (about −269k signed synapses; female about −110k). That compass-like ring appears to constrain the reservoir in a way that costs generic memory and NARMA, more so in the male. This is a solid male result and only suggestive in the female; it was not preregistered.

### 6. Male-specific biology is real, but untested as a reservoir trick

About 14k input synapses onto the male CX come from male-specific or sexually dimorphic partners (top type: oviIN). CX outputs go toward descending neurons, especially DNa03, DNb01, and DNa02, mostly from PFL. There are 364 fru+ CX neurons (320 low, 44 high), concentrated in FC1 and hΔ. Those are worth keeping if the next Super Fly should look or act more male, but this inspection did not lesion the fru+ or dimorphic sets on their own. The related family lesions (hΔ, FC/FS/FR) were small and inconclusive on memory and NARMA. Do not treat them as an explanation of the 2× memory result.

## What is still inconclusive

- Four seeds and no preregistration for the lesions and gain-match. Direction is consistent on the key tests above; the size of smaller ablation effects is not.
- We did not isolate *which* type-to-type weights create the spectral outlier, only that the weights and signs as a whole do, and that the ER ring is not helping these particular scores.
- NARMA "slightly worse" vs ER missed the Bonferroni cutoff in the locked 12-seed male test (it pointed the right way; vs the degree shuffle it passed). The mechanism runs agree in direction.
- One animal per sex, one reservoir design, one untuned hyperparameter setting. Different imaging and neurotransmitter pipelines.
- Gain-matching the real graph up to the degree-shuffle Frobenius pushes the radius far above 1, so that arm only shows that inflating gain breaks the fly network; it is not a same-radius comparison.

## Design rules for the next Super Fly (male amendment)

Do not run `male_circuit.py` or `amend.py` from this note. These rules are for a later, locked amendment.

1. **Preserve signed, type-structured synaptic weights, not just the adjacency.** The male CX swap should keep weight magnitudes and Dale signs. Shuffling weights on the real wiring erases the memory advantage and improves NARMA to null levels. Within-type partner choice can be loosened; type-to-type structure should not.

2. **Keep radius scaling at ρ ≈ 0.95, and keep mixed excitation/inhibition near the fly's inhibitory synapse share (~50–55%) with the real sign placement.** That is what produces the sparse, real-negative leading spectrum. Do not retune by matching Frobenius / "gain" to random graphs, and do not drop or flip inhibition. Either change destroys the signature or breaks the network.

3. **Do not maximize reciprocity, male connection density, or a faithful ER-ring copy in order to get more memory.** Extra male edges did not help. Cutting one side of reciprocal pairs improved both scores. Removing the ER ring improved both scores, clearly in the male. For a generic memory/compute reservoir, prefer a weakened or sparsified ER-ring self-inhibition rather than copying the large male ER→ER block as-is. If the goal is a more realistic compass, keep the ring and expect a cost on these metrics.

4. **Treat male-specific / fru+ / dimorphic pathways (oviIN inputs, FC1 and hΔ fru+ cells, PFL outputs to DNa03 / DNb01 / DNa02) as a behavioral add-on, not a memory hack.** Include them if Super Fly should have male-like partners or courtship-related routing. This inspection gives no evidence they cause the 2× memory result.

5. **Freeze these rules, and the eval, before any amendment run.** The locked female-vs-male reservoir signature already replicates; the amendment should try to keep that memory advantage without accidentally "fixing" NARMA by scrambling weights, and should report ER-ring and reciprocity choices as explicit factors.
