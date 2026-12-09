# Science, from the BPReveal manuscript

*Part of Claude's reference notes for this repo. The index is `etc/CLAUDE_NOTES.md`.*

---

## Model Architecture

- **Input:** one-hot encoded DNA, typical length ~3,000 bp
- **Body:** initial conv layer → stack of dilated convolutions (exponentially increasing receptive field); input length covers the full receptive field (no zero-padding beyond the window)
- **Output:** one "head" per dataset, each head has two outputs:
  - **Profile:** unnormalized logits over the output window, shape `(output_length, num_strands)`;
    the probabilities are a softmax taken jointly over all positions *and* strands of the head
  - **Counts:** scalar = ln(total reads in window)
- Supports multi-task (multiple heads) and multi-strand training simultaneously

### Loss function

```
loss_head = λ * (ln(n_obs) − ln(n_pred))²
           − γ * ln(P_mult(k_obs | p_pred))
loss_total = Σ_heads loss_head
```

- `λ` = counts loss weight (user-assigned per head)
- `γ` = profile loss weight (user-assigned per head)
- `P_mult` = multinomial log-likelihood of observed read counts given predicted logits

---

## Bias Correction (ChromBPNet-style)

Two-model architecture: a **solo model** (bias only) and a **residual model** (biology).

```
f(ln(P_bias,i)) + ln(P_biology,i) = ln(P_experiment,i)
```

- Solo model: pre-trained on bias data, weights frozen before residual training
- Residual model: its logits are added to the frozen solo logits; combined logits go into the standard loss
- BPReveal's extension over ChromBPNet: applies a nonlinear transform to bias logits before freezing:
  `f(x) = w1 * sigmoid(w2*x + w3) + w4`
- For ATAC-seq: solo trained on closed chromatin (has Tn5 bias, no pioneering TF signal)
- For MNase-seq: solo trained on a **synthetic bias track** derived via PISA (see below)

---

## PISA

For a given input sequence, PISA produces a 2D matrix where `P[i, j]` = the DeepSHAP contribution of input base `i` to the model's predicted logit at output position `j`.

Traditional attribution collapses this to 1D by summing over j (or over a reduced representation of the output). PISA keeps the full 2D structure.

### Algorithm (from paper Box 1)

```python
buf = (inputLength - outputLength) // 2
sequence = genome.fetch(j - buf, j + outputLength + buf)

target = model.outputs[headID][0, strandID]
explainer = shap.DeepExplainer(
    (model.input, target),
    ushuffle.shuffleOneHot)   # k-mer-preserving shuffle as reference

shapVals = explainer.shap_values(sequence)

for i in range(j - buf, j + buf):
    P[i + j, j] = sum(shapVals[i - j + buf])
```

One DeepExplainer call per output position `j`. Genome-wide PISA in yeast takes days on 3× A100 GPUs.

### Visualizations

- **Squid plots:** lines from input base `i` to output position `j`; color = sign (red=positive, blue=negative); only high-magnitude values drawn
- **Heatmaps:** pixel at `(x=i, y=j)` = `P[i,j]`; the diagonal `i≈j` is where local effects and enzymatic bias appear; vertical bands are motif effects
- **BAT (Base Attribution Total) plots:** `BAT(Δ) = mean_i(P[i, i+Δ])` — average contribution as a function of distance from diagonal; used to quantify and compare bias removal

---

## MNase Synthetic Bias Extraction

MNase-seq models predict both 5' and 3' fragment endpoints as separate strands.

**Key insight:** Biological signal (nucleosome positioning) affects both endpoints equally; enzymatic (MNase) bias affects only the endpoint near the cut site. Since the two endpoints are ~150 bp apart (nucleosome diameter), near-diagonal PISA signal on the 5' heatmap will not appear near the diagonal of the 3' heatmap, and vice versa.

### Algorithm (from paper Box 2)

```python
def getBias(P3, P5, strand):
    if strand == "3'":
        P5Shift = shiftLeft(P5, 179)
        difference = P3 - P5Shift
    if strand == "5'":
        P3Shift = shiftRight(P3, 179)
        difference = P5 - P3Shift
    # Zero values more than 13 bp from diagonal (not bias)
    for i, j in all_pixels:
        if abs(i - j) > 13:
            difference[j, i] = 0
    # Shapley efficiency: sum rows to get bias logit track
    biasLogits = sumRows(difference)
    bias = softmax(biasLogits)
    return bias
```

- Offset of 179 bp = empirically determined; robust for 174–184 bp range
- `sumRows` justified by the Shapley efficiency property: Σ_i P_{i→j} = model_output(j) − model_output_on_reference(j)
- Result is a genome-wide MNase bias track used to train the solo bias model

---

## Lean Values and Barrier Identification

Used to find chromatin domain boundary elements (barriers).

**Process:**
1. Insert a nucleosome-positioning motif at every genome position `k`
2. Compute `Δ_i = |WTPred_i − MutPred_i|` for each output position `i`
3. Sum differences to the left and right of the insertion site:
   - `E_left = Σ_{i=0}^{k-10} Δ_i`
   - `E_right = Σ_{i=k+10}^{N} Δ_i`
4. `L^k = E_left − E_right` (positive = left-leaning, negative = right-leaning)
5. Barriers = positions where `L^k` transitions from positive to negative

**Four test motifs used:**
- Abf1: `ATCATTGTGCACGG`
- Rsc3: `CGCG`
- Reb1: `GCCGGGTAAC`
- polyA: `AAAAAAA`

**Two barrier-calling metrics:**
- `S_count`: over ±500 bp window, count sign(L) left minus sign(L) right; peak = barrier candidate
- `S_deriv`: negative derivative of Butterworth-lowpass-filtered L (10th-order bidirectional, critical freq 1/200); peak = barrier candidate

**Calling rule:** position called as barrier if it scores in ≥7/8 tests (4 motifs × 2 metrics). 4,498 barriers identified in yeast genome, majority within 100 bp of Micro-C boundaries.

---

## Genetic Algorithm (GA)

Finds small sets of mutations that maximize a user-defined fitness over the predicted output profile.

- Operates on a pool of candidate mutations (all substitutions/insertions/deletions, minus user-excluded positions)
- User specifies: max number of mutations, fitness function (defined over a genomic window), optional PAM-site constraint for CRISPR compatibility
- Validated at PHO5 locus: 3 mutations introduced new Abf1 motif, repositioned nucleosome in vivo (CRISPR/MNase-seq confirmed)

---

## Biological Results Summary

| Dataset | Organism | Key PISA finding |
|---|---|---|
| ChIP-nexus (Oct4/Sox2/Klf4/Nanog) | mouse mESC | Oct4-Sox2 (pioneer TF) → broad ~150 bp effect; Nanog (non-pioneer) → narrow local effect |
| ATAC-seq (ChromBPNet-style) | Drosophila embryo | Zelda pioneer → ~800 bp chromatin effect; CAckle (CA repeat) → mixed +/− ~100 bp (invisible to 1D attribution) |
| H3K27ac ChIP-seq | Drosophila embryo | Zelda → central nucleosome depletion dip + flanking acetylation shoulder, ~2 kb range |
| MNase-seq (bias-corrected) | S. cerevisiae | De novo discovery of Reb1, Abf1, polyA, Rsc3; barriers match Micro-C domain boundaries at higher resolution |
| Sequence design | S. cerevisiae | GA designed 3-mutation sequence; CRISPR-validated nucleosome repositioning at PHO5 |
