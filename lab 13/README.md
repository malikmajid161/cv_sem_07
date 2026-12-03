# Lab 13 — Vision Transformer vs CNN
**Name:** Muhammad Majid Ali  
**Roll No:** FA23-BAI-045  
**d1 = 4, d2 = 5, seed = 45**

---

## Part 1 — Experimental Comparison

### Dataset
- CIFAR-10 subset: 4 classes (Airplane, Automobile, Bird, Cat)
- Train: 2000 images (500/class) | Test: 500 images (125/class)

### Architecture Summary

| Feature | CNN | Mini-ViT |
|---|---|---|
| Input | 32×32×3 | 32×32×3 |
| Core Operation | Local convolution | Global self-attention |
| Layers | 3× Conv→ReLU→MaxPool | 2 Transformer Encoder blocks |
| Channels/Embed | 32→64→128 | embed_dim = 32 |
| Patch Size | — | 4×4 (64 tokens) |
| Heads | — | 2 |
| Output | Linear(2048→4) | CLS token → Linear(32→4) |

### Results

| Metric | CNN | Mini-ViT |
|---|---|---|
| Total Trainable Parameters | 101,444 | 29,284 |
| Training Time — 10 Epochs (s) | ~9 s | ~12 s |
| Test Accuracy — Original (%) | 74.80 | 61.40 |
| Test Accuracy — Shuffled (%) | 49.60 | 60.20 |
| Accuracy Drop Δ% | 25.20 | 1.20 |

### Key Observations
- CNN drops **25.2%** on shuffled images — relies on local spatial texture
- ViT drops only **1.2%** — global attention is position-agnostic by nature
- CNN trains faster and outperforms ViT at this small data scale (2000 images)
- ViT has fewer parameters due to shared attention weights across all patches

---

## Part 2 — Analytical Trace (Handwritten)

**Parameters:** x1=[4,0], x2=[0,5], x3=[1,1] | CLS=[1,0]

### Step 1 — Linear Projection (E matrix)
```
E = [[1,2],[1,0]]
z1 = E·x1 = [4,8]
z2 = E·x2 = [5,0]
z3 = E·x3 = [2,2]
```

### Step 2 — Positional Encoding
```
E_pos rows: CLS=[0,0], P1=[1,0], P2=[0,1], P3=[1,1]

Z0 = z + E_pos:
CLS = [1,0]+[0,0] = [1,0]
P1  = [4,8]+[1,0] = [5,8]
P2  = [5,0]+[0,1] = [5,1]
P3  = [2,2]+[1,1] = [3,3]
```

### Step 3 — Scaled Dot-Product Attention
```
WQ = I  →  Q = Z0
WK = [[1,0],[0,0]]  →  K kills 2nd column

K rows: CLS=[1,0], P1=[5,0], P2=[5,0], P3=[3,0]
Q_CLS = [1,0]

S[CLS] = Q_CLS · Kᵀ / √2:
→ CLS: 1/1.414 = 0.71
→ P1:  5/1.414 = 3.54
→ P2:  5/1.414 = 3.54
→ P3:  3/1.414 = 2.12
```

### Step 4 — Positional Permutation (swap E_pos P1 ↔ P2)
```
New Z0: P1=[4,9], P2=[6,0]
New K:  P1=[4,0], P2=[6,0]

New S[CLS]:
→ CLS: 0.71  (unchanged)
→ P1:  4/1.414 = 2.83  ↓ (was 3.54)
→ P2:  6/1.414 = 4.24  ↑ (was 3.54)
→ P3:  2.12   (unchanged)
```

**Conclusion:** Swapping E_pos shifts P1's first dim 5→4 and P2's 5→6. Since WK kills the second dimension, CLS attention drops for P1 and rises for P2 — positional encoding directly steers which patches the CLS token attends to most.

---

## Part 3 — Conceptual Analysis

**Q1. Inductive Bias Trap**  
CNN drops 25.2% because local receptive fields depend on spatial neighborhood structure — shuffling destroys it. ViT drops only 1.2% because global self-attention has no fixed spatial assumption.

**Q2. Small-Data Bottleneck**  
ViT has no spatial inductive bias and needs large data to learn patch relationships. CNNs have two built-in biases: **(1) Locality** and **(2) Translation Equivariance** — ViT must learn both from scratch.

**Q3. Ablating Epos = 0**  
ViT becomes **permutation invariant**: f(x₁…xₙ) = f(x_{π(1)}…x_{π(n)}). It treats patches as an unordered set. Accuracy remains high on texture-dominated datasets since class information lives in per-patch features, not spatial order.

**Q4. Quadratic Memory Scaling**  
- 32×32 → N = (32/4)² = **64 tokens**  
- 64×64 → N = (64/4)² = **256 tokens**  
- Attention matrix factor = (256/64)² = 4² = **16×**  

Doubling resolution → 4× tokens → **16× attention computation**.

---

## Files
| File | Description |
|---|---|
| `Lab13_ViT_vs_CNN_FA23BAI045.ipynb` | Main notebook — all parts |
| `README.md` | This file |
