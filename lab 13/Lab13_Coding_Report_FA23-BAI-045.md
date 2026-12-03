# Lab 13: Vision Transformer (ViT) vs. CNN

**Name:** Muhammad Majid Ali | **Registration No.:** FA23-BAI-045
**Personalization:** d1 = 4, d2 = 5, `random_seed = (4 × 10) + 5 = 45`
**Code:** `Lab13_ViT_vs_CNN_FA23-BAI-045.ipynb`

## How to run

```bash
pip install torch torchvision matplotlib pandas jupyter
jupyter notebook Lab13_ViT_vs_CNN_FA23-BAI-045.ipynb
```

Choose **Run All**. CIFAR-10 (about 170 MB) downloads on the first run. The full notebook takes about 2 to 3 minutes on a 2-core CPU. It also runs on Google Colab.

---

## Coding and empirical comparison

### Setup

| Item | Value |
|---|---|
| Classes | Airplane, Automobile, Bird, Cat |
| Data | 2,000 train (500 per class), 500 test (125 per class) |
| Model A (CNN) | 3 × (Conv 3×3 → ReLU → MaxPool), channels 16, 32, 64, then flatten and a linear head |
| Model B (Mini-ViT) | 4×4 patches (64 tokens) + [CLS], D = 32, 2 encoder blocks, 2 heads, learned positional embeddings |
| Training | 10 epochs, Adam, lr 1e-3, batch size 64, no augmentation, unshuffled images only |
| Corrupted test set | 4×4 grid (16 blocks of 8×8 pixels), a random permutation per image |

### Required results table

| Evaluation Metric / Experimental Condition | Model A (CNN) | Model B (Mini-ViT) |
|---|---:|---:|
| Total Trainable Parameters | 27,684 | 29,284 |
| Training Time (10 Epochs) | 5.71 s | 6.01 s |
| Accuracy on **Original Test Set** (%) | 68.8 | 64.4 |
| Accuracy on **Patch-Shuffled Test Set** (%) | 46.4 | 62.4 |
| **Accuracy Drop** (Δ%) | **22.4** | **2.0** |

*Training time was measured on a CPU.*

### Training progress (seed 45)

| Epoch | CNN loss | CNN train (%) | CNN test (%) | ViT loss | ViT train (%) | ViT test (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.2338 | 44.9 | 50.0 | 1.1817 | 50.0 | 54.6 |
| 2 | 0.9822 | 60.6 | 58.8 | 1.0517 | 57.0 | 56.6 |
| 3 | 0.8119 | 66.8 | 65.8 | 0.9573 | 61.0 | 58.0 |
| 4 | 0.7323 | 70.7 | 61.4 | 0.9390 | 61.4 | 59.4 |
| 5 | 0.6814 | 72.7 | 68.4 | 0.8848 | 63.2 | 61.2 |
| 6 | 0.6230 | 74.8 | 70.0 | 0.8480 | 66.0 | 60.8 |
| 7 | 0.6064 | 75.5 | 68.8 | 0.8079 | 66.8 | 60.8 |
| 8 | 0.5715 | 77.2 | 69.4 | 0.7564 | 68.9 | 65.4 |
| 9 | 0.5476 | 78.2 | 67.8 | 0.7491 | 69.7 | 62.8 |
| 10 | 0.5205 | 78.2 | 68.8 | 0.7193 | 69.7 | 64.4 |

### Robustness check: 5 seeds (45 to 49), mean ± standard deviation

| Model | Original (%) | Shuffled (%) | Drop (points) |
|---|---:|---:|---:|
| CNN (flatten head) | 69.4 ± 1.3 | 48.5 ± 2.2 | 20.9 ± 2.0 |
| Mini-ViT | 64.6 ± 1.2 | 61.4 ± 0.9 | 3.2 ± 1.5 |
| CNN + global average pooling | 64.2 ± 1.1 | 55.4 ± 1.9 | 8.8 ± 2.2 |
| Mini-ViT, E_pos = 0 | 62.7 ± 1.3 | 62.7 ± 1.3 | 0.0 ± 0.0 |

### Main finding

**The CNN is far more sensitive to patch shuffling than the Mini-ViT.** The 5-seed averages show the same thing. Reasons:

1. **The CNN head is position-specific.** Flatten + linear gives every location its own weights, so a moved feature hits the wrong weights. With global average pooling the average drop falls from 20.9 to 8.8 points.
2. **Block edges damage CNN features.** The last conv layer sees about 18×18 pixels, more than one 8×8 block, so its features cross artificial edges.
3. **ViT tokens survive intact.** Each 8×8 block contains exactly four whole 4×4 patches, so only their positions change.
4. **The ViT uses position only weakly here.** With positional embeddings removed, its average accuracy falls only from 64.6% to 62.7%, and the shuffle drop becomes exactly 0.

**Original images:** the CNN scores higher (68.8% vs. 64.4%) with a similar parameter count, because locality and weight sharing help when there are only 2,000 training images.

**Limitation:** with 500 test images, one accuracy value has a standard error of about 2 points, so differences of 1 to 3 points are not conclusive.
