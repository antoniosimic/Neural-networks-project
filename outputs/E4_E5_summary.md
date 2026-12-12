# E4 and E5 · Task formulation and model architecture

Andrej Pavić · Tim 06

Both experiments use the original APTOS 2019 PNGs at **224 × 224** to match E0 and isolate one change at a time. All three runs used seed 42, FP32 and batches of 32.

The shared split contains 2,615 training, 523 validation and 524 test images. None of the 3,510 perceptual-hash groups crosses partitions. We selected the checkpoint with the highest quadratic weighted kappa (QWK) on the validation set and evaluated it once on the test set for each run.

## E4 · Task formulation

Does ordinal regression improve QWK over five-class classification on ResNet-18?

E4 replaces the five logits with four thresholds for `grade > k`, where `k = 0, 1, 2, 3`. Grade 3 maps to `[1, 1, 1, 0]`. We averaged `BCEWithLogitsLoss` across thresholds per image, then took the weighted mean across the batch using each image’s true grade. The predicted grade counts sigmoid outputs ≥ 0.5. We impose no monotonicity constraint, so even `[1, 0, 1, 0]` decodes to grade 2.

| Run | Best val QWK | Test QWK | Test macro-F1 | Referral sensitivity | Epochs (best) | Minutes |
|---|---:|---:|---:|---:|---:|---:|
| `E0` | 0.8866 | 0.8706 | 0.6725 | 0.8732 | 14 (10) | — |
| `E4_224_ordinal_s42` | 0.9154 | 0.8791 | 0.6277 | 0.8967 | 12 (8) | 14.45 |

E4 improved test QWK by **0.0085** despite four fewer exact predictions. Errors spanning at least two grades fell from 30 to 23. QWK gives a two-grade error four times the weight of a one-grade error.

Macro-F1 fell by 0.0448. Grade 4 showed the largest F1 drop, from 0.5070 to 0.3729. E4 identified only 11 of 43 grade-4 images exactly, yet 40 of 43 still met the referral threshold.

![E0 and E4 validation and test QWK, with counts of errors spanning at least two grades](figures_E4_E5/E4_formulation_comparison.png)

## E5 · Model architecture

Does EfficientNet-B0 improve QWK over ResNet-18 under the same training settings?

E5 changes only the architecture. Both E0 and E5 use weighted cross-entropy and predict the class with the highest logit.

| Run | Best val QWK | Test QWK | Test macro-F1 | Referral sensitivity | Epochs (best) | Minutes |
|---|---:|---:|---:|---:|---:|---:|
| `E0` | 0.8866 | 0.8706 | 0.6725 | 0.8732 | 14 (10) | — |
| `E5_224_efficientnet_b0_s42` | 0.8731 | 0.8241 | 0.5803 | 0.7746 | 6 (2) | 7.31 |

EfficientNet-B0 used **64.1% fewer trainable parameters** than ResNet-18. Test QWK fell by 0.0465, macro-F1 by 0.0922 and referral sensitivity by 9.86 percentage points. Validation QWK peaked in epoch 2 despite training loss decreasing through epoch 6.

E0 training time was unavailable. On MPS, [E5](E4_E5/E5_224_efficientnet_b0_s42/E5_224_efficientnet_b0_s42_learning_curves.png) ran for half as many epochs as [E4](E4_E5/E4_224_ordinal_s42/E4_224_ordinal_s42_learning_curves.png), with similar time per epoch (1.22 vs 1.20 minutes).

![E0 and E5 validation and test QWK, with trainable parameter counts](figures_E4_E5/E5_architecture_comparison.png)

## Held-out errors

| Run | Exact grade | Off by 1 | Off by ≥ 2 | Grade 2 → 1 | Missed / false referrals | Referral specificity |
|---|---:|---:|---:|---:|---:|---:|
| `E0` | 428 | 66 | 30 | 19 | 27 / 11 | 0.9646 |
| `E4_224_ordinal_s42` | 424 | 77 | 23 | 17 | 22 / 14 | 0.9550 |
| `E5_224_efficientnet_b0_s42` | 400 | 88 | 36 | 35 | 48 / 6 | 0.9807 |

A grade of 2 or above counts as a referral. Of 213 positive cases, E4 missed five fewer than E0, raising sensitivity by 2.35 percentage points at the cost of three additional false referrals. In E5, grade 2 misclassified as grade 1 accounted for 35 of 48 misses.

The [summary CSV](E4_E5_summary.csv) combines all three runs. We derived E0 error counts and specificity from its [confusion matrix](E0_confusion_matrix.png) and checked [E4](E4_E5/E4_224_ordinal_s42/E4_224_ordinal_s42_confusion_matrix.png) and [E5](E4_E5/E5_224_efficientnet_b0_s42/E5_224_efficientnet_b0_s42_confusion_matrix.png) against saved predictions.

## Reproduction and team handoff

Run `06_kod_2_E4_E5.ipynb` in order from the project root with `outputs/split.csv` and the original PNGs in `data/train_images/`. Set `RUNS = ["E4", "E5"]` or select one run. Choose a new `SUFFIX` to repeat a completed run.

We fine-tuned all layers from `IMAGENET1K_V1` with new output heads. Training used shuffling without replacement, horizontal and vertical flips, colour jitter and grade weights `[0.41, 1.98, 0.73, 3.79, 2.49]`. All splits used resizing and ImageNet normalization. Adam started at `1e-4` with cosine annealing over 15 epochs. Four epochs without improvement triggered early stopping. Ties in validation QWK at four decimals kept the earlier checkpoint.

E4 had the highest validation QWK of these three runs (**0.9154**, epoch 8). Load `outputs/E4_E5/E4_224_ordinal_s42/E4_224_ordinal_s42_best.pt` into a four-output ResNet-18 and apply the E4 decoder. Checkpoints stay local.

## Scope

E0 was trained separately. With one seed per configuration, the observed differences do not establish statistical significance. Patient identifiers were unavailable, so we could verify separation only for recorded duplicate groups.
