# E2 and E3 · Resolution and class balance

Five ResNet-18 runs used original APTOS 2019 PNGs, the tracked duplicate-grouped split, seed 42, FP32, and a common batch size of 32. Models were selected by validation QWK. The 524-image test partition was evaluated after both decisions were recorded.

All 3,662 input IDs and 3,510 perceptual-hash groups matched the tracked split. Original image dimensions and file-size statistics matched the saved dataset analysis.

## E2 · Input resolution

| Run | Best val QWK | Test QWK | Test macro-F1 | Referral sensitivity | Epochs (best) | Minutes |
|---|---:|---:|---:|---:|---:|---:|
| `E2_224_weighted_s42` | 0.8757 | 0.8416 | 0.6168 | 0.8169 | 10 (6) | 32.5 |
| `E2_384_weighted_s42` | 0.9081 | 0.8708 | 0.6469 | 0.8732 | 10 (6) | 37.1 |
| `E2_512_weighted_s42` | 0.9140 | 0.8664 | 0.6590 | 0.8404 | 13 (9) | 50.4 |

`E2_512_weighted_s42` led the next highest validation QWK by 0.0059.
Its training duration was 1.55× the 224 px control under the same batch size and hardware. Reported run durations include early stopping.

The 224 px E2 run is the matching control for these comparisons.

![Resolution comparison](figures_E2_E3/E2_resolution_comparison.png)

## E3 · Class balancing

| Run | Best val QWK | Test QWK | Test macro-F1 | Referral sensitivity | Epochs (best) | Minutes |
|---|---:|---:|---:|---:|---:|---:|
| `E2_512_weighted_s42` | 0.9140 | 0.8664 | 0.6590 | 0.8404 | 13 (9) | 50.4 |
| `E3_512_no_weights_s42` | 0.9000 | 0.8749 | 0.6664 | 0.9108 | 10 (6) | 24.9 |
| `E3_512_oversampling_s42` | 0.9102 | 0.8547 | 0.6525 | 0.8779 | 9 (5) | 24.0 |

`E2_512_weighted_s42` led the next highest validation QWK by 0.0038.
The weighted comparison reuses the selected E2 run.

![Balancing comparison](figures_E2_E3/E3_balancing_comparison.png)

## Held-out errors

| Run | 0 → 1 / 1 → 0 | 2 → 3 / 3 → 2 | Grade 3 recall | Missed / false referrals |
|---|---:|---:|---:|---:|
| `E2_224_weighted_s42` | 4 / 8 | 12 / 10 | 51.9% | 39 / 7 |
| `E2_384_weighted_s42` | 6 / 5 | 14 / 8 | 63.0% | 27 / 10 |
| `E2_512_weighted_s42` | 4 / 5 | 8 / 10 | 44.4% | 34 / 8 |
| `E3_512_no_weights_s42` | 2 / 7 | 5 / 12 | 48.1% | 19 / 16 |
| `E3_512_oversampling_s42` | 4 / 5 | 5 / 13 | 40.7% | 26 / 12 |

An image is classified as a referral at predicted grade 2 or above. Confusion plots give both counts and row percentages. Per-class metrics and prediction files accompany the report.

## Handoff for Andrej

Use **512 × 512**, **weighted loss**, original APTOS training PNGs, seed **42**, and batch size **32**. The training sampler used shuffle without replacement and loss weights `[0.41, 1.98, 0.73, 3.79, 2.49]`. The selected checkpoint was `outputs/checkpoints_E2_E3/E2_512_weighted_s42_best.pt` (epoch 9, validation QWK **0.9140**, SHA-256 `c701b043a6cf5a5e9e0ad74536b7032d21718d7b9e068c27040c7003208e87b3`). The checkpoint stays local and can be regenerated with the runner.

## Scope

These are single-seed comparisons. E3 measures balance only at the selected resolution, and small score differences have unknown run-to-run uncertainty. E0 and E1 test results were already visible to the team. The split separates the recorded duplicate groups. Patient identifiers are unavailable.
