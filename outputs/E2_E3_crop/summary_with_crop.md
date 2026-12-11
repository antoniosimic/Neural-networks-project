# Black-border crop at 512 px

The crop had **lower validation QWK** (-0.0133) in this seed-42 comparison.

| Weighted 512 px input | Best val QWK | Val macro-F1 | Val referral sensitivity | Best epoch |
|---|---:|---:|---:|---:|
| Original PNGs | 0.9140 | 0.7457 | 90.6% | 9 |
| Black-border crop | 0.9007 | 0.7352 | 91.5% | 6 |

Both runs used the same starting weights, split, resolution, class weights, batch size, and training schedule. The follow-up applied the E1 crop (grayscale cutoff 10) to the original RGB images before the shared torchvision resize. The new evaluation used the 523 validation images. Differences reflect a single seed.

## Expanded experiment table

| Run | Preprocessing | Best val QWK | Historical test QWK | Training minutes |
|---|---|---:|---:|---:|
| `E2_224_weighted_s42` | original | 0.8757 | 0.8416 | 32.5 |
| `E2_384_weighted_s42` | original | 0.9081 | 0.8708 | 37.1 |
| `E2_512_weighted_s42` | original | 0.9140 | 0.8664 | 50.4 |
| `E3_512_no_weights_s42` | original | 0.9000 | 0.8749 | 24.9 |
| `E3_512_oversampling_s42` | original | 0.9102 | 0.8547 | 24.1 |
| `E2_512_weighted_crop_s42` | black-border crop | 0.9007 | — | 44.5 |

![Expanded resolution comparison](E2_resolution_with_crop.png)

![Original and cropped validation curves](weighted_512_validation_curves.png)
