# Bootstrap confidence intervals

Paired bootstrap, 2000 resamples, seed 0, n=550 held-out test images.
All arms share one test split, so each resample is applied to every arm at once;
the contrast intervals below are therefore paired differences, not independent ones.

## Per-arm metrics (point estimate [95% CI])

| Arm | GPU-hr | QWK | Accuracy | OvR AUC | rDR AUC |
|---|---|---|---|---|---|
| EfficientNet-B0 @224 (Ben Graham) | 0.0727 | 0.8709 [0.8402, 0.8987] | 0.7764 [0.7418, 0.8109] | 0.9230 [0.9053, 0.9397] | 0.9750 [0.9632, 0.9849] |
| EfficientNet-B0 @448 (Ben Graham) | 0.1734 | 0.8722 [0.8354, 0.9037] | 0.8255 [0.7927, 0.8564] | 0.9398 [0.9226, 0.9541] | 0.9770 [0.9651, 0.9869] |
| MedSigLIP probe (Ben Graham) | 0.0918 | 0.8781 [0.8469, 0.9073] | 0.8236 [0.7909, 0.8564] | 0.9464 [0.9326, 0.9595] | 0.9855 [0.9776, 0.9919] |
| MedSigLIP probe (raw crop) | 0.1265 | 0.9110 [0.8869, 0.9337] | 0.8545 [0.8255, 0.8836] | 0.9547 [0.9407, 0.9673] | 0.9864 [0.9786, 0.9925] |
| MedGemma-4B QLoRA (Ben Graham) | 8.1051 | 0.8837 [0.8518, 0.9103] | 0.8127 [0.7800, 0.8455] | 0.9432 [0.9298, 0.9552] | 0.9813 [0.9720, 0.9890] |

## Paired contrasts (difference A - B)

| A | B | ΔQWK [95% CI] | P(A>B) | Separates 0? |
|---|---|---|---|---|
| MedSigLIP probe (raw crop) | MedSigLIP probe (Ben Graham) | +0.0328 [+0.0119, +0.0566] | 1.000 | **yes** |
| MedSigLIP probe (raw crop) | MedGemma-4B QLoRA (Ben Graham) | +0.0273 [+0.0032, +0.0547] | 0.991 | **yes** |
| MedGemma-4B QLoRA (Ben Graham) | MedSigLIP probe (Ben Graham) | +0.0055 [-0.0227, +0.0310] | 0.677 | no |
| MedSigLIP probe (Ben Graham) | EfficientNet-B0 @448 (Ben Graham) | +0.0059 [-0.0255, +0.0409] | 0.644 | no |

### Reading this

- A contrast whose 95% interval excludes 0 is a difference the test set can actually support.
- One that includes 0 is within sampling noise: report it as 'no detectable difference',
  not as a win, however suggestive the point estimate looks.
- With n=550 and a 5-class ordinal metric, intervals of ±0.02-0.04 QWK are expected;
  gaps smaller than that cannot be resolved without a larger test set.
