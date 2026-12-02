# Diabetic Retinopathy Grading: CNN vs. MedSigLIP vs. MedGemma-4B

A controlled benchmark comparing a standard CNN, a frozen medical vision encoder (**MedSigLIP-448**), and a 4-bit QLoRA fine-tuned VLM (**MedGemma-4B**) on the **APTOS 2019** Diabetic Retinopathy dataset (ICDR Grades 0–4).

All models are evaluated on the exact same stratified Train/Val/Test split (Test $N = 550$) using a single Kaggle T4 GPU (16 GB VRAM).

---

## Benchmark Results (Held-Out Test Split, N = 550)

| Model | Preprocessing | Trainable Params | GPU Hrs (T4) | Test QWK | OvR AUC | rDR AUC ($\ge 2$) | Grade 1 Sens | Grade 3 Sens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| EfficientNet-B0 (224×224) | Ben Graham | 4,013,953 | 0.07 | 0.8709 | 0.9230 | 0.9750 | 0.5000 | 0.3448 |
| EfficientNet-B0 (448×448) | Ben Graham | 4,013,953 | 0.17 | 0.8722 | 0.9398 | 0.9770 | 0.6429 | 0.3448 |
| MedSigLIP Linear Probe | Ben Graham | 5,765 | 0.09 | 0.8781 | 0.9464 | 0.9855 | **0.6786** | 0.1724 |
| Zero-Shot MedGemma-4B | Ben Graham | 0 | ~0.15 | 0.7456 | 0.6894 | 0.9404 | — | — |
| MedGemma-4B QLoRA (3 ep) | Ben Graham | 11,898,880 | 8.11 | 0.8837 | 0.9432 | 0.9813 | 0.4286 | 0.0345 |
| **MedSigLIP Linear Probe** | **Raw Circle-Crop** | **5,765** | **0.09** | **0.9110** | **0.9547** | **0.9864** | 0.6429 | **0.3793** |

* **QWK:** Quadratic Weighted Kappa (ordinal agreement across Grades 0–4).
* **rDR AUC:** Binary ROC-AUC for Referable DR (Grades 2, 3, 4 vs. Grades 0, 1).

---

## Key Findings

1. **Frozen MedSigLIP Beats QLoRA MedGemma-4B at ~1% of the GPU Cost:** A linear probe on frozen MedSigLIP-448 embeddings (`5,765` trainable params, `0.09` GPU hrs) achieved **0.9110 QWK** and **0.9864 rDR AUC**, outperforming 3-epoch MedGemma-4B QLoRA (`8.11` GPU hrs).
2. **Classic CNN Preprocessing Hurts Foundation Models:** Ben Graham local color normalization helps ImageNet CNNs, but dropped MedSigLIP Test QWK by **-0.0329** (`0.9110` → `0.8781`) because grey high-pass images are out-of-distribution for MedSigLIP's natural-color EyePACS pretraining. *(Note: MedGemma QLoRA was trained on Ben Graham images and would likely also improve on raw circle-cropped inputs.)*
3. **Aggregate QWK Hides Minority-Class Failures:**
   * Downsampling EfficientNet-B0 from `448×448` to `224×224` barely changed QWK (`-0.0013`), yet caused a **~15% sensitivity drop** on Grade 1 (Mild) and Grade 2 (Moderate) DR due to loss of microaneurysm detail.
   * MedGemma QLoRA reached `0.8837` QWK while collapsing Grade 3 (Severe NPDR) sensitivity to `3.45%`.
4. **Retinal IQA Quality Gate:** An OpenCV heuristic IQA filter (blur, exposure, field-of-view) flagged 11.7% of images (`88.3%` pass rate). On the test split, MedSigLIP (Raw) QWK dipped slightly on failed images (`0.9118` pass vs. `0.9008` fail, with similar ~85% accuracy), showing that simple pixel heuristics are a coarse proxy and a learned IQA classifier is preferable for clinical deployment.

---

## Repository Structure

```text
dr-grading-foundation-models/
├── README.md
├── requirements.txt
└── notebooks/
    ├── 01_prep_and_splits.ipynb     # Stratified 70/15/15 splits, Ben Graham prep, & OpenCV IQA
    ├── 02_cnn_baseline.ipynb        # EfficientNet-B0 (448x448 vs. 224x224 ablation)
    ├── 03_medsiglip_probe.ipynb     # Frozen MedSigLIP-448 linear & MLP probes
    ├── 04_medgemma_qlora.ipynb      # Zero-shot & 4-bit NF4 QLoRA MedGemma-4B
    └── 05_ablations_and_iqa.ipynb   # Raw vs. Ben Graham ablation, C-grid, & IQA error analysis