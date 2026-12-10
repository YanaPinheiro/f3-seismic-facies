# F3 Seismic Facies Segmentation (`f3-seismic-facies`)

> Multi-seed experimental benchmark for 6-class seismic facies segmentation on the F3 Netherlands dataset (Alaudah et al., 2019), comparing **Scratch ExactUNet** and **SimCLR** self-supervised pretraining followed by fine-tuning across label fractions, noise stress tests, and 4-channel physical attributes.

## 1. Project Overview

This repository organizes the code and lightweight experimental artifacts for 6-class seismic facies segmentation on the F3 Netherlands benchmark (Alaudah et al., 2019). Drawing on contrastive self-supervised learning with SimCLR (Chen et al., 2020), masked autoencoding concepts (He et al., 2021), and few-labeled seismic image segmentation (Monteiro et al., 2022), the project investigates:

* **Training Paradigms:** Supervised training from scratch (`Scratch`) versus self-supervised contrastive pretraining (`SimCLR`) with downstream fine-tuning using `ExactUNet`.
* **Label Efficiency:** Performance evaluation across limited and full labeled subsets (1%, 5%, 10%, and 100% label fractions) over multiple random seeds.
* **Input Representations & Robustness:** 4-channel physical attributes and resilience under noise perturbations and spatial uncertainty.
* **Diagnostic Evaluation:** Quantitative and visual diagnostics including mIoU, MCC, confusion matrices, UMAP embeddings, ROC curves, and spatial entropy maps.

## 2. Pipeline Workflow

```mermaid
flowchart TD
    A["F3 Netherlands Dataset (Alaudah et al., 2019)"] --> B["Data Preparation & 4-Channel Physical Attributes"]
    B --> C1["Supervised Baseline: Scratch ExactUNet"]
    B --> C2["Self-Supervised Pretraining: SimCLR"]
    C2 --> D["Downstream Fine-Tuning: ExactUNet"]
    C1 --> E["Multi-Seed Evaluation (1%, 5%, 10%, 100% Labels)"]
    D --> E
    E --> F["Noise Stress Tests, Uncertainty & Diagnostics (mIoU, MCC, UMAP, ROC)"]
f3-seismic-facies/
├── README.md                  # Project overview, workflow, file policy, and references
├── .gitignore                 # Ignored temporary files, large archives, weights, and arrays
├── f3-tarefa-final.ipynb      # Main Kaggle notebook (data setup, training, evaluation, exports)
└── results/                   # Lightweight evaluation summaries (CSVs and figures, when added)
```
## 3. Repository Structure

```text
f3-seismic-facies/
├── README.md                  # Project overview, workflow, file policy, and references
├── .gitignore                 # Ignored temporary files, large archives, weights, and arrays
├── f3-tarefa-final.ipynb      # Main Kaggle notebook (data setup, training, evaluation, exports)
└── results/                   # Lightweight evaluation summaries (CSVs and figures, when added)
```

> **Note on Large Files & Dataset Storage:** Raw F3 seismic volumes, large intermediate arrays (`.npy`, `.npz`), model checkpoints (`.pt`, `.pth`), and full output archives (such as `f3_outputs.zip` at ~401 MB) are excluded from standard Git commits due to GitHub's 100 MB per-file limit and are kept locally or loaded on demand during notebook execution.

## 4. Reproducibility & Workflow

1. **Dataset Preparation:** The F3 Netherlands dataset (Alaudah et al., 2019) is downloaded and extracted inside the notebook environment rather than committed directly to the repository.
2. **Multi-Seed Experiments:** Execute the training and evaluation cells in `f3-tarefa-final.ipynb` across the configured random seeds and label fractions.
3. **Repository Sync:** After updating the notebook in Kaggle, push changes to the `main` branch of `YanaPinheiro/f3-seismic-facies` and upload lightweight tables (`.csv`) or plots (`.png`) separately as needed.

## 5. References

* Alaudah, Y., Michałowicz, P., Alfarraj, M., and AlRegib, G. (2019). A machine learning benchmark for facies classification. *arXiv preprint arXiv:1901.07659* (also published in *Interpretation*, 7(3), SE175–SE187).
* Chen, T., Kornblith, S., Norouzi, M., and Hinton, G. (2020). A simple framework for contrastive learning of visual representations. *Proceedings of the 37th International Conference on Machine Learning (ICML)*, PMLR 119, 1597–1607.
* He, K., Chen, X., Xie, S., Li, Y., Dollár, P., and Girshick, R. (2021). Masked autoencoders are scalable vision learners. *arXiv preprint arXiv:2111.06377*.
* Monteiro, B. A. A., Oliveira, H., and dos Santos, J. A. (2022). Self-supervised learning for seismic image segmentation from few-labeled samples. *IEEE Geoscience and Remote Sensing Letters*, 19, 8028805.

## Author

* **Yana Pinheiro** — Researcher in Computational Geophysics
