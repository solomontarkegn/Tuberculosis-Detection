# Tuberculosis Detection from Chest X-ray Images

Machine Learning-Based Tuberculosis Detection from Chest X-ray Images Using Deep Learning and
Traditional Machine Learning Algorithms. Individual project by Solomon Tarkegn.

> **Academic research prototype. Not a clinically validated diagnostic system.**
> Do not use it to make decisions about any person's health.

The goal is screening support: flag chest X-rays that should be followed by a TB test, for places
with limited access to radiologists, such as many clinics in Ethiopia.

## Status

| Component | Implemented | Evaluated on TBX11K |
|---|---|---|
| Custom CNN (baseline) | yes | tuning set |
| ResNet-18 transfer learning | yes | not yet |
| SVM, Naive Bayes, K-Means | yes | not yet |
| Batch normalisation correction | yes | not yet |
| Grad-CAM agreement with radiologists' boxes | yes | not yet |
| Offline demo | yes | two illustrative images |

## Results so far

Custom CNN on the **tuning set** (990 images, 90 TB-positive). These are not test results: the same
set was used to choose the training epoch and the decision threshold.

| Sensitivity | Specificity | Precision | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| 0.900 | 0.957 | 0.675 | 0.978 | 0.885 |

Known problem: training is unstable and the threshold is very high (0.997), so the model can miss
TB cases that it scores highly.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

**On Google Colab (recommended for training).** Upload `src/`, `notebooks/` and `models/` to
`MyDrive/tb-detection`, select a T4 GPU, and run the notebooks in order:

1. `notebooks/01_setup_and_data.ipynb`: download the dataset and build the splits
2. `notebooks/02_train_cnn.ipynb`: train the custom CNN
3. `notebooks/03_models_and_evaluation.ipynb`: other models, final test and Grad-CAM

**On your own computer** (slow without a GPU):

```bash
python src/download_data.py                              # about 3.3 GB
python src/prepare_data.py --data-root data/TBX11K
python src/train_cnn.py --data-root data/TBX11K          # replaces models/cnn.pt
python src/run_all.py                                    # everything after the CNN
```

**Demo** (needs a trained model in `models/`, works offline):

```bash
python demo/app.py      # then open http://127.0.0.1:8000
```

## Layout

| Path | Contents |
|---|---|
| `src/` | data preparation, models, training, evaluation, Grad-CAM |
| `notebooks/` | Colab notebooks |
| `demo/` | offline web demo |
| `data/splits/` | train, tune and test file lists |
| `models/` | trained weights |
| `results/` | metrics and plots |
| `report/` | project report (LaTeX and PDF) |

## Data Source

**Type:** public dataset (not self-collected, not synthetic). The images are not included in this
repository.

- **Dataset:** TBX11K, https://github.com/yun-liu/Tuberculosis
- **Size:** 11,200 chest X-rays, PNG, 512x512. This project uses the 8,400 with public labels.
- **Collection:** gathered with hospitals in China; each image is from a different person.
  Collection dates are not stated in the paper consulted.
- **Labels:** confirmed by diagnostic microbiology; TB areas boxed by one radiologist and reviewed
  by a second.
- **Ethics:** the providers de-identified the images, and government institutions exempted the
  dataset. Individual patient consent is not described.
- **License:** the repository places its *code* under CC BY-NC-SA 4.0. No separate license for the
  images was found there, so they are used for non-commercial academic research only.

### Labels

| Original | Used as |
|---|---|
| Healthy; sick but non-TB | TB-negative |
| Active TB; latent TB; both | TB-positive |
| Uncertain TB (10 images, official test set only) | excluded |

### Splits

| Split | Source | Negative | Positive |
|---|---|---|---|
| train | 85% of official training set | 5,100 | 510 |
| tune | 15% of official training set | 900 | 90 |
| test | official validation set | 1,600 | 200 |

Labels for the official test set are not public, so results here are not directly comparable with
published scores on that set. One TB image in the training set has no bounding box; it stays
TB-positive. Montgomery, Shenzhen, DA and DB images in the archive are not used.

## Citations

- Y. Liu, Y.-H. Wu, Y. Ban, H. Wang, M.-M. Cheng. "Rethinking Computer-Aided Tuberculosis
  Diagnosis." CVPR 2020, pp. 2646-2655.
- Y. Liu, Y.-H. Wu, S.-C. Zhang, L. Liu, M. Wu, M.-M. Cheng. "Revisiting Computer-Aided
  Tuberculosis Diagnosis." IEEE TPAMI, 46(4), 2024, pp. 2316-2332.
