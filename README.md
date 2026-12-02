# AI-Based Brain Tumour Segmentation, Classification and 3D Quantitative Analysis from MRI

## 1. Project Overview

This academic research prototype uses brain MRI images for tumour segmentation, slice-level classification, quantitative analysis and 3D visualization. It integrates deep learning models with a web-based application.

## 2. Project Objectives

- Preprocess and validate brain MRI data.
- Segment necrosis, edema and enhancing tumour regions.
- Classify MRI slices using a deep learning model.
- Calculate tumour volume, dimensions, surface area and shape measurements.
- Generate interactive 3D tumour visualizations.
- Integrate the modules into a web dashboard.

## 3. Dataset

- Dataset: UPENN-GBM, The Cancer Imaging Archive (TCIA).
- Source: https://www.cancerimagingarchive.net/collection/upenn-gbm/
- Licence: CC BY 4.0.
- Patients: UPENN-GBM-00002 to UPENN-GBM-00010.
- MRI modality: FLAIR.
- Total reconstructed slices: 540.
- Image dimensions: 192 × 256 pixels.

### Patient-level split

| Split | Patients | Slices |
|---|---|---:|
| Training | 00003–00009 | 420 |
| Validation | 00002 | 60 |
| Testing | 00010 | 60 |

### Segmentation labels

| Label | Region |
|---|---|
| 0 | Background |
| 1 | Necrosis |
| 2 | Edema |
| 3 | Enhancing tumour |

## 4. Deep Learning Models

**U-Net:** A compact multi-class U-Net performs pixel-level segmentation into four classes.

Checkpoint: `outputs/models/unet_multiclass_necrosis_best.pth`

**ResNet18:** A multi-label classifier predicts the presence of necrosis, edema and enhancing tumour in each MRI slice.

Checkpoint: `outputs/models/resnet18_multilabel_best.pth`

## 5. Independent Test Evaluation

Both models were evaluated on the held-out patient UPENN-GBM-00010 (60 slices). The test set was not used for training or threshold tuning.

### U-Net segmentation

| Class | Dice | IoU |
|---|---:|---:|
| Background | 0.9988 | 0.9976 |
| Necrosis | 0.0000 | 0.0000 |
| Edema | 0.3092 | 0.1829 |
| Enhancing tumour | 0.0000 | 0.0000 |
| Mean tumour | 0.1031 | 0.0610 |

### ResNet18 classification

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Necrosis | 0.1875 | 1.0000 | 0.3158 |
| Edema | 0.4054 | 1.0000 | 0.5769 |
| Enhancing tumour | 0.2727 | 1.0000 | 0.4286 |
| Macro F1 | — | — | 0.4404 |

### Results interpretation

The independent test results indicate limited generalization to the held-out patient. U-Net did not successfully segment necrosis or enhancing tumour in this test evaluation. Its edema segmentation score was also limited. ResNet18 achieved high recall but low precision, indicating many false-positive predictions.

The test set contains only one patient, so these results cannot establish general performance across a wider population.

## 6. Quantitative Analysis

The quantitative analysis module calculates tumour volume, bounding-box dimensions, centroid coordinates, surface area, surface-to-volume ratio and sphericity.

Report: `outputs/tumor_quantitative_report/tumor_quantitative_report.md`

The existing quantitative report uses an original NIfTI ground-truth mask. Its measurements are not independent test-set predictions.

## 7. 3D Visualization

The project generates 3D tumour meshes and supports GLB model output. The React dashboard uses Three.js to display interactive models with rotation and zoom.

## 8. Web Application

The application is called NeuroScan AI and includes a React frontend and FastAPI backend.

### Backend endpoints

| Endpoint | Purpose |
|---|---|
| GET / | Service information |
| GET /health | Health check |
| POST /upload-mri | MRI upload |
| POST /validate-nifti | NIfTI validation |
| POST /segment-nifti | Segmentation |
| POST /classify-nifti | Classification |
| POST /analyze-3d | 3D analysis |
| GET /3d-model/{model_id} | Retrieve 3D model |

## 9. Technologies

Python 3.11, PyTorch, Torchvision, NumPy, pydicom, NiBabel, scikit-image, Matplotlib, PyVista, VTK, Trimesh, FastAPI, React, Vite and Three.js.

## 10. Limitations and Future Work

- The dataset contains only nine patients.
- Validation and test sets each contain one patient.
- Independent test segmentation performance is low for some tumour classes.
- Classification produces a substantial number of false positives.
- More diverse MRI data and external validation are needed.
- Further work should improve class imbalance handling and model generalization.
- The prototype is not validated for clinical diagnosis.

## 11. Conclusion

The project integrates MRI preprocessing, tumour segmentation, classification, quantitative measurements, 3D visualization and a web dashboard. Independent testing demonstrates that the complete workflow can be evaluated, while also revealing important limitations in model generalization and tumour-region detection.

This is an academic research prototype, not a clinical diagnostic system.
