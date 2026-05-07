<div align="center">

# 🚗 Vehicle Classification using Deep Convolutional Neural Networks
### Replication Study of the IDMT-Traffic Vehicle Classification Benchmark arXiv:2104.13620

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Replication](https://img.shields.io/badge/Replication-Verified-brightgreen.svg)
![Status](https://img.shields.io/badge/Status-Complete-success.svg)


[📄 Original Paper](https://arxiv.org/pdf/2104.13620) 


</div>

---

## 🎯 About this Project

This repository presents an **independent replication** of the
vehicle classification results reported in:

> **"IDMT-Traffic: An Open Benchmark Dataset for Acoustic Traffic Monitoring Research"**    
> https://arxiv.org/pdf/2104.13620


In the __IDMT-Traffic classification benchmark__ , audio recordings of vehicles passing are classified into 4 types (car, truck, motorcycle, and no vehicle).  The audio files are represented as mel-spectrograms. The mel-spectrograms are used to train three different convolutional neural network (CNN) architectures for the classification task: VGG, SqueezeNet, and ResNet-RN1. While ResNet-RN1 was designed for audio classification, VGG and SqueezeNet were originally intended for computer vision tasks.   


This project:

- **Validates** the claims made in the original paper through independent
  implementation
- **Documents** the dataset characteristics, design decisions, and implementation assumptions
- **Provides** a well-documented codebase for the research community

---



## 📈 Replication Results Summary

### Confusion Matrix Comparison

<div align="center">
<table>
<tr>
<td align="center"><b>Original Paper</b></td>
<td align="center"><b>Replication</b></td>
</tr>
<tr>
<td><img src="assets/confusion_matrix_original.png" width="400"/></td>
<td><img src="assets/confusion_matrix_replicated.jpeg" width="400"/></td>
</tr>
</table>
</div>

__The following benchmarking results from the paper have been replicated:__
- For the VGG architecture, the truck-to-car confusion is the most prominent misclassification.
- VGG and ResNet perform comparably well.
- All models almost perfectly recognize the no-vehicle class.

### Per-Class F1-Score Comparison

<div align="center">
<table>
<tr>
<td align="center"><b>Original Paper</b></td>
<td align="center"><b>Replication</b></td>
</tr>
<tr>
<td><img src="assets/f_scores_original.png" width="400"/></td>
<td><img src="assets/f_scores_replication.png" width="400"/></td>
</tr>
</table>
</div>

__The following benchmarking results from the paper have been replicated:__

- In all models, the best scores are obtained for the no-vehicle class.
- In all models, large scores are obtained for the car and truck classes and low scores for the truck class.
- VGG and ResNet perform comparably well, and SqueezeNet exhibits a lower score for the motorcycle class.


#### Per-Class F1-Score Percentage of Deviation Original vs. Replication
<div align="center">
<table>
<tr>
<td align="center"><b>Percentage of Deviation</b></td></tr>
<tr>
<td><img src="assets/f_scores_percentage_of_deviation.png" width="320"/></td>
</tr>
</table>
</div>

- __No vehicle:__ ✅ all models <1% of deviation

- __Car:__ ✅  all models 1%<deviation<5%

- __Truck:__ ⚠️  all models 18%<deviation<25%

- __Motorcycle:__  ✅ all models 1%<deviation<7.5%


---

## 📓 Notebooks

The analysis pipeline is organized into four sequential notebooks, each
with self-contained explanations:

| # | Notebook | Description | Key Outputs |
|---|----------|-------------|-------------|
| 01 | **IDMT-Traffic Benchmark - Dataset Exploration and Verification** | Audio metadata, train, validation, and test splits, Mel-spectrogram representation | Dataset replication according to the original paper |
| 02 | **Model Architecture and Implementation** | CNN architectures and implementation implementation with paper cross-references | Verified model implementations |
| 03 | **Model Training and Validation** | Full training with paper's hyperparameters | Trained models, loss curves |
| 04 | **Evaluation - Confusion matrices and F-scores** | Confusion matrices, F-scores, error analysis | Replication metrics, comparison tables |

---
## 🔧 Installation Requirements

- Python ≥ 3.9
- PyTorch ≥ 2.5
- CUDA ≥ 11.7 (for GPU training)
- See `requirements.txt` for a complete list


---

## 🛠️ Technical Skills Demonstrated

This project showcases proficiency in the following areas:

### Deep Learning & Computer Audition
- [x] CNN architecture design and implementation from paper descriptions
- [x] Adaptation of computer vision architectures (VGG, ResNet, and SqueezeNet) to work with audio representations
- [x] Multi-class classification with imbalanced datasets

### Software Engineering
- [x] Modular, object-oriented Python codebase
- [x] Docstring documentation

### Data Science & Analysis
- [x] Rigorous exploratory data analysis
- [x] Confusion matrix analysis and error diagnostics
- [x] Evaluation of model performance
- [x] Publication-quality visualizations (matplotlib)

### Research & Communication
- [x] Scientific paper comprehension and implementation
- [x] Clear documentation of methodology and assumptions
- [x] Reproducibility assessment methodology


---
