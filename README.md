# Fraud Detection Machine Learning Pipeline

## Overview

This repository contains an end-to-end Machine Learning pipeline designed to detect fraudulent financial transactions. Fraud detection presents a classic **imbalanced classification challenge**, where legitimate transactions overwhelmingly outnumber fraudulent ones (~99.9% vs. ~0.1%).

---

## Technical Stack & Libraries

* **Programming Language:** Python 3.x
* **Data Manipulation:** `pandas`, `numpy`
* **Data Visualization:** `plotly.express`
* **Machine Learning & Metrics:** `scikit-learn` (`DecisionTreeClassifier`, `train_test_split`, `confusion_matrix`, `classification_report`, `roc_auc_score`)

---

## Features Used in Training

The model was trained using the following **4 core features**:

1. **`type` (Transaction Type):** Categorical values mapped to numerical integers:
* `CASH_OUT`: 1
* `PAYMENT`: 2
* `CASH_IN`: 3
* `TRANSFER`: 4
* `DEBIT`: 5


2. **`amount`:** The monetary value transferred in the transaction.
3. **`oldbalanceOrg`:** The originator's account balance before the transaction.
4. **`newbalanceOrig`:** The originator's account balance after the transaction.

The target variable is `isFraud` (1 = Fraud, 0 = No Fraud).

---

## Model Choice & Training Approach

### Why Decision Tree Classifier?

The **DecisionTreeClassifier** was selected as the primary model for the following reasons:

1. **Capturing Non-Linear Rules:** Financial fraud often follows distinct conditional logic (e.g., *if type = 4 (TRANSFER) AND amount = oldbalanceOrg AND newbalanceOrig = 0*). Decision trees naturally excel at identifying these complex decision boundaries.
2. **Interpretability:** Tree structures easily map to human-readable financial compliance and auditing rules.
3. **Computational Efficiency:** Delivers low-latency inference suitable for real-time transaction processing systems.

### Training Method

* **Data Split:** Evaluated using an 80/20 Train/Test split (`test_size=0.20`, `random_state=42`).
* **Probability Prediction:** Used `predict_proba` to extract prediction probabilities for calculating the ROC-AUC score.

---

## Model Performance & Evaluation

Standard Accuracy alone can be misleading due to severe class imbalance. Therefore, the model was evaluated using **Confusion Matrix**, **Precision**, **Recall**, **F1-Score**, and **ROC-AUC Score**.

### Test Set Metrics Summary (20% Test Split)

| Metric | Value | Description / Practical Impact |
| --- | --- | --- |
| **Accuracy** | **99.9858%** | Overall correctness across 636,262 test transaction records. |
| **Precision (Class 1)** | **91.74%** | Out of all transactions flagged as fraud, 91.74% were actual fraud (low false alarm rate). |
| **Recall (Class 1)** | **97.92%** | **Successfully intercepted 97.92% of all actual fraud instances.** |
| **F1-Score (Class 1)** | **94.73%** | Harmonic mean of Precision and Recall. |
| **ROC-AUC Score** | **0.9895** | Exceptional discrimination capacity between legitimate and fraudulent transactions. |

### Confusion Matrix Breakdown

```text
                  Predicted: No Fraud (0)    Predicted: Fraud (1)
Actual: No Fraud (0)     635,373 (TN)               72 (FP)
Actual: Fraud (1)             17 (FN)              800 (TP)

```

* **True Positives (TP = 800):** 800 out of 817 fraudulent transactions were successfully caught.
* **False Negatives (FN = 17):** Only 17 fraudulent transactions were missed (critical for minimizing financial loss).
* **False Positives (FP = 72):** Only 72 legitimate transactions out of 635,445 were falsely flagged.

```
