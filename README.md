# 🧪 Classification Model Comparison: Ensemble Learners

An end-to-end machine learning project that evaluates and compares three state-of-the-art ensemble algorithms—**Random Forest**, **AdaBoost**, and **XGBoost**—on a real-world classification problem.

---

## 🌟 Overview
This project benchmarks the performance of high-performance classification models using the **Breast Cancer Wisconsin (Diagnostic)** dataset. It aims to provide a clear, metrics-driven comparison of:
- **Bagging** vs **Boosting** techniques.
- **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **ROC-AUC** metrics.
- Multi-metric performance visualization.

## 📊 Dataset Detail
- **Source**: `scikit-learn.datasets.load_breast_cancer`
- **Samples**: 569
- **Features**: 30 (Numeric)
- **Problem Type**: Binary Classification (Malignant vs Benign)

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.8+ installed. 

### 2. Install Dependencies
Install the required machine learning libraries using pip:
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn
```

---

## 🛠️ Usage

### Option 1: Run as a Python Script
Ideal for quick execution and generating the comparison report and plot:
```bash
python compare_models.py
```

### Option 2: Run as a Jupyter Notebook
Perfect for interactive exploration and detailed analysis:
1. Open your Jupyter interface (Notebook/Lab).
2. Load **`compare_models.ipynb`**.
3. Run all cells to see interactive visualizations and reports.

---

## 📈 Key Results

Benchmarks on the testing set (20% split):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Random Forest** | 0.965 | 0.959 | 0.986 | 0.972 | **0.995** |
| **AdaBoost** | **0.974** | **0.972** | **0.986** | **0.979** | 0.994 |
| **XGBoost** | 0.956 | 0.958 | 0.972 | 0.965 | 0.993 |

---

## 📁 File Structure
- `compare_models.py`: Main executable Python script with detailed comments.
- `compare_models.ipynb`: Interactive Jupyter Notebook with rich Markdown and visuals.
- `performance_comparison.png`: High-resolution comparison chart of all metrics.
- `README.md`: Project documentation and results summary.

---

## 🏆 Conclusion
In this comparison, **AdaBoost** slightly outperformed the other models in **Accuracy** and **F1-Score** for this specific binary classification task, while **Random Forest** maintained the highest **ROC-AUC** score. 

> [!TIP]
> **XGBoost** is typically the most versatile and powerful on larger, higher-dimensional tabular datasets.
