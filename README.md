# MNIST Digit Classification

**Goal:** Classify handwritten digits (0–9) using machine learning models.  
**Dataset:** scikit-learn's built-in `load_digits` (8x8 images).  
**Tech stack:** Python, scikit-learn, pandas, matplotlib, Streamlit (optional app).

## 1. Problem
Multiclass classification with 10 classes (digits 0–9).

## 2. Data
Loaded from `sklearn.datasets.load_digits()` (no external download required).  
Each sample is an 8x8 grayscale image.

## 3. Approach
- EDA → visualize a few digit images  
- Baseline: Logistic Regression  
- Compare: k-Nearest Neighbors, Random Forest, SVM  
- Validation: Stratified K-Fold cross-validation

## 4. Results
Report accuracy, confusion matrix, per-class metrics.

## 5. Reproducibility
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook

streamlit run app/app.py (optional)
