# Predicting Student Academic Performance Using Machine Learning

## Executive Summary

Student success is one of the most important goals for educational institutions. However, identifying students who may struggle academically often occurs too late for meaningful intervention. This project applies machine learning techniques to predict student academic performance using demographic, behavioral, and educational features.

The primary objective is to determine which factors most strongly influence final grades and develop a predictive model that can help educators identify students who may benefit from early academic support.

---

## Business Problem

Schools frequently rely on final examination results to identify struggling students. By that point, opportunities for early intervention may have already passed.

A predictive model can enable teachers and administrators to:

- Detect at-risk students earlier
- Allocate tutoring resources more effectively
- Improve graduation rates
- Support evidence-based educational decisions

---

## Research Question

Which demographic, behavioral, and academic factors are the strongest predictors of student academic performance, and how accurately can machine learning models predict final grades?

---

## Objectives

- Predict students' final grades using machine learning
- Identify the most influential academic and behavioral factors
- Compare multiple regression models
- Provide recommendations that educators can implement

---

## Dataset

**Source:** [UCI Machine Learning Repository — Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance)

| File | Description |
|---|---|
| `data/student-mat.csv` | Mathematics course performance (primary analysis dataset) |
| `data/student-por.csv` | Portuguese course performance |

- **Observations:** 395 students (Mathematics)
- **Features:** 33 original variables (+ engineered features)
- **Target:** `G3` (final grade, 0–20 scale)
- **Format:** Semicolon-delimited CSV (`sep=";"`)

**Feature groups include:**

- Demographics (age, sex, address)
- Parent education and occupation
- Study time and absences
- Prior failures
- Family support and internet access
- Previous period grades (`G1`, `G2`)

---

## Methodology

1. Data cleaning (missing values, duplicates, outlier review)
2. Exploratory data analysis and visualization
3. Feature engineering
4. Baseline model: Multiple Linear Regression
5. Model evaluation (RMSE, MAE, R²)
6. *(Planned for Module 24)* Ridge / Lasso, PCA, and ensemble models

---

## Evaluation Metrics

| Metric | Purpose |
|---|---|
| **RMSE** (primary) | Penalizes larger prediction errors; useful for identifying costly misses on at-risk students |
| **MAE** | Average absolute error in grade points (easy to interpret) |
| **R²** | Share of final-grade variance explained by the model |

---

## Results

### EDA Findings

- Previous grades (`G1`, `G2`) show the strongest positive correlation with final grade (`G3`)
- Higher weekly study time is generally associated with better final grades
- More prior failures are associated with lower final grades
- Absences show a moderate negative relationship with academic performance and include high-side outliers worth monitoring
- Parental education and family support show modest positive associations with achievement
- The dataset has **no missing values** and **no duplicate rows**; 38 students have `G3 = 0` and were retained as an at-risk group

### Feature Engineering

Derived features created for modeling:

- `avg_parent_edu` — average of mother/father education
- `grade_trend` — change from `G1` to `G2`
- `high_absences` — above-median absence flag
- `alcohol_use` — average of weekday/weekend alcohol use

### Baseline Model Performance

**Model:** Multiple Linear Regression (with one-hot encoding for categorical features)  
**Split:** 80% train / 20% test (`random_state=42`)

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Baseline (includes `G1`/`G2`) | 2.378 | 1.660 | 0.724 |
| Early intervention (excludes `G1`/`G2`) | 4.281 | 3.497 | 0.106 |

**Interpretation:** When prior period grades are available, the baseline explains about **72%** of final-grade variance and is typically within ~1.7 grade points (MAE). Without `G1`/`G2`, predictive power drops sharply, confirming that early-warning systems will need stronger behavioral features and/or more flexible models in Module 24.

### Research Question — Initial Answer

Demographic and behavioral factors contribute to performance, but **previous academic outcomes are currently the strongest predictors** of final grades. The linear regression baseline provides a clear benchmark for later model comparisons.

### Key Visualizations

![Distribution of Final Grades](images/01_final_grade_distribution.png)

![Correlation Heatmap](images/07_correlation_heatmap.png)

![Study Time vs Final Grade](images/08_study_time_vs_final_grade.png)

![Absences vs Final Grade](images/09_absences_vs_final_grade.png)

![Failures vs Final Grade](images/10_failures_vs_final_grade.png)

![Baseline Model Diagnostics](images/19_baseline_model_diagnostics.png)

---

## Business Recommendations

- Monitor students with increasing absences
- Provide tutoring for students with poor previous grades
- Encourage structured study schedules
- Use predictive analytics for early intervention
- Treat repeated failures as a high-priority support signal

---

## Future Work

- Random Forest
- Gradient Boosting
- XGBoost
- Explainable AI (SHAP)
- Interactive Dashboard

---

## Technologies

- Python
- Pandas / NumPy
- Matplotlib / Seaborn / Plotly
- Scikit-learn
- Jupyter Notebook

---

## Getting Started

```bash
# Create and activate a virtual environment (optional but recommended)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Launch the notebook
jupyter notebook student_performance_capstone.ipynb
```

---

## Repository Structure

```text
Student-Performance-Prediction/
├── data/
│   ├── student-mat.csv      # Mathematics dataset
│   └── student-por.csv      # Portuguese dataset
├── images/                  # EDA and model figures
├── student_performance_capstone.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## Notebook

Primary analysis notebook: [`student_performance_capstone.ipynb`](student_performance_capstone.ipynb)
