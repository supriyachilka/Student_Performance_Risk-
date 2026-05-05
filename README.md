# 🎓 Student Performance Risk Prediction System

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-orange?logo=scikit-learn)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![Models](https://img.shields.io/badge/Models-Logistic%20Regression%20%7C%20Decision%20Tree-purple)

> An AI-powered system to identify at-risk students early — predicting pass/fail outcomes and risk levels based on attendance, study habits, and academic performance.

---

## 📌 Project Overview

This project uses **classification models** to predict whether a student will Pass or Fail, and assigns a Risk Level (High / Medium / Low). Early detection enables timely academic intervention.

**Real-World Application:** Universities, schools, e-learning platforms, academic counselors.

---

## 🎯 Objectives

- ✅ Predict Pass / Fail outcome
- ✅ Assign risk level (High / Medium / Low Risk)
- ✅ Identify key performance indicators
- ✅ Compare Logistic Regression vs Decision Tree

---

## 📁 Project Structure

```
Student_Performance_Risk/
│
├── data/
│   └── student_performance.csv          # 900-student dataset
│
├── notebooks/
│   └── Student_Risk_Predictor.ipynb     # Full notebook
│
├── outputs/
│   ├── student_risk_dashboard.png       # Visual dashboard
│   └── model_metrics.csv
│
├── generate_and_run.py
├── requirements.txt
└── README.md
```

---

## 📊 Dataset Description

| Column | Description |
|--------|-------------|
| `attendance` | Attendance percentage (40–100%) |
| `study_hours` | Daily study hours |
| `assignments_completed` | Assignments done out of 10 |
| `internal_marks` | Internal exam score (0–100) |
| `risk_level` | High / Medium / Low Risk |
| `final_result` | **Target** — Pass / Fail |

---

## 🤖 Machine Learning Models

| Model | Accuracy |
|-------|----------|
| Logistic Regression | **~98.9%** |
| Decision Tree (depth=4) | **~87.2%** |

---

## 📈 Key Insights

- ⚠️ Students with **attendance < 65%** have very high fail probability
- 📚 **Study hours > 4/day** significantly reduces fail risk
- 📝 **Assignment completion** strongly correlates with marks
- 🎯 Internal marks are the most predictive single feature

---

## 🚀 How to Run

```bash
cd Student_Performance_Risk
pip install -r requirements.txt

# Script
python generate_and_run.py

# Notebook
jupyter notebook notebooks/Student_Risk_Predictor.ipynb
```

---

## 📦 Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
```

---

## 📷 Dashboard Preview

![Dashboard](outputs/student_risk_dashboard.png)

---

## 👤 Author

**Your Name**  
Data Science Enthusiast | Python Developer  
📧 yourmail@email.com | 🔗 [LinkedIn](https://linkedin.com)

---

> ⭐ Star this repo if you found it helpful!
