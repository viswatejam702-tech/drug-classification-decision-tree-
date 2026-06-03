# 💊 AI Drug Classification System using Decision Tree Machine Learning

## 📌 Project Overview

This project presents an end-to-end Machine Learning solution for drug classification using the Decision Tree algorithm. The system predicts the most suitable drug category based on patient health indicators such as Age, Gender, Blood Pressure, Cholesterol Level, and Sodium-to-Potassium Ratio.

The project follows industry-standard Machine Learning workflows including data preprocessing, entropy calculation, probability analysis, hyperparameter tuning, model evaluation, explainable AI techniques, and deployment using Streamlit.

---

## 🚀 Key Features

### Machine Learning Pipeline

* Data Cleaning and Validation
* Exploratory Data Analysis (EDA)
* Label Encoding
* Decision Tree Classification
* Entropy-Based Splitting
* Information Gain Concepts
* Probability Calculations
* Hyperparameter Optimization
* Cross Validation
* Model Serialization

### Model Evaluation

* Accuracy Score
* Precision Score
* Recall Score
* F1 Score
* Confusion Matrix
* Classification Report
* Prediction Probability Analysis

### Explainable AI

* Feature Importance Analysis
* Decision Tree Visualization
* SHAP Explainability
* Model Interpretation Dashboard

### Deployment

* Streamlit Web Application
* Interactive User Interface
* Real-Time Predictions
* Dynamic Probability Visualization
* Responsive Dashboard

---

## 📂 Project Structure

```text
Drug-Classification-Decision-Tree/

│
├── data/
│   └── drug_classification.csv
│
├── notebook/
│   └── DecisionTree_Project.ipynb
│
├── models/
│   └── drug_classifier.pkl
│
├── app.py
├── requirements.txt
├── README.md
│
└── assets/
```

---

## 📊 Dataset Features

| Feature     | Description               |
| ----------- | ------------------------- |
| Age         | Patient Age               |
| Sex         | Male/Female               |
| BP          | Blood Pressure Level      |
| Cholesterol | Cholesterol Level         |
| Na_to_K     | Sodium to Potassium Ratio |
| Drug        | Target Variable           |

---

## 🧠 Mathematical Concepts Used

### Probability

P(A) = Favorable Outcomes / Total Outcomes

### Entropy

Entropy(S) = - Σ p(x) log₂ p(x)

### Information Gain

IG(S,A) = Entropy(S) - Weighted Entropy(A)

### Accuracy

Accuracy = (TP + TN) / (TP + TN + FP + FN)

---

## ⚙️ Technologies Used

### Programming

* Python

### Data Processing

* Pandas
* NumPy

### Visualization

* Matplotlib
* Seaborn
* Plotly

### Machine Learning

* Scikit-Learn
* DecisionTreeClassifier
* GridSearchCV

### Explainable AI

* SHAP

### Deployment

* Streamlit

---

## 🔥 Hyperparameter Tuning

GridSearchCV Parameters:

```python
{
    "max_depth":[3,4,5,6,7,8,10],
    "min_samples_split":[2,5,10,15],
    "min_samples_leaf":[1,2,4,8],
    "criterion":["gini","entropy"]
}
```

---

## 📈 Model Performance

Expected Results:

| Metric           | Score      |
| ---------------- | ---------- |
| Accuracy         | 95% - 100% |
| Precision        | 95%+       |
| Recall           | 95%+       |
| F1 Score         | 95%+       |
| Cross Validation | 94%+       |

---

## 🖥️ Streamlit Application

Launch the application:

```bash
streamlit run app.py
```

Application Features:

* Real-Time Drug Prediction
* Prediction Confidence Score
* Feature Importance Dashboard
* Probability Distribution Charts
* Interactive User Inputs

---

## 📦 Installation

Clone Repository

```bash
git clone https://github.com/yourusername/drug-classification-decision-tree.git
```

Navigate to Project

```bash
cd drug-classification-decision-tree
```

Install Dependencies

```bash
pip install -r requirements.txt
```

Run Application

```bash
streamlit run app.py
```

---

## 🎯 Business Impact

Healthcare organizations can use predictive analytics to assist in drug recommendation workflows, reduce manual decision-making effort, and improve treatment consistency through data-driven insights.

---

## 🔮 Future Enhancements

* Random Forest Implementation
* XGBoost Integration
* Model Monitoring
* Docker Deployment
* AWS Deployment
* CI/CD Pipelines
* MLOps Integration
* Real-Time API Deployment

---

## 👨‍💻 Author

M.viswa Teja Reddy
Developed as a professional Machine Learning and AI Engineering project demonstrating Decision Tree Classification, Explainable AI, Hyperparameter Optimization, and Production Deployment using Streamlit.

If you find this project useful, consider giving it a ⭐ on GitHub.
