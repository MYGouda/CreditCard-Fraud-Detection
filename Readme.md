# 💳 Credit Card Fraud Detection using Random Forest

## 📌 Project Overview

This project implements a **Credit Card Fraud Detection** system using the **Random Forest Classifier**. The objective is to accurately identify fraudulent credit card transactions while handling the highly imbalanced nature of the dataset.

The project demonstrates a complete machine learning pipeline, including data loading, preprocessing, model training, evaluation, and visualization.

---

## 📊 Dataset

The dataset contains anonymized credit card transactions made by European cardholders.

**Features**

* **Time** – Seconds elapsed between each transaction and the first transaction.
* **V1 – V28** – PCA-transformed features to protect confidential information.
* **Amount** – Transaction amount.
* **Class**

  * **0** – Legitimate transaction
  * **1** – Fraudulent transaction

> **Dataset Source:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

---

## 🚀 Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn

---

## ⚙️ Project Workflow

1. Load the dataset
2. Check for missing values
3. Split the features and target variable
4. Perform a stratified train-test split
5. Train a Random Forest Classifier with balanced class weights
6. Predict fraudulent transactions
7. Evaluate the model using multiple performance metrics
8. Visualize the results

---

## 📈 Model Evaluation

The model is evaluated using:

* Accuracy Score
* Classification Report
* Confusion Matrix
* ROC Curve
* ROC-AUC Score

These metrics provide a comprehensive evaluation of the model, especially for an imbalanced classification problem.

---

## 📂 Project Structure

```text
CreditCard-Fraud-Detection/
│
├── credit_card_fraud_detection.py
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── creditcard.csv
└── images/
    ├── Confusion Matrix of Fraud Detection.png
    └── ROC Curve.png
```

---

## ▶️ Installation

Clone the repository:

```bash
git clone https://github.com/MYGouda/CreditCard-Fraud-Detection.git
```

Move into the project directory:

```bash
cd CreditCard-Fraud-Detection
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Download the dataset from Kaggle and place `creditcard.csv` inside the `data` folder.

Run the project:

```bash
python credit_card_fraud_detection.py
```

---

## 📊 Output

The project generates:

* Confusion Matrix
* ROC Curve

These figures are automatically saved as PNG images.

---

## 🔮 Future Improvements

* Hyperparameter tuning with GridSearchCV
* Feature importance analysis
* Precision-Recall Curve
* SMOTE for handling class imbalance
* Compare with XGBoost and LightGBM
* Deploy using Streamlit or Flask

---

## 🛠 Skills Demonstrated

* Data Preprocessing
* Machine Learning
* Classification
* Handling Imbalanced Data
* Model Evaluation
* Data Visualization
* Git & GitHub

---

## 👩‍💻 Author

**Marina Youssef Gouda**

GitHub: https://github.com/MYGouda
