# Model Evaluation Metrics - Complete Guide

## 📊 Overview

This guide covers essential metrics for evaluating machine learning models, including classification and regression metrics. You'll learn when to use each metric and how to implement them in Python.

---

## 🎯 Table of Contents

1. [Confusion Matrix](#confusion-matrix)
2. [Accuracy](#accuracy)
3. [Precision & Recall](#precision--recall)
4. [F1 Score & F-Beta Score](#f1-score--f-beta-score)
5. [ROC & AUC](#roc--auc)
6. [Regression Metrics](#regression-metrics)
7. [Practice with Kaggle](#practice-with-kaggle)

---

## 📈 Confusion Matrix

The confusion matrix is a table that describes the performance of a classification model.

### Structure

|                    | **Predicted Positive** | **Predicted Negative** |
|--------------------|------------------------|------------------------|
| **Actual Positive**| True Positive (TP)     | False Negative (FN)    |
| **Actual Negative**| False Positive (FP)    | True Negative (TN)     |

### Terminology

- **True Positive (TP)**: Correctly predicted positive class
- **True Negative (TN)**: Correctly predicted negative class
- **False Positive (FP)**: Type I Error - Predicted positive but actually negative
- **False Negative (FN)**: Type II Error - Predicted negative but actually positive

---

## 🎯 Accuracy

**Accuracy** answers: *"Out of all transactions, how many did we classify correctly?"*

### Formula
```
Accuracy = (TP + TN) / (TP + FP + FN + TN)
```

### ⚠️ When Accuracy Fails

Accuracy can be misleading with **imbalanced datasets**:

| Scenario | Good Transactions | Fraudulent |
|----------|------------------|------------|
| Count | 284,335 | 472 |

A model predicting "all transactions are good" achieves **99.83% accuracy** but catches ZERO fraud!

---

## 🎯 Precision & Recall

### Precision
**Answers**: *"Out of all points predicted positive, how many were actually positive?"*

```
Precision = TP / (TP + FP)
```

**Use when**: False positives are costly (e.g., spam detection - grandma's email marked as spam)

### Recall
**Answers**: *"Out of all actual positive points, how many did we correctly identify?"*

```
Recall = TP / (TP + FN)
```

**Use when**: False negatives are costly (e.g., medical diagnosis - missing a sick patient)

### Choosing Between Precision and Recall

| Scenario | Priority | Metric |
|----------|----------|--------|
| Medical Diagnosis | Find all sick patients | High **Recall** |
| Spam Detection | Don't mark good emails as spam | High **Precision** |
| Fraud Detection | Catch all fraud | High **Recall** |

---

## 🎯 F1 Score & F-Beta Score

### F1 Score
The **harmonic mean** of precision and recall:

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

**Properties**:
- Always closer to the smaller value
- Ranges from 0 to 1
- Balances precision and recall equally

### F-Beta Score
Allows weighting precision vs. recall:

```
Fβ = (1 + β²) × (Precision × Recall) / (β² × Precision + Recall)
```

| β Value | Focus |
|---------|-------|
| β < 1 | Emphasizes Precision |
| β = 1 | Equal balance (F1) |
| β > 1 | Emphasizes Recall |

**Examples**:
- **Spaceship parts detection**: β = 2 (high recall - can't miss failures)
- **Video notifications**: β = 0.5 (high precision - don't annoy users)
- **Promotional mail**: β = 1 (balanced)

---

## 📊 ROC Curve & AUC

### ROC (Receiver Operating Characteristic) Curve
- Plots **True Positive Rate** vs **False Positive Rate** at different thresholds
- **TPR = Recall = TP / (TP + FN)**
- **FPR = FP / (FP + TN)**

### AUC (Area Under Curve)
| AUC Value | Model Quality |
|-----------|---------------|
| AUC = 1.0 | Perfect classifier |
| AUC = 0.8-0.9 | Good classifier |
| AUC = 0.5 | Random classifier |
| AUC < 0.5 | Worse than random |

✅ **The closer AUC is to 1, the better your model!**

---

## 📈 Regression Metrics

### Mean Absolute Error (MAE)
```python
MAE = (1/n) × Σ|y_true - y_pred|
```
- **Robust to outliers**
- Optimizes for **median** value
- Not differentiable

### Mean Squared Error (MSE)
```python
MSE = (1/n) × Σ(y_true - y_pred)²
```
- **Most common** regression metric
- Penalizes large errors more
- Differentiable (good for gradient descent)
- Optimizes for **mean** value

### R² Score (Coefficient of Determination)
```
R² = 1 - (MSE_model / MSE_baseline)
```
- **Interpretation**: Proportion of variance explained by the model
- **Range**: (-∞, 1]
- **Good model**: Close to 1
- **Poor model**: Close to 0

---

## 💻 Python Implementation

### Classification Metrics

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt

# Load data
data = np.asarray(pd.read_csv('data.csv', header=None))
X = data[:, :2]
y = data[:, -1]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Train model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='binary')
recall = recall_score(y_test, y_pred, average='binary')
f1 = f1_score(y_test, y_pred, average='binary')
auc = roc_auc_score(y_test, y_pred_proba)

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"AUC: {auc:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Plot ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.show()
```

### Regression Metrics

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Assuming X and y are loaded
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Train regression model
reg_model = LinearRegression()
reg_model.fit(X_train, y_train)

# Predictions
y_pred = reg_model.predict(X_test)

# Calculate metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"MAE: {mae:.4f}")
print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R² Score: {r2:.4f}")
```

---

## 🏋️ Practice with Kaggle

### Recommended Datasets

1. **[Titanic - Machine Learning from Disaster](https://www.kaggle.com/c/titanic)**
   - **Type**: Binary Classification
   - **Metrics**: Accuracy, Precision, Recall, F1, ROC-AUC
   - **Goal**: Predict passenger survival

2. **[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)**
   - **Type**: Imbalanced Classification
   - **Metrics**: Precision, Recall, F1 (NOT accuracy!)
   - **Goal**: Detect fraudulent transactions

3. **[House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)**
   - **Type**: Regression
   - **Metrics**: MAE, MSE, RMSE, R²
   - **Goal**: Predict house prices

### Practice Exercise: Complete Pipeline

```python
"""
Kaggle Practice: Titanic Survival Prediction
Goal: Build and evaluate a classification model
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix,
    classification_report
)
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load data
train_df = pd.read_csv('titanic/train.csv')
test_df = pd.read_csv('titanic/test.csv')

# 2. Feature engineering
def preprocess_titanic(df):
    df = df.copy()
    
    # Fill missing values
    df['Age'].fillna(df['Age'].median(), inplace=True)
    df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
    df['Fare'].fillna(df['Fare'].median(), inplace=True)
    
    # Create new features
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    
    # Encode categorical variables
    le_sex = LabelEncoder()
    df['Sex'] = le_sex.fit_transform(df['Sex'])
    
    le_embarked = LabelEncoder()
    df['Embarked'] = le_embarked.fit_transform(df['Embarked'])
    
    # Select features
    features = ['Pclass', 'Sex', 'Age', 'Fare', 'SibSp', 'Parch', 
                'FamilySize', 'IsAlone', 'Embarked']
    
    return df[features], df['Survived'] if 'Survived' in df else df[features]

# 3. Prepare data
X, y = preprocess_titanic(train_df)

# 4. Train-test split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# 6. Train model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)
model.fit(X_train_scaled, y_train)

# 7. Predictions
y_pred = model.predict(X_val_scaled)
y_pred_proba = model.predict_proba(X_val_scaled)[:, 1]

# 8. Evaluate
print("=" * 50)
print("MODEL EVALUATION METRICS")
print("=" * 50)

print(f"\nAccuracy: {accuracy_score(y_val, y_pred):.4f}")
print(f"Precision: {precision_score(y_val, y_pred):.4f}")
print(f"Recall: {recall_score(y_val, y_pred):.4f}")
print(f"F1 Score: {f1_score(y_val, y_pred):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_val, y_pred_proba):.4f}")

print("\nClassification Report:")
print(classification_report(y_val, y_pred, target_names=['Died', 'Survived']))

# 9. Confusion Matrix
cm = confusion_matrix(y_val, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Died', 'Survived'],
            yticklabels=['Died', 'Survived'])
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.show()

# 10. Feature Importance
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nFeature Importance:")
print(feature_importance)

# 11. Cross-validation
cv_scores = cross_val_score(model, X_train_scaled, y_train, 
                            cv=5, scoring='f1')
print(f"\nCross-validation F1 Scores: {cv_scores}")
print(f"Mean CV F1 Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
```

### Practice Exercises

1. **Imbalanced Dataset Challenge**
   ```python
   # Apply to Credit Card Fraud dataset
   # Compare accuracy vs precision/recall
   # Try class_weight='balanced'
   ```

2. **Threshold Tuning**
   ```python
   # Find optimal threshold for precision-recall tradeoff
   thresholds = np.arange(0, 1, 0.05)
   for threshold in thresholds:
       y_pred_custom = (y_pred_proba >= threshold).astype(int)
       # Calculate metrics and find best threshold
   ```

3. **Model Comparison**
   ```python
   models = {
       'Logistic Regression': LogisticRegression(),
       'Random Forest': RandomForestClassifier(),
       'XGBoost': XGBClassifier()
   }
   
   # Compare all models using multiple metrics
   ```

---

## 📝 Key Takeaways

| Metric | Best For | Formula | Range |
|--------|----------|---------|-------|
| **Accuracy** | Balanced datasets | (TP+TN)/Total | [0,1] |
| **Precision** | Minimize FP | TP/(TP+FP) | [0,1] |
| **Recall** | Minimize FN | TP/(TP+FN) | [0,1] |
| **F1 Score** | Balance P&R | 2×P×R/(P+R) | [0,1] |
| **AUC** | Overall performance | Area under ROC | [0,1] |
| **MAE** | Robust regression | Σ\|y-ŷ\|/n | [0,∞) |
| **MSE** | Standard regression | Σ(y-ŷ)²/n | [0,∞) |
| **R²** | Variance explained | 1 - MSE_model/MSE_baseline | (-∞,1] |

---

## 🎯 Quiz Answers

1. **Accuracy of 100% on training set** → "memorizing the training data. A model designed to have 100% accuracy on training data is unlikely to generalize well to new data."

2. **Accuracy definition** → "Out of all the transactions, how many did we classify correctly?"

3. **Spam detector worse error** → False Positive (grandma's email in spam)

4. **Precision definition** → "Out of all the points predicted to be positive, how many of them were actually positive?"

5. **F1 score not true** → "It will always be closer to the larger result of precision and recall values." (F1 is closer to the smaller value)

6. **ROC curve statement** → False (closer to 1 is better, not zero)

---

Happy Learning! 🚀
