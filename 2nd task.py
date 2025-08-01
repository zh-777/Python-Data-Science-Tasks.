# Step 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ML libraries
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# Step 2: Load dataset
data = pd.read_csv('Python/loan_data.csv')
print("Shape:", data.shape)
print("Columns:", data.columns)
print(data.head())

# Step 3: Handle missing data
print("\nMissing Values Before:\n", data.isnull().sum())

# Fill numeric columns with mean
if 'LoanAmount' in data.columns:
    data['loan_amnt'].fillna(data['loan_amnt'].mean(), inplace=True)

# Fill categorical columns with mode
for col in data.columns:
    if data[col].dtype == 'object':
        data[col].fillna(data[col].mode()[0], inplace=True)

print("\nMissing Values After:\n", data.isnull().sum())

# Step 4: Visualize key features
plt.figure(figsize=(6,4))
sns.histplot(data['loan_amnt'], kde=True)
plt.title('Loan Amount Distribution')
plt.show()

if 'Education' in data.columns and 'loan_status' in data.columns:
    sns.countplot(x='Education', hue='loan_status', data=data)
    plt.title('Loan Status by Education')
    plt.show()

if 'ApplicantIncome' in data.columns:
    sns.scatterplot(x='ApplicantIncome', y='loan_amnt', hue='loan_amnt', data=data)
    plt.title('Applicant Income vs Loan Amount')
    plt.show()

# Step 5: Encode categorical columns
le = LabelEncoder()
for col in data.columns:
    if data[col].dtype == 'object':
        data[col] = le.fit_transform(data[col])

# Step 6: Prepare data
if 'Loan_ID' in data.columns:
    data.drop('Loan_ID', axis=1, inplace=True)

X = data.drop('loan_status', axis=1)
y = data['loan_status']

# Step 7: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 8: Train the model (choose one)

# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

# Decision Tree
tree = DecisionTreeClassifier()
tree.fit(X_train, y_train)
y_pred_tree = tree.predict(X_test)

# Step 9: Evaluate

def evaluate_model(y_true, y_pred, title):
    print(f"{title} Accuracy:", accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"{title} - Confusion Matrix")
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()

evaluate_model(y_test, y_pred_lr, "Logistic Regression")
evaluate_model(y_test, y_pred_tree, "Decision Tree")
