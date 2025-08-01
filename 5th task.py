# Step 1: Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load your dataset
data = pd.read_csv('Python/bank-Dataset.csv', sep=';')  # semicolon-separated
print("Shape:", data.shape)
print(data.head())
print(data.info())

# Count plots for basic features
sns.countplot(x='job', hue='y', data=data)
plt.xticks(rotation=45)
plt.title('Job vs Loan Acceptance')
plt.show()

sns.countplot(x='marital', hue='y', data=data)
plt.title('Marital Status vs Loan Acceptance')
plt.show()

sns.histplot(data=data, x='age', hue='y', bins=30, kde=True)
plt.title('Age Distribution by Loan Acceptance')
plt.show()

# Convert target variable: 'y' -> 1 for 'yes', 0 for 'no'
data['y'] = data['y'].map({'yes': 1, 'no': 0})

# Use Label Encoding for binary fields, One-Hot Encoding for categorical
categorical_cols = data.select_dtypes(include='object').columns
data_encoded = pd.get_dummies(data, columns=categorical_cols, drop_first=True)
# Features and target
X = data_encoded.drop('y', axis=1)
y = data_encoded['y']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

tree = DecisionTreeClassifier()
tree.fit(X_train, y_train)
y_pred_tree = tree.predict(X_test)

def evaluate(y_true, y_pred, model_name):
    print(f"\n{model_name} Accuracy: {accuracy_score(y_true, y_pred)}")
    print(classification_report(y_true, y_pred))
    sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt='d', cmap='Blues')
    plt.title(f'{model_name} - Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()

evaluate(y_test, y_pred_lr, "Logistic Regression")
evaluate(y_test, y_pred_tree, "Decision Tree")

# Who's more likely to accept the offer?
accepted = data[data['y'] == 1]

# Job vs Loan Acceptance
job_acceptance = accepted['job'].value_counts().sort_values(ascending=False)
print("Top job categories who accepted loans:\n", job_acceptance)

# Age stats
print("Age range of customers who accepted:", accepted['age'].min(), "-", accepted['age'].max())
print("Average age:", accepted['age'].mean())
