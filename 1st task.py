# Step 1: Import necessary libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Step 2: Load the Iris dataset
iris = sns.load_dataset('iris')  # Using seaborn's built-in Iris dataset

# Step 3: Display dataset structure
print("Shape of dataset:", iris.shape)
print("\nColumns in dataset:", iris.columns)
print("\nFirst 5 rows of dataset:\n", iris.head())

# Step 4: Scatter Plot
plt.figure(figsize=(6, 4))
sns.scatterplot(data=iris, x='sepal_length', y='petal_length', hue='species')
plt.title('Scatter Plot: Sepal Length vs Petal Length')
plt.show()

# Step 5: Histogram
plt.figure(figsize=(6, 4))
sns.histplot(iris['sepal_length'],kde=True, bins=20)
plt.title('Histogram of Sepal Length')
plt.xlabel('Sepal Length')
plt.ylabel('Frequency')
plt.show()

# Step 6: Box Plot
plt.figure(figsize=(6, 4))
sns.boxplot(data=iris, x='species', y='sepal_width')
plt.title('Box Plot of Sepal Width by Species')
plt.show()
