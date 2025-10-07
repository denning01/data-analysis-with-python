# ==========================================================
# DATA ANALYSIS ASSIGNMENT
# Objective:
#   - Load and analyze a dataset using pandas.
#   - Create visualizations using matplotlib and seaborn.
# ==========================================================

# Import libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# -------------------------------------------
# Task 1: Load and Explore the Dataset
# -------------------------------------------

print("📥 Loading the dataset...")

# Load Iris dataset
iris = load_iris()

# Create a DataFrame
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# Display first few rows
print("\n🔹 First 5 rows:")
print(df.head())

# Dataset structure and missing values
print("\n🔹 Dataset Info:")
print(df.info())

print("\n🔹 Missing Values per Column:")
print(df.isnull().sum())

# (No missing values in this dataset; otherwise use df.fillna() or df.dropna())

# -------------------------------------------
# Task 2: Basic Data Analysis
# -------------------------------------------

print("\n📊 Basic Data Analysis:")

# Statistical summary
print("\n🔹 Statistical Summary:")
print(df.describe())

# Grouping by species
print("\n🔹 Mean of numerical columns by species:")
print(df.groupby('species').mean())

print("\n💡 Observation: Setosa species generally has smaller petal measurements compared to the others.")

# -------------------------------------------
# Task 3: Data Visualization
# -------------------------------------------

print("\n🎨 Creating visualizations...")

# 1️⃣ Line Chart — showing cumulative petal length
df['index'] = range(len(df))
plt.figure(figsize=(8,5))
plt.plot(df['index'], df['petal length (cm)'], color='orange', label='Petal Length')
plt.title('Trend of Petal Length Over Samples')
plt.xlabel('Sample Index')
plt.ylabel('Petal Length (cm)')
plt.legend()
plt.show()

# 2️⃣ Bar Chart — average petal length per species
plt.figure(figsize=(7,5))
sns.barplot(x='species', y='petal length (cm)', data=df, palette='magma')
plt.title('Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Petal Length (cm)')
plt.show()

# 3️⃣ Histogram — distribution of sepal length
plt.figure(figsize=(7,5))
sns.histplot(df['sepal length (cm)'], bins=20, kde=True, color='blue')
plt.title('Distribution of Sepal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Frequency')
plt.show()

# 4️⃣ Scatter Plot — Sepal vs Petal Length
plt.figure(figsize=(7,5))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df, palette='viridis')
plt.title('Sepal Length vs Petal Length by Species')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.show()

print("\n✅ Data loading, analysis, and visualization completed successfully!")
