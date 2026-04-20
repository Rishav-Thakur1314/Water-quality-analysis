import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv(r"C:\Users\risha\Downloads\Water_Quality_and_Potability.csv")

print("\n===INFO ====")
print(df.info())

print("\n=== DESCRIBE ==")
print(df.describe())

print("\n== DESCRIBE TRANSPOSE ==")
print(df.describe().T)

print("\n==SHAPE =====")
print(df.shape)

print("\n== FIRST 5 ROWS =====")
print(df.head())

print("\n== MISSING VALUES ==")
print(df.isnull().sum())

print("\n== TOTAL MISSING ==")
print(df.isnull().sum().sum())


# 4. Unique and Groupby
# =========================
print("\n=== UNIQUE VALUES (Potability) ===")
print(df['Potability'].unique())

print("\n=== UNIQUE COUNT ===")
print(df.nunique())

print("\n=== GROUPBY MEAN ===")
print(df.groupby('Potability').mean())

# =========================
# 5. Data Cleaning
# =========================
df.fillna(df.mean(), inplace=True)

print("\n=== AFTER CLEANING ===")
print(df.isnull().sum())



# =========================
# 6. MACHINE LEARNING
# =========================
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# Features & Target
X = df.drop('Potability', axis=1)
y = df['Potability']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling 
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model
model = LogisticRegression(class_weight='balanced', max_iter=1000)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("\n=== MODEL PERFORMANCE ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, zero_division=0))

# Confusion Matrix
plt.figure()
sns.heatmap(confusion_matrix(y_test, y_pred),
            annot=True, fmt='d', cmap='coolwarm')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# =========================
# 7. Outlier Detection (IQR)
# =========================
Q1 = df.quantile(0.25, numeric_only=True)
Q3 = df.quantile(0.75, numeric_only=True)
IQR = Q3 - Q1

outliers = ((df < (Q1 - 1.5 * IQR)) | (df > (Q3 + 1.5 * IQR))).sum()

print("\n=== OUTLIERS COUNT ===")
print(outliers)

# =========================
# 7. Visualization
# =========================
sns.set_style("whitegrid")

# -------------------------------
# Histogram
# -------------------------------
#Histogram(pH)
plt.figure()
df['ph'].hist(color='skyblue', edgecolor='black')
plt.title("pH Distribution")
plt.xlabel("pH")
plt.ylabel("Frequency")
plt.show()

#Histogram(solids)
plt.figure()
df['Solids'].hist(color='green', edgecolor='black')
plt.title("Solids Distribution")
plt.show()

# -------------------------------
# Scatter Plot 
plt.figure()
colors = df['Potability'].map({0:'red',1:'green'})
plt.scatter(df['ph'], df['Hardness'], c=colors)
plt.title("pH vs Hardness (Safe vs Unsafe Water)")
plt.xlabel("pH")
plt.ylabel("Hardness")
plt.show()

# -------------------------------
# Boxplot
# -------------------------------
plt.figure()
sns.boxplot(x='Potability', y='ph',
            hue='Potability',
            data=df,
            palette='Set2',
            legend=False)
plt.title("pH Distribution by Potability")
plt.xlabel("Potability (0 = Unsafe, 1 = Safe)")
plt.ylabel("pH")
plt.show()

# -------------------------------
# Heatmap
# -------------------------------
plt.figure()
numeric_df = df.select_dtypes(include=np.number)
corr = numeric_df.corr()

sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# -------------------------------
# Countplot
# -------------------------------
plt.figure()
sns.countplot(x='Potability', hue='Potability',
              data=df, palette='pastel', legend=False)
plt.title("Water Potability Count")
plt.show()

# -------------------------------
# Additional Scatter
# -------------------------------
plt.figure()
plt.scatter(df['Solids'], df['Conductivity'], color='purple')
plt.title("Solids vs Conductivity")
plt.xlabel("Solids")
plt.ylabel("Conductivity")
plt.show()

# -------------------------------
# Mean Comparison (Groupby)
# -------------------------------
df.groupby('Potability').mean().T.plot(kind='bar', figsize=(12,6), colormap='coolwarm')
plt.title("Average Feature Values by Potability")
plt.show()

#Bar Chart (Safe vs Unsafe pH Comparison)
# Average pH by Potability
# -------------------------------
plt.figure()

df.groupby('Potability')['ph'].mean().plot(
    kind='bar',
    color=['red', 'green']
)

plt.title("Average pH by Potability")
plt.xlabel("Potability (0 = Unsafe, 1 = Safe)")
plt.ylabel("Average pH")

plt.show()








