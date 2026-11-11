import pandas as pd

df = pd.read_csv("kidney_disease.csv")

print("Dataset shape:", df.shape)
display(df.head())
print(df.columns)
print(df.dtypes)
import matplotlib.pyplot as plt
import seaborn as sns

numeric_columns = df.select_dtypes(include="number").columns

plt.figure(figsize=(15, 8))
df[numeric_columns].boxplot()
plt.xticks(rotation=90)
plt.title("Boxplots for Detecting Outliers")
plt.show()

Q1 = df[numeric_columns].quantile(0.25)
Q3 = df[numeric_columns].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

df_clean = df[
    ~((df[numeric_columns] < lower_bound) |
      (df[numeric_columns] > upper_bound)).any(axis=1)
]

print("Original shape:", df.shape)
print("Shape after removing outliers:", df_clean.shape)


plt.figure(figsize=(15, 8))
df_clean[numeric_columns].boxplot()
plt.xticks(rotation=90)
plt.title("Boxplots After Outlier Removal")
plt.show()

sns.pairplot(
    df_clean,
    vars=numeric_columns[:5],
    hue="classification"
)

plt.show()


plt.figure(figsize=(12, 8))

sns.heatmap(
    df_clean[numeric_columns].corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Between Numerical Features")
plt.show()

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

X = df_clean.drop(columns=["classification"])
y = df_clean["classification"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model_1 = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

model_2 = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model_1.fit(X_train, y_train)
model_2.fit(X_train, y_train)

pred_1 = model_1.predict(X_test)
pred_2 = model_2.predict(X_test)

print("Logistic Regression Accuracy:",
      accuracy_score(y_test, pred_1))

print("Random Forest Accuracy:",
      accuracy_score(y_test, pred_2))
