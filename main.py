import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn import tree

RANDOM_STATE = 42

df = pd.read_csv("kidney_disease.csv", delimiter=",")
print("Dataset shape:", df.shape)
display(df.head())

display(df.info())

numeric_vars = [
    "age", "bp", "sg", "al", "su", "bgr", "bu", "sc",
    "sod", "pot", "hemo", "pcv", "wc", "rc"
]
categorical_vars = [
    "rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"
]

print("Numerical input variables:", len(numeric_vars), numeric_vars)
print("Categorical input variables:", len(categorical_vars), categorical_vars)
print("Identifier: id | Target: classification")

numeric_now = df.select_dtypes(include="number").columns
print(
    "Numerical variables currently stored as text:",
    [c for c in numeric_vars if c not in numeric_now]
)

text_columns = df.select_dtypes(exclude="number").columns
for c in text_columns:
    print(f"{c:15s}", df[c].unique().tolist()[:45])

summary_rows = []
for c in text_columns:
    values = df[c].dropna()
    n_whitespace = (values != values.apply(lambda x: x.strip())).sum()
    n_placeholder = (values.apply(lambda x: x.strip()) == "?").sum()

    if n_whitespace > 0 or n_placeholder > 0:
        stripped = values.apply(lambda x: x.strip())
        summary_rows.append([
            c,
            n_whitespace,
            n_placeholder,
            len(values.unique()),
            len(stripped[stripped != "?"].unique())
        ])

inconsistency_table = pd.DataFrame(
    summary_rows,
    columns=[
        "Variable",
        "Entries with extra spaces/tabs",
        "'?' placeholders",
        "Distinct values (raw)",
        "Distinct values (after stripping)"
    ]
)
display(inconsistency_table)
print(
    "Total inconsistent text entries:",
    inconsistency_table["Entries with extra spaces/tabs"].sum()
)

allowed = {
    "sg": [1.005, 1.010, 1.015, 1.020, 1.025],
    "al": [0, 1, 2, 3, 4, 5],
    "su": [0, 1, 2, 3, 4, 5]
}
for c, ok in allowed.items():
    invalid = df.loc[~df[c].isna() & ~df[c].isin(ok), c]
    print(f"{c}: {len(invalid)} values outside the allowed set {ok}")

implausible = df.loc[
    (df["sod"] < 100) | (df["pot"] > 10),
    ["id", "sod", "pot", "sc", "bu", "classification"]
]
display(implausible)

print("Dataset Shape:", df.shape)
missing_values = df.isna().sum()
missing_percentage = (missing_values / len(df)) * 100
missing_summary = pd.DataFrame({
    "Missing Values": missing_values,
    "Missing Percentage (%)": missing_percentage
})
display(missing_summary[missing_summary["Missing Values"] > 0])

df_outlier = df.copy()
df_outlier.columns = df_outlier.columns.str.strip()

for col in df_outlier.select_dtypes(include="object").columns:
    df_outlier[col] = (
        df_outlier[col]
        .str.strip()
        .replace({"?": np.nan, "": np.nan})
    )

for col in ["pcv", "wc", "rc"]:
    df_outlier[col] = pd.to_numeric(df_outlier[col])

df_outlier = df_outlier.drop(columns=["id"])
print("Dataset shape:", df_outlier.shape)
display(df_outlier.head())

numeric_columns = [
    "age", "bp", "sg", "al", "su", "bgr", "bu",
    "sc", "sod", "pot", "hemo", "pcv", "wc", "rc"
]

print("Numeric summary:")
display(df_outlier[numeric_columns].describe().T)

categorical_columns_outlier = df_outlier.select_dtypes(
    include=["object", "string"]
).columns
print("Categorical summary:")
display(df_outlier[categorical_columns_outlier].describe().T)

fig, axes = plt.subplots(7, 2, figsize=(14, 24))
for ind, col in enumerate(numeric_columns):
    sns.boxplot(y=col, data=df_outlier, ax=axes.flatten()[ind])
plt.show()

print("Duplicate ids:", len(df) - len(df["id"].unique()))
record_counts = df.drop(columns="id").value_counts(dropna=False)
print("Duplicate records (ignoring the id):", len(df) - len(record_counts))

df_clean = df.copy()
text_columns = df_clean.select_dtypes(exclude="number").columns

for c in text_columns:
    df_clean[c] = df_clean[c].apply(
        lambda x: x.strip() if isinstance(x, str) else x
    )

for c in text_columns:
    df_clean[c] = df_clean[c].apply(
        lambda x: np.nan if x == "?" else x
    )

for c in ["pcv", "wc", "rc"]:
    df_clean[c] = pd.to_numeric(df_clean[c])

row = df_clean.index[df_clean["sod"] < 100]
df_clean.loc[row, "sod"] = np.nan

row = df_clean.index[df_clean["pot"] > 10]
df_clean.loc[row, "pot"] = np.nan

display(df_clean.loc[[21, 61, 128], ["id", "sod", "pot"]])

for c in df_clean.select_dtypes(exclude="number").columns:
    print(f"{c:15s}", df_clean[c].unique().tolist())

print("\nTarget classes:")
print(df_clean["classification"].value_counts())
print(
    "Numerical variables still stored as text:",
    [c for c in numeric_vars
     if c not in df_clean.select_dtypes(include="number").columns]
)
print(
    "Implausible electrolyte values left:",
    ((df_clean["sod"] < 100) | (df_clean["pot"] > 10)).sum()
)

for col in numeric_columns:
    values = df_clean[col].dropna()
    Q1 = np.percentile(values, 25)
    Q3 = np.percentile(values, 75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = values[(values < lower_bound) | (values > upper_bound)]
    print(col, "Outliers:", len(outliers))

print("Dataset shape:", df_clean.shape)
print("Rows retained for modelling:", len(df_clean))
print("Suspect electrolyte measurements were set to missing.")
print("Other IQR flags are retained for review.")

missing_before = df_clean.isna().sum()

numerical_cols = df_clean.select_dtypes(
    include="number"
).columns.drop("id")

categorical_cols = df_clean.select_dtypes(
    include="object"
).columns.drop("classification")

print("Numerical variables:")
print(numerical_cols.tolist())
print("\nCategorical variables:")
print(categorical_cols.tolist())
print("\nTotal missing values:", missing_before.sum())

X = df_clean.drop(columns=["id", "classification"])
y = df_clean["classification"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
print("\nTraining target distribution:")
print(y_train.value_counts())
print("\nTesting target distribution:")
print(y_test.value_counts())

for col in ["sod", "pot"]:
    Q1 = np.percentile(X_train[col].dropna(), 25)
    Q3 = np.percentile(X_train[col].dropna(), 75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = X_train.loc[
        (X_train[col] < lower) | (X_train[col] > upper),
        col
    ]

    print("\nVariable:", col)
    print("Lower Bound:", round(lower, 2))
    print("Upper Bound:", round(upper, 2))
    print("Outlier values:")
    print(sorted(outliers.dropna().tolist()))

median_cols = [
    "age", "bp", "bgr", "bu", "sc",
    "sod", "pot", "hemo", "pcv", "wc", "rc"
]
mode_numeric_cols = ["sg", "al", "su"]

X_train_imputed = X_train.copy()
X_test_imputed = X_test.copy()

for c in median_cols:
    value = np.median(X_train[c].dropna())
    X_train_imputed[c] = X_train[c].fillna(value)
    X_test_imputed[c] = X_test[c].fillna(value)

for c in mode_numeric_cols:
    value = X_train[c].mode()[0]
    X_train_imputed[c] = X_train[c].fillna(value)
    X_test_imputed[c] = X_test[c].fillna(value)

for c in categorical_cols:
    value = X_train[c].mode()[0]
    X_train_imputed[c] = X_train[c].fillna(value)
    X_test_imputed[c] = X_test[c].fillna(value)

print("Training missing values:", X_train_imputed.isna().sum().sum())
print("Testing missing values:", X_test_imputed.isna().sum().sum())

binary_maps = {
    "rbc": {"normal": 0, "abnormal": 1},
    "pc": {"normal": 0, "abnormal": 1},
    "pcc": {"notpresent": 0, "present": 1},
    "ba": {"notpresent": 0, "present": 1},
    "appet": {"good": 0, "poor": 1},
    "htn": {"no": 0, "yes": 1},
    "dm": {"no": 0, "yes": 1},
    "cad": {"no": 0, "yes": 1},
    "pe": {"no": 0, "yes": 1},
    "ane": {"no": 0, "yes": 1}
}

X_train_encoded = X_train_imputed.copy()
X_test_encoded = X_test_imputed.copy()

for col in categorical_cols:
    X_train_encoded[col] = X_train_imputed[col].map(binary_maps[col])
    X_test_encoded[col] = X_test_imputed[col].map(binary_maps[col])

print("Training shape:", X_train_encoded.shape)
print("Testing shape:", X_test_encoded.shape)
print("Training missing values:", X_train_encoded.isna().sum().sum())
print("Testing missing values:", X_test_encoded.isna().sum().sum())

display(df_clean[numeric_vars].describe())
display(df_clean.select_dtypes(exclude="number").describe())

plt.figure(figsize=(8, 5))
sns.histplot(
    data=df_clean,
    x="age",
    bins=20,
    kde=True,
    color="steelblue"
)
plt.title("Distribution of Patient Ages")
plt.xlabel("Age (Years)")
plt.ylabel("Frequency")
plt.show()

plt.figure(figsize=(8, 5))
sns.boxplot(data=df_clean, y="bgr")
plt.title("Distribution of Blood Glucose Levels")
plt.ylabel("Blood Glucose (mg/dL)")
plt.show()

plt.figure(figsize=(7, 5))
sns.countplot(data=df_clean, x="classification", color="steelblue")
plt.title("Distribution of CKD Classification")
plt.xlabel("CKD Classification")
plt.ylabel("Number of Patients")
plt.show()

fig, axes = plt.subplots(7, 2, figsize=(14, 28))
for ind, col in enumerate(numeric_vars):
    sns.histplot(
        x=col,
        bins=20,
        color="steelblue",
        data=df_clean,
        ax=axes.flatten()[ind]
    )
plt.show()

fig, axes = plt.subplots(5, 2, figsize=(14, 20))
for ind, col in enumerate(categorical_vars):
    sns.countplot(
        x=col,
        data=df_clean,
        color="steelblue",
        ax=axes.flatten()[ind]
    )
plt.show()

fig, axes = plt.subplots(4, 4, figsize=(18, 16))
for ind, col in enumerate(numeric_vars):
    sns.boxplot(
        x="classification",
        y=col,
        hue="classification",
        data=df_clean,
        palette=["r", "b"],
        ax=axes.flatten()[ind]
    )
    axes.flatten()[ind].set_title(col)

plt.subplots_adjust(hspace=0.4, wspace=0.3)
plt.show()

display(
    df_clean.pivot_table(
        values=numeric_vars,
        columns="classification",
        aggfunc="median"
    ).round(2)
)

fig, axes = plt.subplots(3, 4, figsize=(18, 12))
for ind, col in enumerate(categorical_vars):
    sns.countplot(
        x=col,
        hue="classification",
        data=df_clean,
        palette=["r", "b"],
        ax=axes.flatten()[ind]
    )
    axes.flatten()[ind].set_title(col)

plt.subplots_adjust(hspace=0.4, wspace=0.3)
plt.show()

for col in categorical_vars:
    table = pd.crosstab(df_clean[col], df_clean["classification"]) * 1.0
    for category in table.index:
        table.loc[category] = table.loc[category] / table.loc[category].sum()
    display(table.round(2))

num_inputs = numeric_vars
corr = df_clean[num_inputs].corr(method="pearson")

pairs = []
for i in range(len(num_inputs)):
    for j in range(i + 1, len(num_inputs)):
        pairs.append([num_inputs[i], num_inputs[j], corr.iloc[i, j]])

pairs = pd.DataFrame(pairs, columns=["Variable 1", "Variable 2", "Pearson r"])
pairs["|r|"] = pairs["Pearson r"].abs()
display(
    pairs.loc[pairs["|r|"] >= 0.6]
    .sort_values(by="|r|", ascending=False)
    .drop(columns="|r|")
    .round(2)
)

strong_pairs = [
    ("hemo", "pcv"),
    ("hemo", "rc"),
    ("su", "bgr"),
    ("al", "hemo")
]
fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
for ax, (x, y_var) in zip(axes, strong_pairs):
    sns.scatterplot(x=x, y=y_var, data=df_clean, alpha=0.6, ax=ax)
    ax.set_title(f"{x} vs {y_var} (r = {corr.loc[x, y_var]:.2f})")

plt.subplots_adjust(wspace=0.3)
plt.show()

sns.pairplot(
    df_clean,
    vars=["age", "bp", "bgr", "bu", "sc", "hemo"],
    hue="classification"
)
plt.show()

plt.figure(figsize=(10, 6))
sns.scatterplot(
    x="hemo",
    y="sc",
    hue="classification",
    style="htn",
    data=df_clean
)
plt.title("Haemoglobin and creatinine by CKD and hypertension")
plt.show()

sns.catplot(
    x="htn",
    hue="dm",
    col="classification",
    kind="count",
    data=df_clean
)
plt.show()

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=RANDOM_STATE
)

X_fit = X_fit.copy()
X_val = X_val.copy()

for col in median_cols:
    value = np.median(X_fit[col].dropna())
    X_fit[col] = X_fit[col].fillna(value)
    X_val[col] = X_val[col].fillna(value)

for col in mode_numeric_cols:
    value = X_fit[col].mode()[0]
    X_fit[col] = X_fit[col].fillna(value)
    X_val[col] = X_val[col].fillna(value)

for col in categorical_cols:
    value = X_fit[col].mode()[0]
    X_fit[col] = X_fit[col].fillna(value)
    X_val[col] = X_val[col].fillna(value)

for col in categorical_cols:
    X_fit[col] = X_fit[col].map(binary_maps[col])
    X_val[col] = X_val[col].map(binary_maps[col])

depths = [2, 3, 4, 5, 6, 8, 10]
depth_results = []

for depth in depths:
    model = DecisionTreeClassifier(
        max_depth=depth,
        criterion="entropy",
        splitter="best",
        random_state=RANDOM_STATE
    )
    model.fit(X_fit, y_fit)
    predictions = model.predict(X_val)
    depth_results.append(accuracy_score(y_val, predictions))

depth_df = pd.DataFrame({
    "Max Depth": depths,
    "Validation Accuracy": depth_results
})
display(depth_df)

best_depth = depths[depth_results.index(max(depth_results))]
print("Best Depth:", best_depth)

final_model = DecisionTreeClassifier(
    max_depth=best_depth,
    random_state=RANDOM_STATE,
    criterion="entropy",
    splitter="best"
)
final_model.fit(X_train_encoded, y_train)
final_predictions = final_model.predict(X_test_encoded)
final_accuracy = accuracy_score(y_test, final_predictions)

print("Decision Tree Accuracy:", final_accuracy)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, final_predictions))

rf_results = []

for n_trees in [10, 25, 50, 100, 200]:
    for depth in [5, None]:
        rf_model = RandomForestClassifier(
            n_estimators=n_trees,
            max_depth=depth,
            criterion="entropy",
            max_features="sqrt",
            random_state=RANDOM_STATE
        )
        rf_model.fit(X_fit, y_fit)
        predictions = rf_model.predict(X_val)
        accuracy = accuracy_score(y_val, predictions)
        rf_results.append([n_trees, depth, accuracy])

display_rows = [[n, str(d), acc] for n, d, acc in rf_results]
rf_cv = pd.DataFrame(
    display_rows,
    columns=["Number of Trees", "Max Depth", "Validation Accuracy"]
)
display(rf_cv)

best_rf = rf_results[0]
for result in rf_results:
    if result[2] > best_rf[2]:
        best_rf = result

print("Best configuration:", best_rf)

rf_final = RandomForestClassifier(
    n_estimators=best_rf[0],
    max_depth=best_rf[1],
    criterion="entropy",
    max_features="sqrt",
    random_state=RANDOM_STATE
)
rf_final.fit(X_train_encoded, y_train)
rf_predictions = rf_final.predict(X_test_encoded)
rf_accuracy = accuracy_score(y_test, rf_predictions)

print("Random Forest Accuracy:", rf_accuracy)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_predictions))

fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(20, 15), dpi=150)
for index, axis in enumerate(axes.flatten()):
    tree.plot_tree(
        rf_final.estimators_[index],
        feature_names=X_train_encoded.columns,
        class_names=["ckd", "notckd"],
        filled=True,
        max_depth=2,
        ax=axis
    )
    axis.set_title("Estimator: " + str(index + 1), fontsize=11)
plt.show()

dt_cm = confusion_matrix(y_test, final_predictions)
rf_cm = confusion_matrix(y_test, rf_predictions)

comparison = pd.DataFrame({
    "Model": ["Decision Tree", "Random Forest"],
    "Validation Accuracy": [max(depth_results), best_rf[2]],
    "Test Accuracy": [final_accuracy, rf_accuracy],
    "False Negatives": [dt_cm[0, 1], rf_cm[0, 1]],
    "False Positives": [dt_cm[1, 0], rf_cm[1, 0]]
})
display(comparison)
