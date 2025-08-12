# ==========================
# Lab 03 – Adapted to features_raw.csv
# Solutions for A1–A9
# ==========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

# ---------- Utility functions ----------
def load_csv(path):
    return pd.read_csv(path)

def create_synthetic_binary_target(df, feature_cols=None, quantile=0.5):
    df2 = df.copy()
    if feature_cols is None:
        feature_cols = df2.select_dtypes(include=[np.number]).columns.tolist()
    row_sums = df2[feature_cols].sum(axis=1)
    thresh = row_sums.quantile(quantile)
    df2["TARGET"] = (row_sums > thresh).astype(int)
    return df2, "TARGET"

def intraclass_stats(df, feature_cols, target_col):
    classes = df[target_col].unique()
    centroids = {}
    spreads = {}
    for c in classes:
        subset = df[df[target_col] == c][feature_cols]
        centroids[c] = subset.mean(axis=0)
        spreads[c] = subset.std(axis=0)
    if len(classes) == 2:
        dist = np.linalg.norm(centroids[classes[0]] - centroids[classes[1]])
    else:
        dist = None
    return centroids, spreads, dist

def feature_histogram(df, feature):
    data = df[feature]
    mean_val = np.mean(data)
    var_val = np.var(data)
    plt.hist(data, bins=10, color="skyblue", edgecolor="black")
    plt.title(f"Histogram of {feature}")
    plt.show()
    return mean_val, var_val

def minkowski_distances(vec1, vec2, r_values):
    dists = []
    for r in r_values:
        dist = np.linalg.norm(vec1 - vec2, ord=r)
        dists.append(dist)
    plt.plot(r_values, dists, marker="o")
    plt.title("Minkowski Distance vs r")
    plt.xlabel("r")
    plt.ylabel("Distance")
    plt.grid(True)
    plt.show()
    return dists

def train_test_split_data(df, feature_cols, target_col, test_size=0.3):
    return train_test_split(df[feature_cols], df[target_col], test_size=test_size, random_state=42, stratify=df[target_col])

def train_knn(X_train, y_train, k=3):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    return model

def evaluate_accuracy(model, X_test, y_test):
    return model.score(X_test, y_test)

def predict_sample(model, sample):
    return model.predict([sample])[0]

def accuracy_vs_k(X_train, X_test, y_train, y_test, k_values):
    accuracies = []
    for k in k_values:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        acc = model.score(X_test, y_test)
        accuracies.append(acc)
    plt.plot(k_values, accuracies, marker="o")
    plt.title("Accuracy vs k")
    plt.xlabel("k")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.show()
    return accuracies

def classification_metrics(model, X_train, y_train, X_test, y_test):
    results = {}
    for split_name, X, y in [("Train", X_train, y_train), ("Test", X_test, y_test)]:
        y_pred = model.predict(X)
        cm = confusion_matrix(y, y_pred)
        prec = precision_score(y, y_pred, zero_division=0)
        rec = recall_score(y, y_pred, zero_division=0)
        f1 = f1_score(y, y_pred, zero_division=0)
        results[split_name] = {"confusion_matrix": cm, "precision": prec, "recall": rec, "f1": f1}
    return results

# ---------- Main ----------
if __name__ == "__main__":
    # Load and prepare data
    df = load_csv("features_raw.csv")
    df, target_col = create_synthetic_binary_target(df)
    feature_cols = df.select_dtypes(include=[np.number]).columns.drop(target_col).tolist()

    # A1: Intraclass spread & interclass distance
    centroids, spreads, interclass_dist = intraclass_stats(df, feature_cols, target_col)

    # A2: Histogram of first feature
    mean_val, var_val = feature_histogram(df, feature_cols[0])

    # A3: Minkowski distance between first two rows
    vec1 = df[feature_cols].iloc[0].values
    vec2 = df[feature_cols].iloc[1].values
    minkowski_dists = minkowski_distances(vec1, vec2, range(1, 11))

    # A4: Train-test split
    X_train, X_test, y_train, y_test = train_test_split_data(df, feature_cols, target_col)

    # Standardize
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # A5: Train kNN (k=3)
    model_k3 = train_knn(X_train, y_train, k=3)

    # A6: Test accuracy
    test_acc = evaluate_accuracy(model_k3, X_test, y_test)

    # A7: Predict sample
    sample_pred = predict_sample(model_k3, X_test[0])

    # A8: Accuracy vs k
    acc_list = accuracy_vs_k(X_train, X_test, y_train, y_test, range(1, 12))

    # A9: Confusion matrix + metrics
    metrics_result = classification_metrics(model_k3, X_train, y_train, X_test, y_test)

    # Prints
    print("A1) Interclass distance:", interclass_dist)
    print("A2) Mean:", mean_val, "Variance:", var_val)
    print("A3) Minkowski distances:", minkowski_dists)
    print("A6) Test accuracy:", test_acc)
    print("A7) Prediction for first test sample:", sample_pred)
    print("A9) Metrics:", metrics_result)
