import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# Constants
TEST_SIZE = 0.4
MONTH_MAP = {
    "Jan": 0, "Feb": 1, "Mar": 2, "Apr": 3, "May": 4, "June": 5,
    "Jul": 6, "Aug": 7, "Sep": 8, "Oct": 9, "Nov": 10, "Dec": 11
}
BOOL_MAP = {True: 1, False: 0, "TRUE": 1, "FALSE": 0}


def main():
    """
    Main execution function.
    """
    # Check command-line arguments
    if len(sys.argv) != 2:
        sys.exit("Usage: python shopping.py data")

    # Load data from spreadsheet
    evidence, labels = load_data(sys.argv[1])

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        evidence, labels, test_size=TEST_SIZE, random_state=42
    )

    # Feature Scaling for KNN
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Train model and make predictions
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    sensitivity, specificity = evaluate(y_test, predictions)

    # Print results
    print(f"Correct: {(y_test == predictions).sum()}")
    print(f"Incorrect: {(y_test != predictions).sum()}")
    print(f"True Positive Rate: {100 * sensitivity:.2f}%")
    print(f"True Negative Rate: {100 * specificity:.2f}%")


def load_data(filename):
    """
    Load shopping data from a CSV file `filename` and convert into a list of
    evidence lists and a list of labels. Return a tuple (evidence, labels).
    """
    df = pd.read_csv(filename)

    # Data transformation
    df["Month"] = df["Month"].map(MONTH_MAP)
    df["VisitorType"] = (df["VisitorType"] == "Returning_Visitor").astype(int)
    df["Weekend"] = df["Weekend"].map(BOOL_MAP)
    df["Revenue"] = df["Revenue"].map(BOOL_MAP)

    # Evidence: List of lists with preserved types (int/float)
    evidence = [
        list(row) for row in df.drop(columns=["Revenue"]).itertuples(index=False, name=None)
    ]
    labels = df["Revenue"].tolist()

    return evidence, labels


def train_model(evidence, labels):
    """
    Given a list of evidence lists and a list of labels, return a
    fitted k-nearest neighbor model (k=1) trained on the data.
    """
    model = KNeighborsClassifier(n_neighbors=1)
    model.fit(evidence, labels)
    return model


def evaluate(labels, predictions):
    """
    Given a list of actual labels and a list of predicted labels,
    return a tuple (sensitivity, specificity).
    """
    labels = np.array(labels)
    predictions = np.array(predictions)

    positives = labels == 1
    negatives = labels == 0

    sensitivity = predictions[positives].mean() if positives.any() else 0.0
    specificity = (predictions[negatives] == 0).mean() if negatives.any() else 0.0

    return sensitivity, specificity


if __name__ == "__main__":
    main()