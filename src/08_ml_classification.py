
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.utils.class_weight import compute_sample_weight

from common import RESULTS


def main():
    input_file = RESULTS / "07_features.csv"
    df = pd.read_csv(input_file)

    # Never use reference-derived metrics or simulation identifiers as predictors.
    excluded_columns = {
        "recording_index",
        "recording_name",
        "window_index",
        "scenario_id",
        "quality_label",
        "reference_rmse",
        "reconstruction_snr_db",
        "deploy_features_json",
    }

    feature_columns = [
        col for col in df.columns
        if col not in excluded_columns
        and pd.api.types.is_numeric_dtype(df[col])
    ]

    X = df[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    # Impute any missing feature values using feature medians.
    X = X.fillna(X.median()).fillna(0)

    y = df["quality_label"].astype(str)

    # All variants of one original window must stay in the same split.
    groups = (
        df["recording_index"].astype(str)
        + "_"
        + df["window_index"].astype(str)
    )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    assert train_groups.isdisjoint(test_groups), (
        "Leakage detected: an original window appears in both splits."
    )

    print("Total examples:", len(df))
    print("Training examples:", len(train_idx))
    print("Testing examples:", len(test_idx))
    print("Training groups:", len(train_groups))
    print("Testing groups:", len(test_groups))
    print("\nTraining class counts:")
    print(y_train.value_counts())
    print("\nTesting class counts:")
    print(y_test.value_counts())
    print("\nFeatures used:")
    print(feature_columns)

    if y_train.nunique() < 2:
        raise ValueError(
            "Training split has fewer than two classes. "
            "Try another random_state or revise the simulation dataset."
        )

    models = {
        "SVM": make_pipeline(
            StandardScaler(),
            SVC(
                kernel="rbf",
                class_weight="balanced",
                random_state=42,
            ),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            random_state=42,
        ),
    }

    results = {}
    labels = ["POOR", "MODERATE", "GOOD"]

    # Weights help Gradient Boosting account for class imbalance.
    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train,
    )

    for name, model in models.items():
        print("\n" + "=" * 60)
        print("MODEL:", name)

        if name == "Gradient Boosting":
            model.fit(
                X_train,
                y_train,
                sample_weight=sample_weights,
            )
        else:
            model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        balanced_accuracy = balanced_accuracy_score(
            y_test, predictions
        )

        report = classification_report(
            y_test,
            predictions,
            labels=labels,
            output_dict=True,
            zero_division=0,
        )

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=labels,
        )

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Balanced accuracy: {balanced_accuracy:.4f}")
        print("\nClassification report:")
        print(
            classification_report(
                y_test,
                predictions,
                labels=labels,
                zero_division=0,
            )
        )
        print("Confusion matrix (rows=true, columns=predicted):")
        print(pd.DataFrame(
            matrix,
            index=labels,
            columns=labels,
        ))

        results[name] = {
            "accuracy": float(accuracy),
            "balanced_accuracy": float(balanced_accuracy),
            "classification_report": report,
            "confusion_matrix": matrix.tolist(),
        }

    output_file = RESULTS / "08_ml_metrics.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "features": feature_columns,
                "train_examples": len(train_idx),
                "test_examples": len(test_idx),
                "train_groups": len(train_groups),
                "test_groups": len(test_groups),
                "train_class_counts": y_train.value_counts().to_dict(),
                "test_class_counts": y_test.value_counts().to_dict(),
                "models": results,
                "limitations": (
                    "Results are from simulated impairment scenarios "
                    "on recordings from one subject. They do not establish "
                    "generalization to unseen subjects or clinical validity."
                ),
            },
            f,
            indent=2,
        )

    print("\nSaved metrics:", output_file)
    print("ML classification completed.")


if __name__ == "__main__":
    main()
