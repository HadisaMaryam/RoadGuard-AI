
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


FEATURES = [
    "Month",
    "Weekday (1=Mon)",
    "Hour (start)",
    "Area",
    "Cause",
    "Collision type",
    "Vehicles"
]

TARGET = "Fatal (1/0)"


def prepare_training_data(data):
    """Prepare historical accident data safely."""

    if data is None or data.empty:
        raise ValueError("No accident data available.")

    missing = [
        col for col in FEATURES + [TARGET]
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Required columns missing: {missing}"
        )

    df = data[FEATURES + [TARGET]].copy()

    df[TARGET] = pd.to_numeric(
        df[TARGET], errors="coerce"
    )

    df = df.dropna(subset=[TARGET])

    df = df[df[TARGET].isin([0, 1])]

    if df[TARGET].nunique() < 2:
        raise ValueError(
            "Training data must contain both fatal "
            "and non-fatal accidents."
        )

    return df


def build_prediction_model():
    """Build a preprocessing and Random Forest pipeline."""

    numeric_features = [
        "Month",
        "Weekday (1=Mon)",
        "Hour (start)",
        "Vehicles"
    ]

    categorical_features = [
        "Area",
        "Cause",
        "Collision type"
    ]

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ])

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipeline


def train_prediction_model(data):
    """Train and evaluate the fatality prediction model."""

    df = prepare_training_data(data)

    X = df[FEATURES]
    y = df[TARGET].astype(int)

    class_counts = y.value_counts()

    if class_counts.min() < 2:
        raise ValueError(
            "Not enough examples in each class "
            "for reliable train/test splitting."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = build_prediction_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(
            accuracy_score(y_test, predictions), 3
        ),
        "precision": round(
            precision_score(
                y_test, predictions, zero_division=0
            ), 3
        ),
        "recall": round(
            recall_score(
                y_test, predictions, zero_division=0
            ), 3
        ),
        "f1_score": round(
            f1_score(
                y_test, predictions, zero_division=0
            ), 3
        ),
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        ).tolist(),
        "training_records": int(len(X_train)),
        "testing_records": int(len(X_test))
    }

    return model, metrics


def predict_accident_severity(model, input_data):
    """Estimate fatal outcome risk for a reported accident."""

    if not isinstance(input_data, dict):
        raise ValueError("Input must be a dictionary.")

    missing = [
        feature for feature in FEATURES
        if feature not in input_data
    ]

    if missing:
        raise ValueError(
            f"Prediction inputs missing: {missing}"
        )

    input_df = pd.DataFrame(
        [input_data],
        columns=FEATURES
    )

    probabilities = model.predict_proba(input_df)[0]

    classes = list(model.named_steps["model"].classes_)

    fatal_index = classes.index(1)

    fatal_probability = float(
        probabilities[fatal_index]
    )

    prediction = int(
        model.predict(input_df)[0]
    )

    return {
        "prediction": prediction,
        "fatal_probability": round(
            fatal_probability * 100, 2
        ),
        "risk_level": (
            "Higher estimated risk"
            if fatal_probability >= 0.50
            else "Lower estimated risk"
        ),
        "interpretation": (
            "Model-estimated fatal outcome risk based "
            "on historical accident records. "
            "This is not a guarantee or causal assessment."
        )
    }
