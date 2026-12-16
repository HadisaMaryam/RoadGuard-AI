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

# Canonical naam -> CSV me mumkin naam
COLUMN_MAP = {
    "Month": ["Month", "Month (Clean)", "month"],
    "Weekday (1=Mon)": ["Weekday (1=Mon)", "Weekday", "Day of Week"],
    "Hour (start)": ["Hour (start)", "Hour", "Time"],
    "Area": ["Area", "Area (Clean)", "area"],
    "Cause": ["Cause", "Causes (Clean)", "Causes", "cause"],
    "Collision type": ["Collision type", "Collision", "Accident Type"],
    "Vehicles": ["Vehicles", "Vehicles Involved", "No. of Vehicles"],
    "Fatal (1/0)": ["Fatal (1/0)", "Fatal", "Fatal label", "Severity"],
}

def _find(df, candidates):
    norm = {
        str(c).strip().lower().replace("_", " ").replace("(", "").replace(")", ""): c
        for c in df.columns
    }
    for cand in candidates:
        key = cand.lower().replace("_", " ").replace("(", "").replace(")", "").strip()
        if key in norm:
            return norm[key]
    return None

def prepare_training_data(data):
    """Prepare historical accident data safely."""

    if data is None or data.empty:
        raise ValueError("No accident data available.")

    # Sirf woh features lo jo CSV me MOJOOD hain
    mapping = {}
    for canon, cands in COLUMN_MAP.items():
        found = _find(data, cands)
        if found:
            mapping[canon] = found

    if "Fatal (1/0)" not in mapping:
        raise ValueError("Fatal column not found in CSV")

    # Agar Weekday / Hour / Collision nahi hain to unke baghair train karo
    use_features = [
        c for c in [
            "Month", "Weekday (1=Mon)", "Hour (start)",
            "Area", "Cause", "Collision type", "Vehicles"
        ]
        if c in mapping
    ]

    if len(use_features) < 2:
        raise ValueError(f"Not enough usable features found: {use_features}")

    df = data[[mapping[c] for c in use_features + ["Fatal (1/0)"]]].copy()
    df.columns = use_features + ["Fatal (1/0)"]

    df["Fatal (1/0)"] = pd.to_numeric(
        df["Fatal (1/0)"], errors="coerce"
    )

    # Agar Fatal text me hai e.g. "Fatal" / "Non-Fatal"
    if df["Fatal (1/0)"].isna().all():
        df["Fatal (1/0)"] = data[mapping["Fatal (1/0)"]].astype(str).str.lower().isin(
            ["fatal", "yes", "true", "1"]
        ).astype(int)

    df = df.dropna(subset=["Fatal (1/0)"])
    df = df[df["Fatal (1/0)"].isin([0, 1])]

    if df["Fatal (1/0)"].nunique() < 2:
        raise ValueError(
            "Training data must contain both fatal "
            "and non-fatal accidents."
        )

    return df, use_features

def build_prediction_model(use_features):
    """Build a preprocessing and Random Forest pipeline."""

    numeric_features = [
        c for c in ["Month", "Weekday (1=Mon)", "Hour (start)", "Vehicles"]
        if c in use_features
    ]

    categorical_features = [
        c for c in ["Area", "Cause", "Collision type"]
        if c in use_features
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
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

    df, use_features = prepare_training_data(data)

    X = df[use_features]
    y = df["Fatal (1/0)"].astype(int)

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

    model = build_prediction_model(use_features)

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
        "testing_records": int(len(X_test)),
        "used_features": use_features
    }

    # Model ke saath features save karo taake predict waqt pata ho
    model.used_features_ = use_features

    return model, metrics

def predict_accident_severity(model, input_data):
    """Estimate fatal outcome risk for a reported accident."""

    if not isinstance(input_data, dict):
        raise ValueError("Input must be a dictionary.")

    use_features = getattr(model, "used_features_", list(input_data.keys()))

    # Sirf wohi features bhejo jo model ne seekhe hain
    filtered = {
        k: input_data[k] for k in use_features if k in input_data
    }

    input_df = pd.DataFrame(
        [filtered],
        columns=use_features
    )

    probabilities = model.predict_proba(input_df)[0]

    classes = list(model.named_steps["model"].classes_)

    fatal_index = classes.index(1) if 1 in classes else 0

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
