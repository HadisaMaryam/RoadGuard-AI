
import os
import pandas as pd


def load_data(file_path):
    """
    Load CSV or Excel dataset.
    """

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".csv":
        data = pd.read_csv(file_path)

    elif extension in [".xlsx", ".xls"]:
        data = pd.read_excel(file_path)

    else:
        raise ValueError("Only CSV and Excel files are supported.")

    # Clean column names
    data.columns = (
        data.columns.astype(str)
        .str.strip()
        .str.replace(" ", "_")
    )

    # Remove completely empty rows
    data = data.dropna(how="all")

    return data


def get_data_summary(data):
    """
    Generate a basic dataset summary.
    """

    if data is None or data.empty:
        return {
            "total_records": 0,
            "total_columns": 0,
            "columns": [],
            "missing_values": {}
        }

    return {
        "total_records": int(len(data)),
        "total_columns": int(len(data.columns)),
        "columns": list(data.columns),
        "missing_values": (
            data.isnull().sum().to_dict()
        )
    }


def validate_data(data):
    """
    Check dataset quality and missing values.
    """

    if data is None:
        return {"valid": False, "message": "Dataset is empty."}

    if data.empty:
        return {"valid": False, "message": "Dataset contains no records."}

    return {
        "valid": True,
        "records": int(len(data)),
        "columns": int(len(data.columns)),
        "duplicate_rows": int(data.duplicated().sum()),
        "missing_values": int(data.isnull().sum().sum())
    }


def clean_numeric_column(data, column):
    """
    Convert a selected column into numeric values safely.
    """

    if column not in data.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    data = data.copy()
    data[column] = pd.to_numeric(
        data[column],
        errors="coerce"
    )

    return data


def get_column_names(data):
    """
    Return available dataset column names.
    """

    if data is None:
        return []

    return list(data.columns)
    
