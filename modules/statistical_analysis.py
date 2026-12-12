
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency


def run_statistical_analysis(data):
    """
    Perform descriptive statistical analysis
    on the available accident dataset.
    """

    if data is None or data.empty:
        return {"message": "No accident data available."}

    results = {}

    # Basic dataset information
    results["total_records"] = int(len(data))
    results["total_columns"] = int(len(data.columns))

    # Missing values
    results["missing_values"] = {
        str(column): int(count)
        for column, count in data.isnull().sum().items()
        if count > 0
    }

    # Numeric descriptive statistics
    numeric_data = data.select_dtypes(include=np.number)

    if not numeric_data.empty:
        results["descriptive_statistics"] = (
            numeric_data.describe().round(2).to_dict()
        )
    else:
        results["descriptive_statistics"] = {}

    # Categorical frequency analysis
    categorical_data = data.select_dtypes(
        include=["object", "category", "bool"]
    )

    results["categorical_frequencies"] = {}

    for column in categorical_data.columns:
        results["categorical_frequencies"][str(column)] = (
            data[column]
            .value_counts(dropna=False)
            .head(10)
            .to_dict()
        )

    return results


def calculate_frequency(data, column):
    """
    Calculate frequency distribution for a column.
    """

    if column not in data.columns:
        return {"error": f"Column '{column}' not found."}

    return data[column].value_counts(dropna=False).to_dict()


def calculate_percentage(data, column):
    """
    Calculate percentage distribution for a column.
    """

    if column not in data.columns:
        return {"error": f"Column '{column}' not found."}

    percentages = (
        data[column]
        .value_counts(normalize=True, dropna=False)
        .mul(100)
        .round(2)
    )

    return percentages.to_dict()


def chi_square_test(data, column1, column2):
    """
    Test association between two categorical variables.
    """

    if column1 not in data.columns or column2 not in data.columns:
        return {"error": "Selected columns were not found."}

    contingency_table = pd.crosstab(
        data[column1],
        data[column2]
    )

    if contingency_table.empty or min(contingency_table.shape) < 2:
        return {
            "message": "Not enough categories for chi-square testing."
        }

    chi2, p_value, dof, expected = chi2_contingency(
        contingency_table
    )

    return {
        "chi_square_statistic": round(float(chi2), 4),
        "p_value": round(float(p_value), 6),
        "degrees_of_freedom": int(dof),
        "significant_at_0_05": bool(p_value < 0.05),
        "interpretation": (
            "Evidence of an association between the variables."
            if p_value < 0.05
            else "No statistically significant association detected."
        )
  }
  
