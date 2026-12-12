
import pandas as pd


def find_column(data, possible_names):
    """
    Identify a column using possible column names.
    """

    columns = {
        str(col).strip().lower(): col
        for col in data.columns
    }

    for name in possible_names:
        if name.lower() in columns:
            return columns[name.lower()]

    return None


def calculate_priority(data):
    """
    Calculate a transparent historical priority score.

    The score uses accident count, fatal accident count,
    and number of years represented when those columns exist.

    This is a planning score, NOT a future accident probability.
    """

    if data is None or data.empty:
        return pd.DataFrame()

    result = data.copy()

    count_col = find_column(
        result,
        ["accidents", "accident_count", "total_accidents", "count"]
    )

    fatal_col = find_column(
        result,
        ["fatal_accidents", "fatal_count", "fatal"]
    )

    years_col = find_column(
        result,
        ["years_present", "year_count", "number_of_years"]
    )

    # Convert available numeric fields safely
    if count_col:
        result[count_col] = pd.to_numeric(
            result[count_col], errors="coerce"
        ).fillna(0).clip(lower=0)

        accident_score = (
            result[count_col].rank(pct=True) * 50
        )
    else:
        accident_score = pd.Series(
            0.0, index=result.index
        )

    if fatal_col:
        result[fatal_col] = pd.to_numeric(
            result[fatal_col], errors="coerce"
        ).fillna(0).clip(lower=0)

        fatal_score = (
            result[fatal_col].rank(pct=True) * 30
        )
    else:
        fatal_score = pd.Series(
            0.0, index=result.index
        )

    if years_col:
        result[years_col] = pd.to_numeric(
            result[years_col], errors="coerce"
        ).fillna(0).clip(lower=0)

        years_score = (
            result[years_col].rank(pct=True) * 20
        )
    else:
        years_score = pd.Series(
            0.0, index=result.index
        )

    result["Priority_Score"] = (
        accident_score + fatal_score + years_score
    ).round(2)

    result["Priority_Level"] = pd.cut(
        result["Priority_Score"],
        bins=[-1, 33.33, 66.67, 100.01],
        labels=["Low", "Medium", "High"]
    )

    result = result.sort_values(
        "Priority_Score",
        ascending=False
    )

    return result.reset_index(drop=True)


def explain_priority():
    """
    Explain the scoring methodology.
    """

    return {
        "accident_count_weight": "50%",
        "fatal_accident_weight": "30%",
        "years_present_weight": "20%",
        "interpretation": (
            "A higher score indicates greater historical "
            "priority for further investigation. It is not "
            "a probability of a future accident."
        )
  }
  
