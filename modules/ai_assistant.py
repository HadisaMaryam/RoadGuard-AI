
import pandas as pd
import re


def find_column(data, possible_names):
    """Find a column without depending on letter case."""

    if data is None:
        return None

    lookup = {
        str(col).strip().lower().replace("_", " "): col
        for col in data.columns
    }

    for name in possible_names:
        key = name.lower().replace("_", " ")
        if key in lookup:
            return lookup[key]

    return None


def get_fatal_count(data):
    """Calculate fatal records using available fatality column."""

    fatal_col = find_column(
        data,
        ["Fatal (1/0)", "Fatal", "Fatal label"]
    )

    if fatal_col is None:
        return None

    values = data[fatal_col]

    numeric = pd.to_numeric(values, errors="coerce")

    if numeric.notna().any():
        return int((numeric == 1).sum())

    text = values.astype(str).str.strip().str.lower()

    return int(
        text.isin(["fatal", "yes", "true", "1"]).sum()
    )


def answer_question(
    question,
    accident_data=None,
    gps_data=None,
    candidate_data=None
):
    """
    Answer questions using the supplied RoadGuard datasets.
    This is a local data-analysis assistant, not an external
    generative AI model.
    """

    if not question or not question.strip():
        return "Please enter a question."

    q = question.lower().strip()

    if accident_data is None or accident_data.empty:
        return "The accident dataset is not available."

    data = accident_data.copy()

    year_col = find_column(data, ["Year"])
    month_col = find_column(data, ["Month"])
    cause_col = find_column(data, ["Cause"])
    area_col = find_column(data, ["Area"])
    fatal_col = find_column(
        data,
        ["Fatal (1/0)", "Fatal", "Fatal label"]
    )

    # --------------------------------
    # TOTAL ACCIDENT RECORDS
    # --------------------------------

    if any(word in q for word in [
        "total", "how many accidents",
        "number of accidents", "records"
    ]):

        return (
            f"The accident dataset contains "
            f"{len(data):,} recorded accident records."
        )

    # --------------------------------
    # YEAR ANALYSIS
    # --------------------------------

    if "year" in q and year_col:

        yearly = (
            data[year_col]
            .value_counts()
            .sort_values(ascending=False)
        )

        if not yearly.empty:

            highest_year = yearly.index[0]
            highest_count = int(yearly.iloc[0])

            return (
                f"The highest recorded accident count is "
                f"in {highest_year}, with "
                f"{highest_count:,} records."
            )

    # --------------------------------
    # MONTH ANALYSIS
    # --------------------------------

    if "month" in q and month_col:

        month_values = pd.to_numeric(
            data[month_col],
            errors="coerce"
        )

        monthly = month_values.value_counts()

        monthly = monthly[
            monthly.index.to_series().between(1, 12).values
        ]

        if not monthly.empty:

            month_names = [
                "January", "February", "March",
                "April", "May", "June",
                "July", "August", "September",
                "October", "November", "December"
            ]

            highest = int(monthly.idxmax())
            lowest = int(monthly.idxmin())

            return (
                f"Highest recorded month: "
                f"{month_names[highest - 1]} "
                f"({int(monthly.max())} records).\n\n"
                f"Lowest recorded month: "
                f"{month_names[lowest - 1]} "
                f"({int(monthly.min())} records)."
            )

    # --------------------------------
    # ACCIDENT CAUSES
    # --------------------------------

    if any(word in q for word in [
        "cause", "reason", "causes"
    ]) and cause_col:

        counts = data[cause_col].dropna().value_counts()

        if not counts.empty:

            return (
                f"The most frequently recorded accident cause "
                f"is '{counts.index[0]}', with "
                f"{int(counts.iloc[0])} records."
            )

    # --------------------------------
    # ROAD AREA
    # --------------------------------

    if any(word in q for word in [
        "area", "location", "road area"
    ]) and area_col:

        counts = data[area_col].dropna().value_counts()

        if not counts.empty:

            return (
                f"The road area with the highest number of "
                f"recorded accidents is '{counts.index[0]}', "
                f"with {int(counts.iloc[0])} records."
            )

    # --------------------------------
    # FATAL ACCIDENTS
    # --------------------------------

    if any(word in q for word in [
        "fatal", "death", "deaths",
        "non-fatal", "non fatal"
    ]):

        fatal_count = get_fatal_count(data)

        if fatal_count is not None:

            non_fatal = len(data) - fatal_count

            return (
                f"Fatal records: {fatal_count:,}\n\n"
                f"Non-fatal records: {non_fatal:,}\n\n"
                f"These figures describe the supplied "
                f"historical dataset."
            )

    # --------------------------------
    # GPS RECORDS
    # --------------------------------

    if any(word in q for word in [
        "gps", "coordinates", "geographical"
    ]):

        if gps_data is not None:

            return (
                f"The GPS dataset contains "
                f"{len(gps_data):,} records."
            )

        return "The GPS dataset is not available."

    # --------------------------------
    # CANDIDATE LOCATIONS
    # --------------------------------

    if any(word in q for word in [
        "candidate", "priority", "prioritization",
        "highest priority", "ranked location"
    ]):

        if candidate_data is None or candidate_data.empty:
            return "Candidate location data is unavailable."

        rank_col = find_column(candidate_data, ["rank"])
        accidents_col = find_column(
            candidate_data,
            ["accidents", "accident_count", "total_accidents"]
        )
        fatal_candidate_col = find_column(
            candidate_data,
            ["fatal", "fatal_accidents", "fatal_count"]
        )

        if rank_col and accidents_col:

            ranked = candidate_data.copy()

            ranked[accidents_col] = pd.to_numeric(
                ranked[accidents_col],
                errors="coerce"
            )

            ranked = ranked.sort_values(
                accidents_col,
                ascending=False
            )

            best = ranked.iloc[0]

            result = (
                f"Candidate location rank: "
                f"{best[rank_col]}\n\n"
                f"Recorded accidents: "
                f"{int(best[accidents_col])}"
            )

            if fatal_candidate_col:
                result += (
                    f"\nFatal records: "
                    f"{int(best[fatal_candidate_col])}"
                )

            return (
                result
                + "\n\nThis is a historical candidate ranking, "
                "not a prediction of future accidents."
            )

        return (
            f"The dataset contains {len(candidate_data)} "
            "candidate locations, but the available columns "
            "do not support a reliable ranking calculation."
        )

    # --------------------------------
    # MISSING VALUES
    # --------------------------------

    if any(word in q for word in [
        "missing", "null", "incomplete", "data quality"
    ]):

        missing = data.isnull().sum()
        missing = missing[missing > 0]

        if missing.empty:
            return "No missing values were found in the accident dataset."

        details = "\n".join(
            f"- {column}: {int(count)} missing values"
            for column, count in missing.items()
        )

        return "Missing values by column:\n\n" + details

    # --------------------------------
    # DATASET INFORMATION
    # --------------------------------

    if any(word in q for word in [
        "dataset", "data", "columns",
        "information", "about project"
    ]):

        return (
            f"RoadGuard AI is analysing historical road "
            f"accident data.\n\n"
            f"Total accident records: {len(data):,}\n"
            f"Total dataset columns: {len(data.columns)}\n"
            f"Available columns: {', '.join(map(str, data.columns))}"
        )

    # --------------------------------
    # DEFAULT RESPONSE
    # --------------------------------

    return (
        "I can answer questions about:\n\n"
        "- Total accident records\n"
        "- Year-wise accident trends\n"
        "- Monthly accident patterns\n"
        "- Common accident causes\n"
        "- Road-area comparisons\n"
        "- Fatal and non-fatal records\n"
        "- GPS records\n"
        "- Candidate locations and rankings\n"
        "- Missing values and data quality\n\n"
        "Please ask a question related to these topics."
    )
    
