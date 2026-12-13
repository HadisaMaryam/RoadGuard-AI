
import pandas as pd


def answer_question(
    question,
    accident_data=None,
    gps_data=None,
    candidate_data=None
):
    """
    Data-grounded assistant for RoadGuard AI.

    This initial version works without a paid API key.
    It provides basic answers from available datasets.
    """

    if not question or not question.strip():
        return "Please enter a question."

    question_lower = question.lower()

    # Check available datasets
    available = []

    if accident_data is not None and not accident_data.empty:
        available.append("Accident dataset")

    if gps_data is not None and not gps_data.empty:
        available.append("GPS dataset")

    if candidate_data is not None and not candidate_data.empty:
        available.append("Candidate locations dataset")

    if not available:
        return (
            "No project datasets are currently loaded. "
            "Please upload the required data first."
        )

    # Dataset overview
    if any(word in question_lower for word in [
        "total", "records", "accidents", "how many"
    ]):
        if accident_data is not None:
            return (
                f"The loaded accident dataset contains "
                f"{len(accident_data)} records and "
                f"{len(accident_data.columns)} columns."
            )

        return "The accident dataset is not available."

    # GPS information
    if any(word in question_lower for word in [
        "gps", "coordinates", "geographical", "map"
    ]):
        if gps_data is not None:
            return (
                f"The loaded GPS dataset contains "
                f"{len(gps_data)} records."
            )

        return "The GPS dataset is not available."

    # Candidate locations
    if any(word in question_lower for word in [
        "candidate", "locations", "priority", "hotspot"
    ]):
        if candidate_data is not None:
            return (
                f"The candidate locations dataset contains "
                f"{len(candidate_data)} records. "
                "These locations can be examined for "
                "historical accident concentration and priority."
            )

        return "The candidate locations dataset is not available."

    # Missing values
    if any(word in question_lower for word in [
        "missing", "null", "incomplete", "quality"
    ]):
        if accident_data is not None:
            missing = accident_data.isnull().sum()
            missing = missing[missing > 0]

            if missing.empty:
                return "No missing values were found in the loaded accident dataset."

            return (
                "Missing values by column:\n"
                + missing.to_string()
            )

        return "The accident dataset is not available."

    # Available columns
    if any(word in question_lower for word in [
        "column", "variables", "fields"
    ]):
        if accident_data is not None:
            return (
                "Available accident dataset columns:\n"
                + ", ".join(map(str, accident_data.columns))
            )

        return "The accident dataset is not available."

    # Default response
    return (
        "I can currently answer basic questions about dataset size, "
        "GPS records, candidate locations, missing values, and columns. "
        "For a reliable answer, please ask a specific question about "
        "the uploaded records. I will not invent accident statistics."
  )

        
