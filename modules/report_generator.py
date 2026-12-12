
from datetime import datetime
import pandas as pd


def generate_report(
    accident_data=None,
    gps_data=None,
    candidate_data=None
):
    """
    Generate a text report using available project datasets.
    """

    report = []

    report.append("=" * 55)
    report.append("ROADGUARD AI")
    report.append("ROAD SAFETY ANALYSIS REPORT")
    report.append("=" * 55)

    report.append(
        f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    report.append("Study Area: Multan, Pakistan")
    report.append("Study Period: 2023–2025")

    report.append("\n1. ACCIDENT DATASET")

    if accident_data is not None and not accident_data.empty:
        report.append(
            f"Total records: {len(accident_data)}"
        )

        report.append(
            f"Total columns: {len(accident_data.columns)}"
        )

        report.append("\nAvailable columns:")
        report.append(
            ", ".join(map(str, accident_data.columns))
        )

        missing = accident_data.isnull().sum()
        missing = missing[missing > 0]

        report.append("\nMissing values:")

        if missing.empty:
            report.append("No missing values found.")
        else:
            report.append(missing.to_string())

    else:
        report.append("Accident dataset not available.")

    report.append("\n2. GPS DATASET")

    if gps_data is not None and not gps_data.empty:
        report.append(
            f"GPS records: {len(gps_data)}"
        )
    else:
        report.append("GPS dataset not available.")

    report.append("\n3. CANDIDATE LOCATIONS")

    if candidate_data is not None and not candidate_data.empty:
        report.append(
            f"Candidate locations: {len(candidate_data)}"
        )

        report.append("\nCandidate dataset preview:")
        report.append(
            candidate_data.head(10).to_string(index=False)
        )
    else:
        report.append("Candidate locations dataset not available.")

    report.append("\n4. PROJECT SCOPE")

    report.append(
        "This report summarizes historical accident records "
        "and available geographical datasets."
    )

    report.append(
        "Historical concentration and priority results are "
        "not validated probabilities of future accidents."
    )

    report.append("\n5. LIMITATIONS")

    report.append(
        "Results depend on the completeness and quality of "
        "the supplied datasets. Missing or unverified values "
        "must not be treated as confirmed information."
    )

    report.append("\n" + "=" * 55)
    report.append("END OF REPORT")
    report.append("=" * 55)

    return "\n".join(report)
  
