
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN


def find_gps_columns(data):
    """
    Automatically identify latitude and longitude columns.
    """

    latitude_names = [
        "latitude", "lat", "gps_latitude", "gps_lat"
    ]

    longitude_names = [
        "longitude", "lon", "lng",
        "gps_longitude", "gps_lon"
    ]

    columns = {
        str(col).strip().lower(): col
        for col in data.columns
    }

    latitude = next(
        (columns[name] for name in latitude_names if name in columns),
        None
    )

    longitude = next(
        (columns[name] for name in longitude_names if name in columns),
        None
    )

    return latitude, longitude


def detect_hotspots(data, eps=0.5, min_samples=3):
    """
    Detect geographical clusters using DBSCAN.

    eps is measured in kilometres because coordinates
    are converted to radians and the haversine metric is used.
    """

    if data is None or data.empty:
        return pd.DataFrame()

    latitude_col, longitude_col = find_gps_columns(data)

    if latitude_col is None or longitude_col is None:
        raise ValueError(
            "Latitude and longitude columns were not identified."
        )

    gps = data.copy()

    gps[latitude_col] = pd.to_numeric(
        gps[latitude_col], errors="coerce"
    )

    gps[longitude_col] = pd.to_numeric(
        gps[longitude_col], errors="coerce"
    )

    gps = gps.dropna(
        subset=[latitude_col, longitude_col]
    )

    gps = gps[
        gps[latitude_col].between(-90, 90)
        & gps[longitude_col].between(-180, 180)
    ]

    if len(gps) < min_samples:
        return pd.DataFrame()

    coordinates = np.radians(
        gps[[latitude_col, longitude_col]].to_numpy()
    )

    earth_radius_km = 6371.0088

    model = DBSCAN(
        eps=eps / earth_radius_km,
        min_samples=min_samples,
        metric="haversine"
    )

    gps["cluster"] = model.fit_predict(coordinates)

    # Exclude DBSCAN noise points (-1)
    hotspots = gps[gps["cluster"] != -1].copy()

    if hotspots.empty:
        return pd.DataFrame(
            columns=[
                "cluster",
                "latitude",
                "longitude",
                "accident_count"
            ]
        )

    results = (
        hotspots.groupby("cluster")
        .agg(
            latitude=(latitude_col, "mean"),
            longitude=(longitude_col, "mean"),
            accident_count=(latitude_col, "size")
        )
        .reset_index()
    )

    results = results.sort_values(
        "accident_count",
        ascending=False
    ).reset_index(drop=True)

    return results


def get_valid_gps_data(data):
    """
    Return records with valid geographical coordinates.
    """

    if data is None or data.empty:
        return pd.DataFrame()

    latitude_col, longitude_col = find_gps_columns(data)

    if latitude_col is None or longitude_col is None:
        return pd.DataFrame()

    gps = data.copy()

    gps[latitude_col] = pd.to_numeric(
        gps[latitude_col], errors="coerce"
    )

    gps[longitude_col] = pd.to_numeric(
        gps[longitude_col], errors="coerce"
    )

    gps = gps.dropna(
        subset=[latitude_col, longitude_col]
    )

    return gps[
        gps[latitude_col].between(-90, 90)
        & gps[longitude_col].between(-180, 180)
  ]
