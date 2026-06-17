"""
pipeline.py
===========
Single-script pipeline that produces two clean CSVs from LTA geospatial data:

    output/bus_stops.csv       -- every bus stop with coordinates, road name,
                                   planning area, and region
    output/train_stations.csv  -- every MRT/LRT station with centroid
                                   coordinates, planning area, and region

Run
---
    python pipeline.py

To update for a new shapefile release, place the new files in the matching
shapefiles/ sub-folder and re-run.  The filename constants in CONFIG are the
only lines that need changing.

Dependencies
------------
    pip install -r requirements.txt
"""

import os
import sys
import requests
import geopandas as gpd
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env (must exist alongside this script)
load_dotenv(Path(__file__).parent / ".env")

# =============================================================================
# CONFIG  -- change paths here when source files are updated
# =============================================================================
ROOT = Path(__file__).parent

# --- Input: shapefiles -------------------------------------------------------
# When LTA releases a new shapefile, copy its contents into the matching
# sub-folder and (if the .shp filename changed) update the constant below.
BUS_STOP_SHP       = ROOT / "shapefiles" / "bus_stops"       / "BusStop.shp"
TRAIN_STATION_SHP  = ROOT / "shapefiles" / "train_stations"  / "RapidTransitSystemStation.shp"

# --- Input: URA planning area boundary ---------------------------------------
# Source: data.gov.sg  "Master Plan Planning Area Boundary (No Sea)"
# When URA releases a new Master Plan, replace this file and update the name.
PLANNING_AREA_GEOJSON = ROOT / "boundaries" / "planning_area.geojson"

# --- Input: DataMall API -----------------------------------------------------
DATAMALL_API_KEY = os.getenv("DATAMALL_API_KEY")   # set in .env
DATAMALL_BUS_STOPS_URL = "https://datamall2.mytransport.sg/ltaodataservice/BusStops"
DATAMALL_PAGE_SIZE = 500

# --- Output ------------------------------------------------------------------
OUTPUT_DIR           = ROOT / "output"
OUTPUT_BUS_STOPS     = OUTPUT_DIR / "bus_stops.csv"
OUTPUT_TRAIN_STATIONS = OUTPUT_DIR / "train_stations.csv"

OUTPUT_DIR.mkdir(exist_ok=True)

# =============================================================================
# SHARED HELPERS
# =============================================================================

def load_planning_area_boundaries(path: Path) -> gpd.GeoDataFrame:
    """
    Load the URA planning area GeoJSON, reproject to WGS84, and return a
    slim GeoDataFrame with only the columns needed for the spatial join.
    """
    print(f"  Loading planning area boundaries: {path.name}")
    pa = gpd.read_file(path)
    if pa.crs and pa.crs.to_epsg() != 4326:
        pa = pa.to_crs(epsg=4326)

    # Clean display names: "BUKIT TIMAH" -> "Bukit Timah", "CENTRAL REGION" -> "Central"
    pa["planning_area"] = pa["PLN_AREA_N"].str.strip().str.title()
    pa["region"] = (
        pa["REGION_N"]
        .str.replace(" REGION", "", regex=False)
        .str.strip()
        .str.title()
    )
    return pa[["planning_area", "region", "geometry"]]


def spatial_join_planning_area(
    gdf: gpd.GeoDataFrame,
    boundaries: gpd.GeoDataFrame,
    id_col: str,
) -> pd.DataFrame:
    """
    Point-in-polygon spatial join.  Returns a plain DataFrame (no geometry)
    with 'planning_area' and 'region' columns appended.

    id_col is used to deduplicate edge-case points that land exactly on a
    shared boundary and get matched to two polygons.
    """
    joined = gpd.sjoin(gdf, boundaries, how="left", predicate="within")
    joined = joined.drop(columns=["index_right"], errors="ignore")
    joined = joined.drop_duplicates(subset=id_col)
    return pd.DataFrame(joined.drop(columns="geometry"))


# =============================================================================
# STEP 1 — BUS STOPS
# =============================================================================

def process_bus_stops(boundaries: gpd.GeoDataFrame) -> pd.DataFrame:
    print("\n[BUS STOPS]")

    # ------------------------------------------------------------------
    # 1a. Read shapefile and reproject SVY21 -> WGS84
    # ------------------------------------------------------------------
    print(f"  Reading shapefile: {BUS_STOP_SHP.name}")
    gdf = gpd.read_file(BUS_STOP_SHP)
    gdf_wgs84 = gdf.to_crs(epsg=4326)
    print(f"  Loaded {len(gdf_wgs84):,} bus stops")

    # ------------------------------------------------------------------
    # 1b. Extract coordinates and rename columns
    # ------------------------------------------------------------------
    gdf_wgs84["longitude"] = gdf_wgs84.geometry.x
    gdf_wgs84["latitude"]  = gdf_wgs84.geometry.y

    # DBF field names are truncated to 10 chars
    df = pd.DataFrame(gdf_wgs84.drop(columns="geometry")).rename(columns={
        "BUS_STOP_N": "bus_stop_code",
        "LOC_DESC":   "location_description",
    })
    df["bus_stop_code"] = df["bus_stop_code"].str.strip().str.zfill(5)

    # ------------------------------------------------------------------
    # 1c. Fetch road names from DataMall API (paginated)
    # ------------------------------------------------------------------
    print("  Fetching road names from DataMall API ...")
    headers = {"AccountKey": DATAMALL_API_KEY, "accept": "application/json"}
    api_records, skip = [], 0
    while True:
        resp = requests.get(
            DATAMALL_BUS_STOPS_URL,
            headers=headers,
            params={"$skip": skip},
            timeout=30,
        )
        resp.raise_for_status()
        batch = resp.json().get("value", [])
        if not batch:
            break
        api_records.extend(batch)
        skip += DATAMALL_PAGE_SIZE

    api_df = (
        pd.DataFrame(api_records)[["BusStopCode", "RoadName"]]
        .rename(columns={"BusStopCode": "bus_stop_code", "RoadName": "road_name"})
    )
    api_df["bus_stop_code"] = api_df["bus_stop_code"].str.strip().str.zfill(5)
    print(f"  Fetched {len(api_df):,} stops from API")

    df = df.merge(api_df, on="bus_stop_code", how="left")

    # ------------------------------------------------------------------
    # 1d. Spatial join: assign planning area and region
    # ------------------------------------------------------------------
    print("  Running spatial join ...")
    stops_gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs="EPSG:4326",
    )
    df = spatial_join_planning_area(stops_gdf, boundaries, id_col="bus_stop_code")

    # ------------------------------------------------------------------
    # 1e. Final column order
    # ------------------------------------------------------------------
    ordered = [
        "bus_stop_code", "region", "planning_area",
        "longitude", "latitude",
        "location_description", "road_name",
    ]
    ordered = [c for c in ordered if c in df.columns]
    remaining = [c for c in df.columns if c not in ordered]
    df = df[ordered + remaining]

    matched = df["planning_area"].notna().sum()
    unmatched = df["planning_area"].isna().sum()
    print(f"  Assigned planning area: {matched:,} / {len(df):,}  "
          f"({unmatched} unmatched — cross-border stops expected)")
    return df


# =============================================================================
# STEP 2 — TRAIN STATIONS
# =============================================================================

def process_train_stations(boundaries: gpd.GeoDataFrame) -> pd.DataFrame:
    print("\n[TRAIN STATIONS]")

    # ------------------------------------------------------------------
    # 2a. Read shapefile
    # ------------------------------------------------------------------
    print(f"  Reading shapefile: {TRAIN_STATION_SHP.name}")
    gdf = gpd.read_file(TRAIN_STATION_SHP)
    print(f"  Loaded {len(gdf):,} station polygons "
          f"({gdf.geometry.geom_type.value_counts().to_dict()})")

    # ------------------------------------------------------------------
    # 2b. Compute centroids in SVY21 (metres) for accuracy, then reproject
    # ------------------------------------------------------------------
    centroids = gpd.GeoDataFrame(geometry=gdf.geometry.centroid, crs=gdf.crs)
    centroids_wgs84 = centroids.to_crs(epsg=4326)

    gdf["longitude"] = centroids_wgs84.geometry.x
    gdf["latitude"]  = centroids_wgs84.geometry.y

    # ------------------------------------------------------------------
    # 2c. Rename columns
    # ------------------------------------------------------------------
    df = pd.DataFrame(gdf.drop(columns="geometry")).rename(columns={
        "STN_NAM_DE": "station_name",
        "TYP_CD_DES": "station_type",
        "TYP_CD":     "type_code",
        "STN_NAM":    "station_name_code",
        "ATTACHEMEN": "attachment_ref",
        "SHAPE_AREA": "shape_area_m2",
        "SHAPE_LEN":  "shape_perimeter_m",
    })

    # ------------------------------------------------------------------
    # 2d. Spatial join: assign planning area and region
    # ------------------------------------------------------------------
    print("  Running spatial join ...")
    stations_gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs="EPSG:4326",
    )
    df = spatial_join_planning_area(stations_gdf, boundaries, id_col="station_name")

    # ------------------------------------------------------------------
    # 2e. Final column order and sort
    # ------------------------------------------------------------------
    ordered = [
        "station_name", "station_type", "region", "planning_area",
        "longitude", "latitude",
        "attachment_ref", "shape_area_m2", "shape_perimeter_m",
        "type_code", "station_name_code",
    ]
    ordered = [c for c in ordered if c in df.columns]
    remaining = [c for c in df.columns if c not in ordered]
    df = df[ordered + remaining]
    df = df.sort_values("station_name").reset_index(drop=True)

    matched = df["planning_area"].notna().sum()
    print(f"  Assigned planning area: {matched:,} / {len(df):,}")
    return df


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("LTA Geospatial Pipeline")
    print("=" * 60)

    # Validate API key loaded from .env
    if not DATAMALL_API_KEY:
        print("ERROR: DATAMALL_API_KEY not found. Add it to .env (see .env.example).")
        sys.exit(1)

    # Validate required input files exist before doing any work
    missing = [p for p in [BUS_STOP_SHP, TRAIN_STATION_SHP, PLANNING_AREA_GEOJSON] if not p.exists()]
    if missing:
        print("\nERROR: Missing input files:")
        for p in missing:
            print(f"  {p}")
        sys.exit(1)

    # Load planning area boundaries once — shared by both datasets
    boundaries = load_planning_area_boundaries(PLANNING_AREA_GEOJSON)

    # Process bus stops
    bus_stops = process_bus_stops(boundaries)
    bus_stops.to_csv(OUTPUT_BUS_STOPS, index=False, encoding="utf-8-sig")
    print(f"  Saved -> {OUTPUT_BUS_STOPS.relative_to(ROOT)}")

    # Process train stations
    train_stations = process_train_stations(boundaries)
    train_stations.to_csv(OUTPUT_TRAIN_STATIONS, index=False, encoding="utf-8-sig")
    print(f"  Saved -> {OUTPUT_TRAIN_STATIONS.relative_to(ROOT)}")

    print("\n" + "=" * 60)
    print("Pipeline complete.")
    print(f"  Bus stops:      {len(bus_stops):,} rows  -> {OUTPUT_BUS_STOPS.name}")
    print(f"  Train stations: {len(train_stations):,} rows  -> {OUTPUT_TRAIN_STATIONS.name}")
    print("=" * 60)


if __name__ == "__main__":
    main()
