"""
get_swissALTI3D.py
----------------------
Downloads swissALTI3D tiles for a bounding box
and merges them (no crop → no NoData).

Required packages (all available in the pygeoflood BScA environment):
    - requests
    - rasterio

Usage:
    python get_swissALTI3D.py
"""

import os
import requests
import rasterio
from rasterio.merge import merge
from rasterio.windows import get_data_window
import numpy as np
import geopandas as gpd
import shutil

# ============================================================
# SETTINGS — adjust here
# ============================================================
# Catchment to use ***
CATCHMENT_ID = "2044"
# Resolution: "_0.5_" for 0.5m, "_2_" for 2m
RESOLUTION = "_0.5_"


_DIR  = f"Catchment_{CATCHMENT_ID}"
CATCHMENT_SHP = f"Input_for_PGF/camels_ch/catchment_delineations/CAMELS_CH_sub_catchments.shp"
# Output folder for temporary tiles
TILE_DIR = f"{_DIR}/dem_tiles{RESOLUTION}"
# Automatically read BBOX from shapefile
gdf = gpd.read_file(CATCHMENT_SHP)
catchment = gdf[gdf["gauge_id"] == int(CATCHMENT_ID)]

catchment_wgs84 = catchment.to_crs("EPSG:4326")
bounds = catchment_wgs84.total_bounds  # [west, south, east, north]
BBOX = (bounds[0], bounds[1], bounds[2], bounds[3])

# Name of the final merged DEM
OUTPUT_FILE = f"{_DIR}/swissalti3d{RESOLUTION}merged.tif"

# ============================================================

def get_tile_urls(bbox, resolution):
    """Fetches all download URLs from the swisstopo STAC API.
    Only the most recent year is kept per grid cell."""
    west, south, east, north = bbox
    url = (
        f"https://data.geo.admin.ch/api/stac/v0.9/collections/"
        f"ch.swisstopo.swissalti3d/items?"
        f"bbox={west},{south},{east},{north}"
    )
    print(f"Request to STAC API: {url}")
    response = requests.get(url)
    data = response.json()

    tile_urls = []

    def extract_urls(data):
        for feature in data.get("features", []):
            for asset in feature.get("assets", {}).values():
                href = asset.get("href", "")
                if resolution in href and href.endswith(".tif"):
                    tile_urls.append(href)

    extract_urls(data)

    # Pagination if more than 100 tiles
    while True:
        next_link = None
        for link in data.get("links", []):
            if link.get("rel") == "next":
                next_link = link.get("href")
                break
        if next_link is None:
            break
        response = requests.get(next_link)
        data = response.json()
        extract_urls(data)

    # Keep only the most recent year per grid cell
    # Filename format: swissalti3d_2023_2785-1174_2_2056_5728.tif
    latest = {}
    for url in tile_urls:
        filename = url.split("/")[-1]
        parts = filename.split("_")
        if len(parts) >= 3:
            year = parts[1]
            tile_id = "_".join(parts[2:])
            if tile_id not in latest or year > latest[tile_id][0]:
                latest[tile_id] = (year, url)

    tile_urls = [v[1] for v in latest.values()]
    print(f"{len(tile_urls)} tiles found (most recent year only).")
    return tile_urls


def download_tiles(tile_urls, tile_dir):
    """Downloads all tiles."""
    os.makedirs(tile_dir, exist_ok=True)
    downloaded = []
    for i, url in enumerate(tile_urls):
        filename = os.path.join(tile_dir, url.split("/")[-1])

        # Check if file exists AND is valid
        if os.path.exists(filename):
            try:
                with rasterio.open(filename) as src:
                    src.read(1, window=rasterio.windows.Window(0, 0, 1, 1))
                print(f"[{i+1}/{len(tile_urls)}] already exists: {os.path.basename(filename)}")
                downloaded.append(filename)
                continue
            except Exception:
                print(f"[{i+1}/{len(tile_urls)}] corrupt, re-downloading: {os.path.basename(filename)}")
                os.remove(filename)

        print(f"[{i+1}/{len(tile_urls)}] Downloading: {os.path.basename(filename)}")
        r = requests.get(url, stream=True)
        with open(filename, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        downloaded.append(filename)
    return downloaded


def merge_tiles(tile_paths, output_file, tile_dir):
    """Merges all tiles. No crop → no NoData."""
    print(f"\nMerging tiles...")
    datasets = [rasterio.open(t) for t in tile_paths]

    # Clean merge with fixed resolution + explicit nodata
    res_value = 0.5 if "_0.5_" in RESOLUTION else 2.0
    mosaic, transform = merge(
        datasets,
        nodata=-9999,
        res=(res_value, res_value),
        masked=False
    )

    profile = datasets[0].profile.copy()
    profile.update({
        "height": mosaic.shape[1],
        "width": mosaic.shape[2],
        "transform": transform,
        "compress": "lzw",
        "nodata": -9999,
        "dtype": mosaic.dtype,
        "BIGTIFF": "YES"  # For large files
    })

    for ds in datasets:
        ds.close()

    with rasterio.open(output_file, "w", **profile) as dst:
        dst.write(mosaic)

    print(f"\nDone! DEM saved: {output_file}")
    print(f"Note: DEM is slightly larger than the BBOX.")
    print(f"pygeoflood will automatically clip it to your perimeter.")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("=== swissALTI3D Download ===")
    print(f"BBOX:        {BBOX}")
    print(f"Resolution:  {RESOLUTION}")
    print(f"Output:      {OUTPUT_FILE}")
    print()

    # 1. Fetch URLs
    urls = get_tile_urls(BBOX, RESOLUTION)
    if not urls:
        print("No tiles found! Check BBOX or resolution.")
        exit(1)

    # 2. Download tiles
    tile_paths = download_tiles(urls, TILE_DIR)

    # 3. Merge tiles
    merge_tiles(tile_paths, OUTPUT_FILE, TILE_DIR)

    if os.path.exists(TILE_DIR):
        shutil.rmtree(TILE_DIR)
