"""
get_swissimage.py
---------------------
Downloads swissimage-dop10 aerial image tiles for a bounding box,
merges them and clips to the BBOX.

Required packages:
    - requests
    - nested_lookup
    - rasterio
    - pyproj
    - numpy
"""

import os
import json
import requests
import numpy as np
import urllib.request
import nested_lookup
import rasterio
from rasterio.merge import merge as rio_merge
from rasterio.mask import mask as rio_mask
from rasterio.crs import CRS
from pyproj import Transformer
from shapely.geometry import box
import geopandas as gpd

CATCHMENT_ID = "2327"


_DIR  = f"Catchment_{CATCHMENT_ID}"
CATCHMENT_SHP = f"Input_for_PGF/camels_ch/catchment_delineations/CAMELS_CH_sub_catchments.shp"
# Automatically read BBOX from shapefile
gdf = gpd.read_file(CATCHMENT_SHP)
catchment = gdf[gdf["gauge_id"] == int(CATCHMENT_ID)]

catchment_wgs84 = catchment.to_crs("EPSG:4326")
bounds = catchment_wgs84.total_bounds  # [west, south, east, north]
BBOX = (bounds[0], bounds[1], bounds[2], bounds[3])

# Scaling for the small image
SCALE = 0.1

# ============================================================
PRODUCT    = 'ch.swisstopo.swissimage-dop10'
RESOLUTION = '0.1'
# ============================================================


def _get_tile_urls(bbox, first100=0):
    """Fetches all download URLs from the swisstopo STAC API."""
    west, south, east, north = bbox
    url = (
        f"https://data.geo.admin.ch/api/stac/v0.9/collections/"
        f"{PRODUCT}/items?"
        f"bbox={west},{south},{east},{north}"
    )
    print(f"Request to STAC API: {url}")
    result = json.loads(requests.get(url).content)
    assets = nested_lookup.nested_lookup('assets', result)
    count = 0

    more_than_100 = 1 if len(result['links']) >= 6 else 0

    # Pagination
    if len(result['links']) >= 6 and first100 == 0:
        pagination = 1
        while pagination == 1:
            nextpage = result['links'][5]['href']
            result = json.loads(requests.get(nextpage).content)
            assets = np.append(assets, nested_lookup.nested_lookup('assets', result))
            if len(result['links']) >= 6 and result['links'][5]['rel'] == 'next':
                print(f"Collecting Download URLs: {count * 100}")
                count += 1
            else:
                pagination = 0
                assets = assets.tolist()

    itemsfiles = nested_lookup.nested_lookup('href', assets)

    # Only 0.1m resolution
    highres = [i for i in itemsfiles if RESOLUTION in i]
    if highres:
        itemsfiles = highres

    # Only latest version per tile
    itemdate, itemblatt, itemend, itemname = [], [], [], []
    for i in itemsfiles:
        x = os.path.basename(i).split('_', 3)
        itemname.append(x[0])
        itemdate.append(x[1])
        itemblatt.append(x[2])
        itemend.append(x[3])

    latest = []
    for i in range(len(itemblatt)):
        y = itemblatt[i]
        indices = [idx for idx, s in enumerate(itemblatt) if y in s]
        datemax = max(itemdate[idx] for idx in indices)
        latest.append(
            f"https://data.geo.admin.ch/{PRODUCT}/"
            f"{itemname[i]}_{datemax}_{itemblatt[i]}/"
            f"{itemname[i]}_{datemax}_{itemblatt[i]}_{itemend[i]}"
        )

    urls = list(dict.fromkeys(latest))
    print(f"{len(urls)} tiles found.")
    return urls


def _download_tiles(urls, tile_dir):
    """Downloads all tiles."""
    os.makedirs(tile_dir, exist_ok=True)
    downloaded = []
    for i, url in enumerate(urls):
        url = url.strip()
        filename = os.path.join(tile_dir, url.rsplit('/', 1)[-1])
        if os.path.isfile(filename):
            print(f"[{i+1}/{len(urls)}] already exists: {os.path.basename(filename)}")
        else:
            print(f"[{i+1}/{len(urls)}] Downloading: {os.path.basename(filename)}")
            urllib.request.urlretrieve(url, filename)
        downloaded.append(filename)
    return downloaded


def _merge_tiles(tile_paths, output_file, scale):
    """Merges all tiles with rasterio, optionally downscaling first."""
    from rasterio.enums import Resampling
    print(f"\nMerging tiles (scale={scale})...")

    datasets = []
    for path in tile_paths:
        src = rasterio.open(path)
        if scale < 1.0:
            new_h = max(1, int(src.height * scale))
            new_w = max(1, int(src.width  * scale))
            data = src.read(
                out_shape=(src.count, new_h, new_w),
                resampling=Resampling.average,
            )
            new_transform = src.transform * src.transform.scale(
                src.width  / new_w,
                src.height / new_h,
            )
            # Create in-memory MemoryFile
            from rasterio.io import MemoryFile
            profile = src.profile.copy()
            profile.update(width=new_w, height=new_h, transform=new_transform)
            memfile = MemoryFile()
            with memfile.open(**profile) as mem:
                mem.write(data)
            datasets.append(memfile.open())
        else:
            datasets.append(src)

    mosaic, transform = rio_merge(datasets)

    print(f"Mosaic shape: {mosaic.shape}, dtype: {mosaic.dtype}")

    meta = datasets[0].meta.copy()
    meta.update({
        'driver':    'GTiff',
        'height':    mosaic.shape[1],
        'width':     mosaic.shape[2],
        'count':     mosaic.shape[0],
        'dtype':     mosaic.dtype,
        'transform': transform,
    })

    with rasterio.open(output_file, 'w', **meta) as dst:
        dst.write(mosaic)

    for ds in datasets:
        ds.close()

    print(f"Merged: {output_file}")


def create_aerial_image(bbox, output_dir, name, scale):
    """
    Downloads the swissimage-dop10 aerial image for a bounding box.

    Parameters
    ----------
    bbox       : tuple  (west, south, east, north) in WGS84
    output_dir : str    Target folder (created if it doesn't exist)
    name       : str    Name for the output files
    scale      : float  Downscale factor (e.g. 0.1 = 10% of original size)
    """
    os.makedirs(output_dir, exist_ok=True)
    tile_dir    = os.path.join(output_dir, 'swissimage_tiles')
    merged_file = os.path.join(output_dir, f'{name}_merged.tif')

    print("=== Aerial Image Download ===")
    print(f"BBOX:    {bbox}")
    print(f"Output:  {merged_file}\n")

    # 1. Fetch URLs
    urls = _get_tile_urls(bbox)
    if not urls:
        print("No tiles found! Check BBOX.")
        return

    # 2. Download tiles
    tile_paths = _download_tiles(urls, tile_dir)

    # 3. Merge tiles
    _merge_tiles(tile_paths, merged_file, scale)

    print(f"\nDone! Aerial image saved: {merged_file}")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    create_aerial_image(
        bbox       = BBOX,
        output_dir = _DIR,
        name       = "swissimage",
        scale      = SCALE
    )
