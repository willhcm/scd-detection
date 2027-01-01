# Script to download DEM data from the United Kingdom's Department for Environment, Food and Rural Affiars (DEFRA). Dataset is the 2022 Composite LIDAR dataset, with a resolution of 1m.
# Not built to deal with any other datatypes, but could be adapted to do so.

import re
from pathlib import Path
import geopandas as gpd
import argparse

PATTERN = r"[A-Z]{2}\d{2}[a-z]{2}"
REPO_ROOT = Path(__file__).resolve().parents[3]
INDEX_PATH = REPO_ROOT / "datastore" / "index.gpkg" # tile footprints, with a TILE_NAME column
ROOT = 'https://environment.data.gov.uk/tiles/collections/survey/lidar_composite_dtm/2022/1/'

def get_urls_from_list(request: str | Path, request_name: str) -> None:
    """Write tile URLs for tile names in a text or CSV file.

    Args:
        request: Path to the file containing tile names.
        request_name: Name used for the generated URL list.

    Returns:
        None.
    """

    out_dir = Path.cwd() / "urls"
    out_dir.mkdir(exist_ok=True)

    with open(request) as f:
        lines = f.readlines()

    out_path = out_dir / f'{request_name}_urls.txt'
    with open(out_path, 'w') as out:
        for line in lines:
            line = line.strip()
            if not line:
                continue
            url = _get_tile_url(line)
            out.write(f'{url}\n')

    print(f'list of urls saved to {out_path}')

def _get_tile_url(tile: str) -> str:
    """Convert a tile name to its public download URL."""
    match = re.search(PATTERN, tile)

    if not match:
        raise ValueError(f"Invalid tile name: {tile}. Must match pattern {PATTERN}")
    
    tile_name = match[0]
    
    prefix = tile_name[:2]
    numcode = tile_name[2:4]
    cardinal = tile_name[-2:]
    ns, we = cardinal[0], cardinal[1]
    ns_encoded = 0 if ns.lower() == 's' else 5
    we_encoded = 0 if we.lower() == 'w' else 5
    URL = f'{ROOT}{prefix}{numcode[0]}{we_encoded}{numcode[1]}{ns_encoded}'

    return URL

def get_urls_from_bounds(bounds: str | Path, request_name: str) -> None:
    """Write URLs for tiles intersecting the requested geographic bounds.

    Args:
        bounds: Path to a GeoJSON or GeoPackage area of interest.
        request_name: Name used for the generated URL list.

    Returns:
        None.
    """

    out_dir = Path.cwd() / "urls"
    out_dir.mkdir(exist_ok=True)

    index = gpd.read_file(INDEX_PATH)
    requested_bounds = gpd.read_file(bounds)

    index = index.to_crs(requested_bounds.crs)

    matches = gpd.sjoin(index[['TILE_NAME', 'geometry']], requested_bounds[['geometry']], predicate='intersects')

    out_path = out_dir / f'{request_name}_urls.txt'
    with open(out_path, 'w') as out:
        for name in sorted(matches['TILE_NAME'].unique()): # a tile can match several shapes
            url = _get_tile_url(name)
            out.write(f'{url}\n')

    print(f'list of urls saved to {out_path}')

def main(request: str | Path, request_name: str):
    if Path(request).suffix in ['.txt', '.csv']:
        get_urls_from_list(request, request_name)
    elif Path(request).suffix in ['.geojson', '.gpkg']:
        get_urls_from_bounds(request, request_name)
    else:
        raise ValueError(f"Unsupported file type: {Path(request).suffix}. Please provide a .txt, .csv, .geojson, or .gpkg file.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--request", required=True, help="Tile list (.txt or .csv) or area of interest (.geojson or .gpkg).")
    parser.add_argument("--request_name", required=True, help="Name for the output file, urls/<name>_urls.txt.")

    args = parser.parse_args()

    main(args.request, args.request_name)