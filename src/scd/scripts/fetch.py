#!/usr/bin/env python
import argparse
import os

from scd.utils.copernicus import Cop30Loader

def parse_zones(text: str) -> list[int]:
    """Expand comma-separated UTM zones and inclusive ranges.

    Args:
        text: Zone list such as ``"38-40,42"``.

    Returns:
        Parsed UTM zone numbers.
    """
    zones = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            zones.extend(range(int(a), int(b) + 1))
        else:
            zones.append(int(part))
    return zones


def main():
    p = argparse.ArgumentParser(
        description="Fetch Copernicus 30 m DEM tiles by UTM zone"
    )
    p.add_argument("--zones", required=True, help="UTM zones, e.g. 38-44 or 38,40,42.")
    p.add_argument("--lat", nargs=2, type=int, required=True, metavar=("MIN_LAT", "MAX_LAT"), help="Latitude range. Must not cross the equator.")
    p.add_argument("--tiles", required=True, help="Directory to download tiles into.")
    p.add_argument("--buffer", type=float, default=0.25, help="Buffer around each warped zone, in degrees.")
    p.add_argument("--workers", type=int, default=8, help="Parallel downloads.")
    p.add_argument("--warp", metavar="OUT_DIR", help="Also write one UTM raster per zone to this directory.")
    p.add_argument("--res", type=float, default=30, help="Warped resolution in metres.")
    args = p.parse_args()

    zones = parse_zones(args.zones)
    lat = tuple(args.lat)

    if not -90 <= lat[0] < lat[1] <= 90:
        p.error("--lat must be an ascending latitude range between -90 and 90")

    # Select UTM hemisphere
    if lat[1] <= 0:
        epsg_prefix = 327  # Southern hemisphere
    elif lat[0] >= 0:
        epsg_prefix = 326  # Northern hemisphere
    else:
        p.error("Latitude range crosses the equator; split into hemispheres.")

    loader = Cop30Loader(args.tiles, workers=args.workers)

    def zone_epsg(z: int) -> str:
        """Return the EPSG identifier for a zone in the selected hemisphere."""
        return f"EPSG:{epsg_prefix}{z:02d}"

    # Find unique tiles across all requested zones
    names = set()
    for z in zones:
        names.update(loader.wanted(zone_epsg(z), lat)[0])

    names = sorted(names)

    print(
        f"{len(zones)} zones, {len(names)} unique tiles "
        f"({ 'South' if epsg_prefix == 327 else 'North' })",
        flush=True
    )

    loader.download(names)
    print("Download done", flush=True)

     # Warp one raster per zone
    if args.warp:
        os.makedirs(args.warp, exist_ok=True)
        for z in zones:
            out = os.path.join(args.warp, f"z{z}_{int(args.res)}m.tif")
            if os.path.exists(out):
                continue

            epsg = zone_epsg(z)

            print(f"Warping zone {z} ({epsg})", flush=True)

            loader.warp_zone(
                epsg,
                out,
                args.res,
                args.buffer,
                lat
            )


if __name__ == "__main__":
    main()
