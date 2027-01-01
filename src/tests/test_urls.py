from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box

from scd.scripts import urls


@pytest.mark.parametrize("tile, code", [("SU12sw", "SU1020"), ("SU12se", "SU1520"), ("SU12nw", "SU1025"), ("SU12ne", "SU1525")])
def test_tile_url(tile: str, code: str) -> None:
    """Check each tile quadrant maps to the expected URL coordinates."""
    assert urls._get_tile_url(tile) == urls.ROOT + code


def test_invalid_tile_name() -> None:
    """Check invalid tile identifiers are rejected."""
    with pytest.raises(ValueError):
        urls._get_tile_url("nonsense")


def test_urls_from_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check URL lists are generated from text tile names."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tiles.txt").write_text("SU12sw\n\nSU12ne\n")
    urls.main("tiles.txt", "mine")
    assert (tmp_path / "urls" / "mine_urls.txt").read_text().split() == [urls.ROOT + "SU1020", urls.ROOT + "SU1525"]


def test_urls_from_area(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check URLs are generated for tiles intersecting an area."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(urls, "INDEX_PATH", tmp_path / "index.gpkg")
    tiles = [box(410000, 120000, 415000, 125000), box(415000, 120000, 420000, 125000), box(410000, 125000, 415000, 130000)]
    gpd.GeoDataFrame({"TILE_NAME": ["SU12sw", "SU12se", "SU12nw"]}, geometry=tiles, crs="EPSG:27700").to_file(urls.INDEX_PATH)
    area = gpd.GeoDataFrame(geometry=[box(411000, 121000, 412000, 122000), box(414000, 121000, 416000, 122000)], crs="EPSG:27700")
    area.to_crs("EPSG:4326").to_file(tmp_path / "area.gpkg")
    urls.main("area.gpkg", "mine")
    assert (tmp_path / "urls" / "mine_urls.txt").read_text().split() == [urls.ROOT + "SU1520", urls.ROOT + "SU1020"]
