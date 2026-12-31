"""Offline tests: synthetic Sentinel-2-like rasters, no network needed."""
import os
import sys

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_geom

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ndvi_core as core  # noqa: E402

CRS = "EPSG:32647"


def _write(path, arr, tf):
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                       count=1, dtype=arr.dtype, crs=CRS, transform=tf) as dst:
        dst.write(arr, 1)


@pytest.fixture
def scene(tmp_path):
    tf10 = from_origin(600000, 1550000, 10, 10)
    tf20 = from_origin(600000, 1550000, 20, 20)
    red = np.full((100, 100), 1500, "uint16")   # DN incl. +1000 offset -> 0.05
    nir = np.full((100, 100), 5000, "uint16")   # -> 0.40
    scl = np.full((50, 50), 4, "uint8")
    scl[:10, :] = 9                              # top rows cloudy
    paths = {k: str(tmp_path / f"{k}.tif") for k in ("red", "nir", "scl")}
    _write(paths["red"], red, tf10)
    _write(paths["nir"], nir, tf10)
    _write(paths["scl"], scl, tf20)
    utm = {"type": "Polygon", "coordinates": [[[600100, 1549900], [600800, 1549900],
                                               [600800, 1549200], [600100, 1549200],
                                               [600100, 1549900]]]}
    aoi = transform_geom(CRS, "EPSG:4326", utm)
    return paths, aoi


def test_ndvi_value_and_cloud_mask(scene):
    paths, aoi = scene
    r = core.compute_ndvi(paths["red"], paths["nir"], paths["scl"], aoi, offset=True)
    expected = (0.40 - 0.05) / (0.40 + 0.05)
    assert np.nanmean(r["ndvi"]) == pytest.approx(expected, abs=1e-4)
    assert 70 < r["clear_pct"] < 95          # cloudy rows removed
    assert np.isnan(r["ndvi"][0]).all()      # first row is under the cloud


def test_without_offset_differs(scene):
    paths, aoi = scene
    r = core.compute_ndvi(paths["red"], paths["nir"], paths["scl"], aoi, offset=False)
    assert np.nanmean(r["ndvi"]) == pytest.approx((0.5 - 0.15) / (0.5 + 0.15), abs=1e-4)


def test_overlay_and_geotiff(scene):
    paths, aoi = scene
    r = core.compute_ndvi(paths["red"], paths["nir"], paths["scl"], aoi, offset=True)
    img, bounds = core.to_latlon_overlay(r["ndvi"], r["transform"], r["crs"])
    assert img.ndim == 3 and img.shape[2] == 4
    (s, w), (n, e) = bounds
    assert s < n and w < e and 13 < s < 15 and 99 < w < 101
    tif = core.geotiff_bytes(r["ndvi"], r["transform"], r["crs"])
    assert tif[:2] in (b"II", b"MM")


def test_classify_and_breakdown():
    assert core.classify(0.05)[0] == "No vegetation"
    assert core.classify(0.3)[0] == "Sparse or stressed"
    assert core.classify(0.75)[0] == "Healthy, dense"
    arr = np.array([[0.05, 0.3], [0.5, np.nan]], dtype="float32")
    shares = {r["Class"]: r["Share (%)"] for r in core.class_breakdown(arr)}
    assert shares["No vegetation"] == pytest.approx(33.3, abs=0.1)
    assert sum(shares.values()) == pytest.approx(100, abs=0.2)


def test_area_and_aoi_parsing():
    sq = {"type": "Polygon", "coordinates": [[[100.0, 14.0], [100.001, 14.0],
                                              [100.001, 14.001], [100.0, 14.001],
                                              [100.0, 14.0]]]}
    assert core.area_hectares(sq) == pytest.approx(1.19, abs=0.05)  # ~108 m x 111 m
    fc = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": sq}]}
    assert core.aoi_from_geojson(fc) == sq
    with pytest.raises(ValueError):
        core.aoi_from_geojson({"type": "Point", "coordinates": [0, 0]})


def test_needs_offset():
    assert core.needs_offset({"baseline": "05.11", "datetime": "2020-01-01T00:00:00+00:00"})
    assert not core.needs_offset({"baseline": "03.01", "datetime": "2023-01-01T00:00:00+00:00"})
    assert core.needs_offset({"baseline": None, "datetime": "2023-01-01T00:00:00+00:00"})
