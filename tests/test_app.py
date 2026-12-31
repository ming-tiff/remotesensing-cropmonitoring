"""End-to-end UI test: runs app.py with the satellite API replaced by local rasters."""
import json
import os
import sys

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_geom

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP_DIR)
import ndvi_core as core  # noqa: E402

CRS = "EPSG:32647"


def _make_scene(folder, nir_value, cloudy_rows=0):
    with open(os.path.join(APP_DIR, "sample_field.geojson")) as f:
        aoi = core.aoi_from_geojson(json.load(f))
    xs, ys = zip(*transform_geom("EPSG:4326", CRS, aoi)["coordinates"][0])
    x0, y0 = int(min(xs)) - 200, int(max(ys)) + 200
    tf10, tf20 = from_origin(x0, y0, 10, 10), from_origin(x0, y0, 20, 20)
    rng = np.random.default_rng(0)
    arrs = {
        "red": (np.full((140, 140), 1600) + rng.integers(-50, 50, (140, 140))).astype("uint16"),
        "nir": (np.full((140, 140), nir_value) + rng.integers(-300, 300, (140, 140))).astype("uint16"),
        "scl": np.full((70, 70), 4, "uint8"),
    }
    arrs["scl"][:cloudy_rows, :] = 9
    paths = {}
    for k, a in arrs.items():
        p = os.path.join(folder, f"{k}_{nir_value}.tif")
        with rasterio.open(p, "w", driver="GTiff", height=a.shape[0], width=a.shape[1],
                           count=1, dtype=a.dtype, crs=CRS,
                           transform=tf20 if k == "scl" else tf10) as dst:
            dst.write(a, 1)
        paths[k] = p
    return paths


@pytest.fixture
def fake_api(tmp_path, monkeypatch):
    s1 = _make_scene(str(tmp_path), 4500)
    s2 = _make_scene(str(tmp_path), 3000)            # NDVI drops -> alert
    s3 = _make_scene(str(tmp_path), 3200, cloudy_rows=70)  # fully cloudy -> skipped
    scenes = [
        {"id": "A", "datetime": "2026-11-01T03:00:00+00:00", "cloud": 3.0, "baseline": "05.11", **s1},
        {"id": "B", "datetime": "2026-11-16T03:00:00+00:00", "cloud": 8.0, "baseline": "05.11", **s2},
        {"id": "C", "datetime": "2026-11-21T03:00:00+00:00", "cloud": 25.0, "baseline": "05.11", **s3},
    ]
    monkeypatch.setattr(core, "search_scenes", lambda *a, **k: scenes)
    import planetary_computer
    monkeypatch.setattr(planetary_computer, "sign", lambda href: href)
    monkeypatch.chdir(APP_DIR)


def test_full_flow(fake_api):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(os.path.join(APP_DIR, "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    at.sidebar.radio[0].set_value("Sample field").run()
    assert not at.exception
    assert any("Field selected" in s.value for s in at.success)

    at.sidebar.button[0].click().run()   # Analyse field
    assert not at.exception, at.exception
    assert any("1 skipped as cloudy" in c.value for c in at.caption)
    mean = [m for m in at.metric if m.label == "Mean NDVI"][0]
    assert 0.45 < float(mean.value) < 0.6   # (2000-600)/(2000+600) ~ 0.54
    assert mean.delta.startswith("-")
    assert any("dropped" in e.value for e in at.error)   # alert shown
