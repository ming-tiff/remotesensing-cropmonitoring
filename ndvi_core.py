"""
ndvi_core.py - satellite search, extraction and NDVI logic (no Streamlit code here,
so it can be tested on its own).
"""
from __future__ import annotations

import io
import math
from datetime import datetime, timezone

import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.mask import mask
from rasterio.warp import (Resampling, calculate_default_transform, reproject,
                           transform_geom)

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"
BAD_SCL = [0, 1, 3, 8, 9, 10, 11]   # no data, saturated, shadow, cloud, cirrus, snow
OFFSET_DATE = datetime(2022, 1, 25, tzinfo=timezone.utc)

# NDVI classes: (upper bound, label, RGBA colour, advice)
CLASSES = [
    (0.1, "No vegetation", (215, 48, 39), "Check for flooding, bare patches or a failed stand."),
    (0.2, "Bare / very sparse", (244, 109, 67), "Normal just after sowing; otherwise inspect the plot."),
    (0.4, "Sparse or stressed", (253, 174, 97), "Walk the low patches: check soil moisture, leaf colour, pests."),
    (0.6, "Moderate", (166, 217, 106), "Normal mid-season. Compare with the previous image."),
    (1.01, "Healthy, dense", (26, 152, 80), "Crop looks vigorous. Keep current management."),
]

GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.tiff",
                GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="1")


# ---------------------------------------------------------------- AOI helpers
def aoi_from_geojson(gj: dict) -> dict:
    """Return the first polygon geometry from a GeoJSON object."""
    if gj.get("type") == "FeatureCollection":
        if not gj.get("features"):
            raise ValueError("GeoJSON has no features.")
        gj = gj["features"][0]
    if gj.get("type") == "Feature":
        gj = gj["geometry"]
    if gj.get("type") not in ("Polygon", "MultiPolygon"):
        raise ValueError("Field boundary must be a polygon.")
    return gj


def area_hectares(geom: dict) -> float:
    """Approximate area of a lon/lat polygon in hectares (fine for fields)."""
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    total = 0.0
    for poly in polys:
        ring = poly[0]
        lat0 = math.radians(sum(p[1] for p in ring) / len(ring))
        xy = [(p[0] * 111_320 * math.cos(lat0), p[1] * 110_540) for p in ring]
        s = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(xy, xy[1:] + xy[:1]))
        total += abs(s) / 2
    return total / 10_000


def aoi_center(geom: dict) -> tuple[float, float]:
    ring = geom["coordinates"][0] if geom["type"] == "Polygon" else geom["coordinates"][0][0]
    return (sum(p[1] for p in ring) / len(ring), sum(p[0] for p in ring) / len(ring))


# ---------------------------------------------------------------- search (API)
def search_scenes(aoi: dict, start: str, end: str, max_cloud: int) -> list[dict]:
    """Search Sentinel-2 L2A scenes on Microsoft Planetary Computer.

    Returns plain dicts (unsigned asset URLs) so results can be cached.
    """
    import pystac_client

    client = pystac_client.Client.open(STAC_URL)
    search = client.search(collections=[COLLECTION], intersects=aoi,
                           datetime=f"{start}/{end}",
                           query={"eo:cloud_cover": {"lt": max_cloud}})
    scenes = []
    for item in search.items():
        props = item.properties
        scenes.append({
            "id": item.id,
            "datetime": item.datetime.isoformat(),
            "cloud": round(float(props.get("eo:cloud_cover", float("nan"))), 1),
            "baseline": props.get("s2:processing_baseline"),
            "red": item.assets["B04"].href,
            "nir": item.assets["B08"].href,
            "scl": item.assets["SCL"].href,
        })
    scenes.sort(key=lambda s: s["datetime"])
    return scenes


def needs_offset(scene: dict) -> bool:
    """True when DN values carry ESA's +1000 offset (baseline 04.00+)."""
    try:
        return float(scene["baseline"]) >= 4.0
    except (TypeError, ValueError):
        return datetime.fromisoformat(scene["datetime"]) >= OFFSET_DATE


# ---------------------------------------------------------------- extraction
def _clip(href: str, aoi: dict):
    with rasterio.open(href) as src:
        geom = transform_geom("EPSG:4326", src.crs, aoi)
        data, transform = mask(src, [geom], crop=True, nodata=0, all_touched=False)
        return data[0], transform, src.crs


def _scl_on_grid(href, aoi, shape, transform, crs):
    scl, scl_tf, scl_crs = _clip(href, aoi)
    out = np.zeros(shape, dtype="uint8")
    reproject(scl.astype("uint8"), out, src_transform=scl_tf, src_crs=scl_crs,
              dst_transform=transform, dst_crs=crs, resampling=Resampling.nearest)
    return out


def compute_ndvi(red_href: str, nir_href: str, scl_href: str, aoi: dict,
                 offset: bool) -> dict:
    """Clip bands to the AOI, mask clouds and return NDVI with its grid."""
    with rasterio.Env(**GDAL_ENV):
        red_dn, tf, crs = _clip(red_href, aoi)
        nir_dn, _, _ = _clip(nir_href, aoi)
        scl = _scl_on_grid(scl_href, aoi, red_dn.shape, tf, crs)

    inside = red_dn > 0
    red = red_dn.astype("float32")
    nir = nir_dn.astype("float32")
    if offset:
        red -= 1000
        nir -= 1000
    red = np.clip(red, 0, None) / 10_000
    nir = np.clip(nir, 0, None) / 10_000
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (nir - red) / (nir + red)
    cloudy = inside & np.isin(scl, BAD_SCL)
    ndvi[~inside | cloudy | ~np.isfinite(ndvi)] = np.nan

    n_inside = int(inside.sum())
    return {
        "ndvi": ndvi.astype("float32"),
        "transform": tf,
        "crs": crs.to_string(),
        "clear_pct": 100.0 * np.isfinite(ndvi).sum() / n_inside if n_inside else 0.0,
    }


# ---------------------------------------------------------------- analysis
def classify(value: float) -> tuple[str, str]:
    for upper, label, _, advice in CLASSES:
        if value < upper:
            return label, advice
    return CLASSES[-1][1], CLASSES[-1][3]


def class_breakdown(ndvi: np.ndarray) -> list[dict]:
    valid = ndvi[np.isfinite(ndvi)]
    rows, lower = [], -1.0
    for upper, label, colour, _ in CLASSES:
        n = int(((valid >= lower) & (valid < upper)).sum())
        rows.append({"Class": label, "Share (%)": round(100 * n / max(len(valid), 1), 1),
                     "Area (ha)": round(n * 100 / 10_000, 2),
                     "colour": "#%02x%02x%02x" % colour})
        lower = upper
    return rows


def advice_text(mean: float, change: float | None) -> list[str]:
    label, advice = classify(mean)
    lines = [f"Field average is **{mean:.2f}** - *{label}*. {advice}"]
    if change is not None:
        if change <= -0.1:
            lines.append(f"NDVI **dropped {abs(change):.2f}** since the previous clear image. "
                         "During the growing season this is an alert: visit the field soon "
                         "(water stress, pests, disease, lodging or flood damage).")
        elif change >= 0.05:
            lines.append(f"NDVI **rose {change:.2f}** since the previous image - the crop is growing.")
        else:
            lines.append("NDVI is **stable** since the previous image.")
    return lines


# ---------------------------------------------------------------- display / export
def colourise(ndvi: np.ndarray) -> np.ndarray:
    """NDVI array -> RGBA uint8 using the 5 health classes."""
    rgba = np.zeros(ndvi.shape + (4,), dtype="uint8")
    lower = -1.0
    for upper, _, colour, _ in CLASSES:
        sel = np.isfinite(ndvi) & (ndvi >= lower) & (ndvi < upper)
        rgba[sel, :3] = colour
        rgba[sel, 3] = 230
        lower = upper
    return rgba


def to_latlon_overlay(ndvi: np.ndarray, transform, crs: str):
    """Reproject NDVI to EPSG:4326 and return (RGBA image, folium bounds)."""
    h, w = ndvi.shape
    left, top = transform.c, transform.f
    right, bottom = left + transform.a * w, top + transform.e * h
    dst_tf, dw, dh = calculate_default_transform(crs, "EPSG:4326", w, h,
                                                 left, bottom, right, top)
    out = np.full((dh, dw), np.nan, dtype="float32")
    reproject(ndvi, out, src_transform=transform, src_crs=crs, src_nodata=np.nan,
              dst_transform=dst_tf, dst_crs="EPSG:4326", dst_nodata=np.nan,
              resampling=Resampling.nearest)
    west, north = dst_tf.c, dst_tf.f
    east, south = west + dst_tf.a * dw, north + dst_tf.e * dh
    return colourise(out), [[south, west], [north, east]]


def geotiff_bytes(ndvi: np.ndarray, transform, crs: str) -> bytes:
    with MemoryFile() as mem:
        with mem.open(driver="GTiff", height=ndvi.shape[0], width=ndvi.shape[1], count=1,
                      dtype="float32", crs=crs, transform=transform, nodata=np.nan,
                      compress="deflate") as dst:
            dst.write(ndvi, 1)
        return mem.read()


def legend_html() -> str:
    labels = ["< 0.1", "0.1-0.2", "0.2-0.4", "0.4-0.6", "> 0.6"]
    items = "".join(
        f'<span style="display:inline-flex;align-items:center;margin-right:14px">'
        f'<span style="width:14px;height:14px;background:rgb{c[2]};border-radius:3px;'
        f'margin-right:6px;display:inline-block"></span>{lab} {c[1]}</span>'
        for c, lab in zip(CLASSES, labels))
    return f'<div style="font-size:0.85rem;line-height:1.9">{items}</div>'
