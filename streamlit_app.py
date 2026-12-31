"""
Crop Health Monitor - free Sentinel-2 NDVI for farmers.

Run locally:   streamlit run app.py
Deploy:        push this folder to GitHub, then deploy on share.streamlit.io
"""
import json
from datetime import date, datetime, timedelta

import altair as alt
import folium
import numpy as np
import pandas as pd
import streamlit as st
from folium.plugins import Draw
from streamlit_folium import st_folium

import ndvi_core as core

ESRI_URL = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/{z}/{y}/{x}")
ESRI_ATTR = "Imagery &copy; Esri, Maxar, Earthstar Geographics"
MAX_HA = 20_000

st.set_page_config(page_title="Crop Health Monitor", page_icon="🌾", layout="wide")


# ------------------------------------------------------------------ cached calls
@st.cache_data(ttl=1800, show_spinner=False)
def cached_search(aoi_json, start, end, max_cloud):
    return core.search_scenes(json.loads(aoi_json), start, end, max_cloud)


@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=300)
def cached_ndvi(red, nir, scl, aoi_json, offset):
    import planetary_computer as pc  # signs URLs so the image files can be read
    return core.compute_ndvi(pc.sign(red), pc.sign(nir), pc.sign(scl),
                             json.loads(aoi_json), offset)


@st.cache_data
def sample_field():
    with open("sample_field.geojson") as f:
        return core.aoi_from_geojson(json.load(f))


def base_map(center, zoom):
    m = folium.Map(location=center, zoom_start=zoom, tiles=None, control_scale=True)
    folium.TileLayer(ESRI_URL, attr=ESRI_ATTR, name="Satellite").add_to(m)
    folium.TileLayer("OpenStreetMap", name="Streets").add_to(m)
    return m


def outline(geom):
    return folium.GeoJson(geom, name="Field", style_function=lambda _: {
        "color": "#ffffff", "weight": 2.5, "fillOpacity": 0, "dashArray": "6 4"})


ss = st.session_state
ss.setdefault("aoi", None)
ss.setdefault("results", None)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("1 · Field")
    source = st.radio("Field boundary", ["Draw on map", "Upload GeoJSON", "Sample field"],
                      label_visibility="collapsed")
    if source == "Upload GeoJSON":
        up = st.file_uploader("GeoJSON file", type=["geojson", "json"])
        if up is not None:
            try:
                ss.aoi = core.aoi_from_geojson(json.load(up))
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                st.error(f"Could not read that file: {e}")
    elif source == "Sample field":
        ss.aoi = sample_field()
    else:
        with st.expander("Go to coordinates"):
            lat = st.number_input("Latitude", value=13.9085, format="%.5f")
            lon = st.number_input("Longitude", value=100.3050, format="%.5f")
        if st.button("Clear drawn field", use_container_width=True):
            ss.aoi, ss.results = None, None

    st.header("2 · Imagery")
    today = date.today()
    dates = st.date_input("Date range", value=(today - timedelta(days=120), today),
                          max_value=today)
    max_cloud = st.slider("Max scene cloud cover (%)", 5, 80, 30, step=5)
    min_clear = st.slider("Min clear pixels over field (%)", 20, 100, 60, step=5,
                          help="Dates where clouds hide more of the field than this are skipped.")
    max_scenes = st.slider("Max images to process", 3, 30, 12)
    run = st.button("🛰️ Analyse field", type="primary", use_container_width=True,
                    disabled=ss.aoi is None)

    st.divider()
    st.caption("Data: Copernicus Sentinel-2 L2A via Microsoft Planetary Computer "
               "(free, no account). 10 m pixels, new image about every 5 days.")

# ------------------------------------------------------------------ header
st.title("🌾 Crop Health Monitor")
st.markdown("Draw your field, fetch free Sentinel-2 satellite images and see crop health "
            "as **NDVI** (Normalised Difference Vegetation Index).")

# ------------------------------------------------------------------ step 1: map
if ss.aoi is None and source == "Draw on map":
    st.info("Zoom to your farm, then use the ⬟ polygon or ■ rectangle tool on the left "
            "of the map to outline the field. Draw slightly inside the edge.")

center = core.aoi_center(ss.aoi) if ss.aoi else (lat if source == "Draw on map" else 13.9085,
                                                 lon if source == "Draw on map" else 100.305)
draw_map = base_map(center, 16 if ss.aoi else 14)
if ss.aoi:
    outline(ss.aoi).add_to(draw_map)
    ring = ss.aoi["coordinates"][0] if ss.aoi["type"] == "Polygon" else ss.aoi["coordinates"][0][0]
    draw_map.fit_bounds([[min(p[1] for p in ring), min(p[0] for p in ring)],
                         [max(p[1] for p in ring), max(p[0] for p in ring)]])
if source == "Draw on map":
    Draw(export=False, position="topleft",
         draw_options={"polyline": False, "circle": False, "marker": False,
                       "circlemarker": False, "polygon": True, "rectangle": True},
         edit_options={"edit": False, "remove": False}).add_to(draw_map)
folium.LayerControl().add_to(draw_map)

out = st_folium(draw_map, height=430, use_container_width=True, key="draw_map",
                returned_objects=["last_active_drawing"])
drawing = (out or {}).get("last_active_drawing")
if source == "Draw on map" and drawing and drawing.get("geometry"):
    new_aoi = core.aoi_from_geojson(drawing)
    if new_aoi != ss.aoi:
        ss.aoi, ss.results = new_aoi, None
        st.rerun()

if ss.aoi:
    ha = core.area_hectares(ss.aoi)
    c1, c2 = st.columns([3, 1])
    c1.success(f"Field selected · **{ha:,.2f} ha** (about {int(ha * 100):,} pixels of 10 m)")
    c2.download_button("Save boundary", json.dumps({"type": "Feature", "properties": {},
                       "geometry": ss.aoi}), "field.geojson", "application/geo+json",
                       use_container_width=True)
    if ha < 0.5:
        st.warning("Fields under ~0.5 ha cover very few pixels, so results are less reliable.")
    if ha > MAX_HA:
        st.error(f"That area is larger than {MAX_HA:,} ha. Draw a smaller area for a quick result.")

# ------------------------------------------------------------------ step 2-5: run
if run and ss.aoi:
    if not isinstance(dates, tuple) or len(dates) != 2:
        st.error("Pick a start and an end date.")
        st.stop()
    if core.area_hectares(ss.aoi) > MAX_HA:
        st.stop()
    aoi_json = json.dumps(ss.aoi, sort_keys=True)
    with st.spinner("Searching the Sentinel-2 archive…"):
        try:
            scenes = cached_search(aoi_json, dates[0].isoformat(), dates[1].isoformat(), max_cloud)
        except Exception as e:  # network / API problems
            st.error(f"Image search failed: {e}")
            st.stop()
    if not scenes:
        st.warning("No images found. Widen the date range or allow more cloud cover.")
        st.stop()

    scenes = scenes[-max_scenes:]
    bar = st.progress(0.0, text="Extracting imagery and computing NDVI…")
    by_date, failed = {}, 0
    for i, s in enumerate(scenes):
        bar.progress((i + 1) / len(scenes), text=f"Processing {s['datetime'][:10]} "
                                                  f"({i + 1}/{len(scenes)})")
        try:
            r = cached_ndvi(s["red"], s["nir"], s["scl"], aoi_json, core.needs_offset(s))
        except Exception:
            failed += 1
            continue
        d = s["datetime"][:10]
        if d not in by_date or r["clear_pct"] > by_date[d]["clear_pct"]:
            by_date[d] = {**r, "date": d, "cloud": s["cloud"], "id": s["id"]}
    bar.empty()

    usable = [r for r in by_date.values()
              if r["clear_pct"] >= min_clear and np.isfinite(r["ndvi"]).any()]
    for r in usable:
        v = r["ndvi"][np.isfinite(r["ndvi"])]
        r.update(mean=float(v.mean()), p10=float(np.percentile(v, 10)),
                 p90=float(np.percentile(v, 90)))
    usable.sort(key=lambda r: r["date"])
    ss.results = {"rows": usable, "found": len(scenes), "failed": failed,
                  "skipped": len(by_date) - len(usable)}

# ------------------------------------------------------------------ results
res = ss.results
if res:
    rows = res["rows"]
    st.divider()
    st.subheader("Results")
    st.caption(f"{res['found']} images found · {len(rows)} clear enough to use · "
               f"{res['skipped']} skipped as cloudy" +
               (f" · {res['failed']} could not be read" if res["failed"] else ""))
    if not rows:
        st.warning("Every image was too cloudy over this field. Try a longer date range "
                   "or lower the 'Min clear pixels' setting.")
        st.stop()

    labels = [r["date"] for r in rows]
    pick = st.select_slider("Image date", options=labels, value=labels[-1])
    idx = labels.index(pick)
    cur = rows[idx]
    prev = rows[idx - 1] if idx > 0 else None
    change = cur["mean"] - prev["mean"] if prev else None
    label, _ = core.classify(cur["mean"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mean NDVI", f"{cur['mean']:.2f}",
              None if change is None else f"{change:+.2f} vs {prev['date']}")
    m2.metric("Health class", label)
    m3.metric("Weakest 10% of field", f"{cur['p10']:.2f}")
    m4.metric("Clear pixels", f"{cur['clear_pct']:.0f}%")

    advice = core.advice_text(cur["mean"], change)
    box = st.error if (change is not None and change <= -0.1) or cur["mean"] < 0.2 else (
        st.warning if cur["mean"] < 0.4 else st.success)
    box("  \n".join(advice))

    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"**NDVI map · {pick}**")
        img, bounds = core.to_latlon_overlay(cur["ndvi"], cur["transform"], cur["crs"])
        rmap = base_map(core.aoi_center(ss.aoi), 16)
        folium.raster_layers.ImageOverlay(img, bounds=bounds, opacity=0.85,
                                          name="NDVI", mercator_project=True).add_to(rmap)
        outline(ss.aoi).add_to(rmap)
        folium.LayerControl().add_to(rmap)
        rmap.fit_bounds(bounds)
        st_folium(rmap, height=420, use_container_width=True, key=f"ndvi_map_{pick}",
                  returned_objects=[])
        st.markdown(core.legend_html(), unsafe_allow_html=True)
    with right:
        st.markdown("**Share of field in each class**")
        br = pd.DataFrame(core.class_breakdown(cur["ndvi"]))
        bars = alt.Chart(br).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("Share (%):Q", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("Class:N", sort=list(br["Class"]), title=None),
            color=alt.Color("colour:N", scale=None),
            tooltip=["Class", "Share (%)", "Area (ha)"])
        st.altair_chart(bars, use_container_width=True)
        st.dataframe(br.drop(columns="colour"), hide_index=True, use_container_width=True)
        st.download_button("⬇ NDVI GeoTIFF (for QGIS)",
                           core.geotiff_bytes(cur["ndvi"], cur["transform"], cur["crs"]),
                           f"ndvi_{pick}.tif", "image/tiff", use_container_width=True)

    st.markdown("**NDVI through the season**")
    ts = pd.DataFrame([{"date": pd.to_datetime(r["date"]), "Mean NDVI": round(r["mean"], 3),
                        "Weakest 10%": round(r["p10"], 3), "Best 10%": round(r["p90"], 3),
                        "Clear %": round(r["clear_pct"]), "Scene cloud %": r["cloud"]}
                       for r in rows])
    bands = pd.DataFrame([{"lo": lo, "hi": hi, "colour": "#%02x%02x%02x" % c[2]}
                          for lo, hi, c in zip([0, .1, .2, .4, .6], [.1, .2, .4, .6, 1],
                                               core.CLASSES)])
    bg = alt.Chart(bands).mark_rect(opacity=0.12).encode(
        y=alt.Y("lo:Q", scale=alt.Scale(domain=[0, 1]), title="NDVI"), y2="hi:Q",
        color=alt.Color("colour:N", scale=None))
    spread = alt.Chart(ts).mark_area(opacity=0.2, color="#2E6B4A").encode(
        x=alt.X("date:T", title=None), y="Weakest 10%:Q", y2="Best 10%:Q")
    line = alt.Chart(ts).mark_line(point=alt.OverlayMarkDef(color="#2E6B4A", size=50), color="#2E6B4A",
                                   strokeWidth=2.5).encode(
        x="date:T", y="Mean NDVI:Q",
        tooltip=[alt.Tooltip("date:T", format="%d %b %Y"), "Mean NDVI", "Weakest 10%",
                 "Best 10%", "Clear %"])
    st.altair_chart((bg + spread + line).properties(height=300), use_container_width=True)
    st.caption("Line = field average. Shaded band = range between the weakest and best 10% "
               "of the field. A widening band means the field is becoming uneven.")
    st.download_button("⬇ Time series (CSV)", ts.to_csv(index=False), "ndvi_timeseries.csv",
                       "text/csv")

    with st.expander("How to read NDVI"):
        st.markdown("""
| NDVI | Meaning | What to do |
|---|---|---|
| < 0.1 | No vegetation (water, bare soil, road) | Check for flooding or a failed stand |
| 0.1 – 0.2 | Bare / very sparse | Normal just after sowing; otherwise inspect |
| 0.2 – 0.4 | Sparse or stressed | Walk the low patches: soil moisture, leaf colour, pests |
| 0.4 – 0.6 | Moderate | Normal mid-season; compare with the last image |
| > 0.6 | Healthy, dense canopy | Keep current management |

NDVI rises after sowing, peaks around flowering and falls as the crop ripens, so read
values against the crop's growth stage. A drop of more than 0.1 in under two weeks during
growth is an alert. NDVI shows *where* something is different; a field visit shows *why*.
""")
