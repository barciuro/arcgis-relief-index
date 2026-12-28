"""
ArcPy geoprocessing engine for Relief Index (ArcGIS Pro):
- DEM inspection, resampling (Average / Bilinear), slope (degrees / percent)
- Raster <-> NumPy conversion with NoData handling for Stage A / Stage B focal filters
- Contour generation & length filtering (L > k * pi * r or custom threshold, closed loops optional)
- Square / Hexagonal grid generation aligned to DEM extent
- Zonal stats (valid pixel count -> dem_pixel & area_m2, H_min_mx = MAX - MIN, slope_mean)
- Contour length intersection per grid cell & all 5 RI units
- Rasterization to GeoTIFF (Float32, NoData = -9999)
"""
import math
import os
import tempfile
import arcpy
import numpy as np

from .core_math import (
    apply_focal_filter_array,
    compute_all_ri_units,
    window_meters_to_pixels,
)

RI_FIELDS = [
    "RI_m_m2",
    "RI_m_ar",
    "RI_m_ha",
    "RI_m_km2",
    "RI_km_km2",
]


def inspect_dem(dem_path: str) -> dict:
    """Returns DEM metadata for validation, warnings, and parameter suggestions."""
    ras = arcpy.Raster(dem_path)
    sr = ras.spatialReference
    rx = abs(float(ras.meanCellWidth))
    ry = abs(float(ras.meanCellHeight))
    res = max(rx, ry)
    is_geographic = (sr.type == "Geographic") if sr else True

    return {
        "crs_name": sr.name if sr else "Unknown",
        "factory_code": sr.factoryCode if sr else 0,
        "spatial_reference": sr,
        "is_geographic": is_geographic,
        "rx": rx,
        "ry": ry,
        "resolution": res,
        "min_contour_len": math.pi * res,
        "min_stable_grid": 10.0 * res,
        "suggested_grid": 25.0 * res,
        "extent": ras.extent,
    }


def raster_to_float_array(raster_path: str) -> tuple:
    """Loads single-band raster to float64 2D array with NaN for NoData, plus georeferencing metadata."""
    ras = arcpy.Raster(raster_path)
    nodata = ras.noDataValue
    ll = arcpy.Point(ras.extent.XMin, ras.extent.YMin)
    arr = arcpy.RasterToNumPyArray(ras, nodata_to_value=np.nan).astype(np.float64)
    if nodata is not None and np.isfinite(nodata):
        arr = np.where(arr == float(nodata), np.nan, arr)
    meta = {
        "lower_left": ll,
        "cell_x": float(ras.meanCellWidth),
        "cell_y": float(ras.meanCellHeight),
        "sr": ras.spatialReference,
    }
    return arr, meta


def save_float_array_as_raster(arr: np.ndarray, meta: dict, out_path: str, nodata: float = -9999.0) -> str:
    """Saves a 2D float array (NaN -> nodata) to GeoTIFF / raster with spatial reference."""
    out_arr = np.where(np.isfinite(arr), arr, nodata).astype(np.float32)
    ras = arcpy.NumPyArrayToRaster(
        out_arr,
        lower_left_corner=meta["lower_left"],
        x_cell_size=meta["cell_x"],
        y_cell_size=meta["cell_y"],
        value_to_nodata=nodata,
    )
    ras.save(out_path)
    if meta.get("sr"):
        arcpy.management.DefineProjection(out_path, meta["sr"])
    return out_path


def apply_focal_filter_raster(
    input_raster: str,
    stat: str,
    window_value: float,
    window_in_meters: bool,
    output_raster: str,
    messages=None,
) -> str:
    """Applies a NoData-safe focal filter to a raster and saves the result."""
    arr, meta = raster_to_float_array(input_raster)
    pixel_size = max(meta["cell_x"], meta["cell_y"])
    if window_in_meters:
        win_px = window_meters_to_pixels(window_value, pixel_size)
    else:
        win_px = max(3, int(round(window_value)))
        if win_px % 2 == 0:
            win_px += 1

    if messages:
        messages.addMessage(f"Focal filter ({stat}, {win_px}x{win_px} px) on {os.path.basename(input_raster)}...")

    filtered = apply_focal_filter_array(arr, stat, win_px)
    return save_float_array_as_raster(filtered, meta, output_raster)


def resample_dem(dem_path: str, target_res: float, is_upsampling: bool, out_path: str) -> str:
    """Resamples DEM using AVERAGE (downsampling) or BILINEAR (upsampling)."""
    method = "BILINEAR" if is_upsampling else "AVERAGE"
    arcpy.management.Resample(
        in_raster=dem_path,
        out_raster=out_path,
        cell_size=f"{target_res} {target_res}",
        resampling_type=method,
    )
    return out_path


def compute_slope(dem_path: str, as_percent: bool, out_path: str) -> str:
    """Computes slope raster in DEGREE or PERCENT_RISE using Spatial Analyst."""
    arcpy.CheckOutExtension("Spatial")
    measurement = "PERCENT_RISE" if as_percent else "DEGREE"
    slope_ras = arcpy.sa.Slope(dem_path, output_measurement=measurement, z_factor=1.0)
    slope_ras.save(out_path)
    return out_path


def _is_closed_polyline(geom, tol: float = 1e-6) -> bool:
    """Checks if a singlepart polyline forms a closed loop."""
    if geom is None or geom.partCount == 0:
        return False
    part = geom.getPart(0)
    if part.count < 3:
        return False
    p0 = part.getObject(0)
    p1 = part.getObject(part.count - 1)
    if p0 is None or p1 is None:
        return False
    return math.hypot(p0.X - p1.X, p0.Y - p1.Y) <= tol


def generate_and_filter_contours(
    dem_path: str,
    interval: float,
    resolution: float,
    multiplier_k: float,
    custom_min_length: float,
    closed_only: bool,
    kept_out: str,
    rejected_out: str = None,
    messages=None,
) -> tuple:
    """
    Generates contours via Spatial Analyst, explodes to singleparts, adds length_m,
    and filters noise loops using L <= threshold (k * pi * r or custom threshold).
    Returns (kept_out, rejected_out, threshold_m, kept_count, rejected_count).
    """
    arcpy.CheckOutExtension("Spatial")
    threshold = (
        custom_min_length
        if custom_min_length is not None and custom_min_length > 0
        else multiplier_k * math.pi * resolution
    )

    scratch = "in_memory"
    raw_contours = os.path.join(scratch, "ri_contours_raw")
    single_contours = os.path.join(scratch, "ri_contours_single")
    for tmp in (raw_contours, single_contours):
        if arcpy.Exists(tmp):
            arcpy.management.Delete(tmp)

    arcpy.sa.Contour(
        in_raster=dem_path,
        out_polyline_features=raw_contours,
        contour_interval=interval,
        base_contour=0.0,
        z_factor=1.0,
    )
    arcpy.management.MultipartToSinglepart(raw_contours, single_contours)

    sr = arcpy.Describe(single_contours).spatialReference

    def _create_contour_fc(path):
        folder, name = os.path.split(path)
        if not folder:
            folder = "in_memory"
        if arcpy.Exists(path):
            arcpy.management.Delete(path)
        arcpy.management.CreateFeatureclass(folder, name, "POLYLINE", spatial_reference=sr)
        arcpy.management.AddField(path, "ELEV", "DOUBLE")
        arcpy.management.AddField(path, "length_m", "DOUBLE")

    _create_contour_fc(kept_out)
    if rejected_out:
        _create_contour_fc(rejected_out)

    # Detect contour elevation field name (Contour in Spatial Analyst)
    elev_field = "Contour"
    existing_fields = [f.name for f in arcpy.ListFields(single_contours)]
    if elev_field not in existing_fields:
        for cand in ("CONTOUR", "ELEV", "elev"):
            if cand in existing_fields:
                elev_field = cand
                break

    kept_cnt = 0
    rej_cnt = 0

    kept_cur = arcpy.da.InsertCursor(kept_out, ["SHAPE@", "ELEV", "length_m"])
    rej_cur = arcpy.da.InsertCursor(rejected_out, ["SHAPE@", "ELEV", "length_m"]) if rejected_out else None

    try:
        with arcpy.da.SearchCursor(single_contours, ["SHAPE@", elev_field]) as cur:
            for geom, elev in cur:
                if geom is None:
                    continue
                length = float(geom.length)
                should_check = _is_closed_polyline(geom) if closed_only else True
                row = (geom, float(elev) if elev is not None else 0.0, round(length, 4))
                if should_check and length <= threshold:
                    rej_cnt += 1
                    if rej_cur:
                        rej_cur.insertRow(row)
                else:
                    kept_cnt += 1
                    kept_cur.insertRow(row)
    finally:
        del kept_cur
        if rej_cur:
            del rej_cur

    for tmp in (raw_contours, single_contours):
        if arcpy.Exists(tmp):
            arcpy.management.Delete(tmp)

    if messages:
        messages.addMessage(
            f"Contours: kept {kept_cnt}, rejected {rej_cnt} (threshold: {threshold:.2f} m)."
        )
    return kept_out, rejected_out, threshold, kept_cnt, rej_cnt


def compute_ri_grid(
    dem_path: str,
    contours_fc: str,
    slope_raster: str,
    grid_size: float,
    grid_type: str,  # "SQUARE" or "HEXAGON"
    min_coverage: float,
    out_grid_fc: str,
    messages=None,
) -> tuple:
    """
    Creates Square or Hexagonal grid aligned to DEM extent, computes zonal DEM coverage,
    H_min_mx (MAX - MIN), slope_mean, contour length per cell, and all 5 RI units.
    Returns (out_grid_fc, cell_count).
    """
    arcpy.CheckOutExtension("Spatial")
    ras = arcpy.Raster(dem_path)
    ext = ras.extent
    sr = ras.spatialReference
    pixel_area = abs(float(ras.meanCellWidth)) * abs(float(ras.meanCellHeight))

    scratch = "in_memory"
    raw_grid = os.path.join(scratch, "ri_raw_grid")
    zonal_dem_tbl = os.path.join(scratch, "ri_zonal_dem")
    zonal_slp_tbl = os.path.join(scratch, "ri_zonal_slp")
    intersect_fc = os.path.join(scratch, "ri_contour_intersect")

    for tmp in (raw_grid, zonal_dem_tbl, zonal_slp_tbl, intersect_fc):
        if arcpy.Exists(tmp):
            arcpy.management.Delete(tmp)

    # Cell area for GenerateTessellation
    if grid_type.upper() == "HEXAGON":
        shape_type = "HEXAGON"
        cell_area = (3.0 * math.sqrt(3.0) / 2.0) * ((grid_size / 2.0) ** 2) * (4.0 / 3.0)
        # Match QGIS hexagon spacing where horizontal/vertical spacing = grid_size
        cell_area = (math.sqrt(3.0) / 2.0) * (grid_size ** 2)
    else:
        shape_type = "SQUARE"
        cell_area = grid_size * grid_size

    if messages:
        messages.addMessage(f"Generating {shape_type} grid (cell size = {grid_size} m)...")

    arcpy.management.GenerateTessellation(
        Output_Feature_Class=raw_grid,
        Extent=ext,
        Shape_Type=shape_type,
        Size=f"{cell_area} SquareMeters",
        Spatial_Reference=sr,
    )

    oid_field = arcpy.Describe(raw_grid).OIDFieldName
    arcpy.management.AddField(raw_grid, "cell_uid", "LONG")
    arcpy.management.CalculateField(raw_grid, "cell_uid", f"!{oid_field}!", "PYTHON3")

    # 1. Zonal stats on DEM (COUNT, MIN, MAX -> dem_pixel, area_m2, H_min_mx)
    arcpy.sa.ZonalStatisticsAsTable(
        in_zone_data=raw_grid,
        zone_field="cell_uid",
        in_value_raster=dem_path,
        out_table=zonal_dem_tbl,
        ignore_nodata="DATA",
        statistics_type="MIN_MAX_MEAN",
    )
    dem_stats = {}
    with arcpy.da.SearchCursor(zonal_dem_tbl, ["cell_uid", "COUNT", "MIN", "MAX"]) as cur:
        for uid, cnt, vmin, vmax in cur:
            dem_stats[int(uid)] = (
                int(cnt or 0),
                float(vmin) if vmin is not None else 0.0,
                float(vmax) if vmax is not None else 0.0,
            )

    # 2. Zonal stats on Slope (MEAN -> slope_mean)
    arcpy.sa.ZonalStatisticsAsTable(
        in_zone_data=raw_grid,
        zone_field="cell_uid",
        in_value_raster=slope_raster,
        out_table=zonal_slp_tbl,
        ignore_nodata="DATA",
        statistics_type="MEAN",
    )
    slp_stats = {}
    with arcpy.da.SearchCursor(zonal_slp_tbl, ["cell_uid", "MEAN"]) as cur:
        for uid, mean_val in cur:
            slp_stats[int(uid)] = float(mean_val) if mean_val is not None else 0.0

    # 3. Intersect filtered contours with grid to sum length_m per cell_uid
    length_by_cell = {}
    if int(arcpy.management.GetCount(contours_fc)[0]) > 0:
        arcpy.analysis.Intersect(
            in_features=[raw_grid, contours_fc],
            out_feature_class=intersect_fc,
            join_attributes="ONLY_FID",
            output_type="LINE",
        )
        # FID field from raw_grid
        fid_field = [f.name for f in arcpy.ListFields(intersect_fc) if f.name.upper().startswith("FID_")][0]
        # Map OID -> cell_uid (identical because cell_uid = OID)
        with arcpy.da.SearchCursor(intersect_fc, [fid_field, "SHAPE@LENGTH"]) as cur:
            for fid, seg_len in cur:
                if fid is not None and seg_len is not None:
                    uid = int(fid)
                    length_by_cell[uid] = length_by_cell.get(uid, 0.0) + float(seg_len)

    # 4. Build final output feature class with all 11 standard fields (<=10 chars for SHP compatibility)
    out_folder, out_name = os.path.split(out_grid_fc)
    if not out_folder:
        out_folder = "in_memory"
    if arcpy.Exists(out_grid_fc):
        arcpy.management.Delete(out_grid_fc)

    arcpy.management.CreateFeatureclass(out_folder, out_name, "POLYGON", spatial_reference=sr)
    field_defs = [
        ("grid_id", "LONG"),
        ("length_m", "DOUBLE"),
        ("area_m2", "DOUBLE"),
        ("dem_pixel", "DOUBLE"),
        ("RI_m_m2", "DOUBLE"),
        ("RI_m_ar", "DOUBLE"),
        ("RI_m_ha", "DOUBLE"),
        ("RI_m_km2", "DOUBLE"),
        ("RI_km_km2", "DOUBLE"),
        ("slope_mean", "DOUBLE"),
        ("H_min_mx", "DOUBLE"),
    ]
    for fname, ftype in field_defs:
        arcpy.management.AddField(out_grid_fc, fname, ftype)

    insert_fields = ["SHAPE@"] + [f[0] for f in field_defs]
    grid_id = 1
    with arcpy.da.InsertCursor(out_grid_fc, insert_fields) as icur:
        with arcpy.da.SearchCursor(raw_grid, ["SHAPE@", "cell_uid"]) as scur:
            for geom, uid in scur:
                if geom is None:
                    continue
                uid = int(uid)
                full_area = float(geom.area)
                valid_cnt, h_min, h_max = dem_stats.get(uid, (0, 0.0, 0.0))
                valid_area = min(full_area, float(valid_cnt) * pixel_area)
                cov_ratio = valid_area / full_area if full_area > 0 else 0.0

                if cov_ratio < min_coverage or valid_area <= 0:
                    continue

                total_len = length_by_cell.get(uid, 0.0)
                ri = compute_all_ri_units(total_len, valid_area)
                slope_val = slp_stats.get(uid, 0.0)
                h_diff = max(0.0, h_max - h_min)

                icur.insertRow((
                    geom,
                    grid_id,
                    round(total_len, 4),
                    round(valid_area, 4),
                    round(cov_ratio, 4),
                    ri["RI_m_m2"],
                    ri["RI_m_ar"],
                    ri["RI_m_ha"],
                    ri["RI_m_km2"],
                    ri["RI_km_km2"],
                    round(slope_val, 4),
                    round(h_diff, 4),
                ))
                grid_id += 1

    for tmp in (raw_grid, zonal_dem_tbl, zonal_slp_tbl, intersect_fc):
        if arcpy.Exists(tmp):
            arcpy.management.Delete(tmp)

    kept_cells = grid_id - 1
    if messages:
        messages.addMessage(f"RI grid created: {kept_cells} valid cells (min coverage >= {min_coverage:.2f}).")
    return out_grid_fc, kept_cells


def rasterize_ri_grid(
    grid_fc: str,
    dem_path: str,
    grid_size: float,
    grid_type: str,
    field_name: str,
    out_raster: str,
) -> str:
    """Rasterizes the selected RI field to Float32 GeoTIFF with NoData = -9999."""
    ras = arcpy.Raster(dem_path)
    pixel_size = grid_size if grid_type.upper() == "SQUARE" else max(
        abs(float(ras.meanCellWidth)), abs(float(ras.meanCellHeight))
    )
    prev_extent = arcpy.env.extent
    prev_snap = arcpy.env.snapRaster
    try:
        arcpy.env.extent = ras.extent
        arcpy.env.snapRaster = dem_path
        arcpy.conversion.PolygonToRaster(
            in_features=grid_fc,
            value_field=field_name,
            out_rasterdataset=out_raster,
            cell_assignment="CELL_CENTER",
            cellsize=pixel_size,
        )
    finally:
        arcpy.env.extent = prev_extent
        arcpy.env.snapRaster = prev_snap
    return out_raster
