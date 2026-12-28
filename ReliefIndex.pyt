# -*- coding: utf-8 -*-
"""
Relief Index (RI) — ArcGIS Pro Python Toolbox (v1.0.6)
Author: Bartłomiej Szypuła <bartlomiej.szypula@us.edu.pl>
Homepage: https://github.com/barciuro/qgis-relief-index
License: GNU GPL v3.0

Faithful ArcGIS Pro port of the QGIS 'Relief Index' plugin with 6 tools:
1. Calculate Relief Index (RI)  — full pipeline (resampling, Stage A/B focal filters,
   contours + k*pi*r noise filtering, Square/Hexagon grid, all 5 RI units, slope_mean,
   H_min_mx, GeoTIFF rasterization, Comparison Mode, CSV stats, Excel/PNG histogram)
2. Focal Filter (DEM / RI)      — standalone moving-window filter (Mean, Median, Gaussian, SD, Min, Max)
3. Compare Statistics           — descriptive & comparison error metrics (ME, MAE, RMSE, R2, r, rho)
4. Histogram & Excel Export     — raster histogram to .xlsx (with embedded chart), .csv, and .png
5. Download GUGiK DTM (Poland)  — WCS 1 m / 5 m with automatic tiling & mosaic (EPSG:2180)
6. Download Global DEM (30 m)   — SRTM GL1, ALOS AW3D30, ASTER GDEM v3, Copernicus GLO-30
"""
import os
import sys
import tempfile
import arcpy

TOOLBOX_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOLBOX_DIR not in sys.path:
    sys.path.insert(0, TOOLBOX_DIR)

from relief_index_arcpy.core_math import (
    FILTER_TYPES,
    compute_comparison_stats,
    compute_descriptive_stats,
    compute_histogram_data,
    export_histogram_csv,
    export_histogram_png,
    export_histogram_xlsx,
    export_stats_csv,
)
from relief_index_arcpy.core_arcpy import (
    RI_FIELDS,
    apply_focal_filter_raster,
    compute_ri_grid,
    compute_slope,
    generate_and_filter_contours,
    inspect_dem,
    raster_to_float_array,
    rasterize_ri_grid,
    resample_dem,
)
from relief_index_arcpy.core_online import (
    download_global_dem,
    download_gugik_wcs,
    project_extent,
)


def _add_suffix(path: str, suffix: str) -> str:
    base, ext = os.path.splitext(path)
    return f"{base}{suffix}{ext}"


def _log_stats(messages, title: str, stats: dict):
    messages.addMessage(f"--- {title} ---")
    for k, v in stats.items():
        if isinstance(v, float):
            messages.addMessage(f"  {k}: {v:.6f}")
        else:
            messages.addMessage(f"  {k}: {v}")


class Toolbox(object):
    def __init__(self):
        self.label = "Relief Index (RI)"
        self.alias = "relief_index"
        self.description = (
            "Quantitative geomorphometric analysis of terrain relief intensity (RI = sum(L) / A) "
            "from DEM/DTM data — ArcGIS Pro Python Toolbox (v1.0.6)."
        )
        self.tools = [
            DownloadGUGiKDEMTool,
            DownloadGlobalDEMTool,
            CalculateReliefIndex,
            FocalFilterTool,
            CompareStatisticsTool,
            HistogramExportTool,
        ]


class CalculateReliefIndex(object):
    def __init__(self):
        self.label = "3. Calculate Relief Index (RI)"
        self.description = (
            "Full Relief Index (RI) pipeline: optional DEM resampling, Stage A/B focal smoothing, "
            "contour generation with k*pi*r noise filtering, Square/Hexagonal grid with 5 RI units, "
            "slope_mean, H_min_mx, GeoTIFF rasterization, Comparison Mode, and statistics/histogram export."
        )
        self.canRunInBackground = False

    def getParameterInfo(self):
        p_dem = arcpy.Parameter(
            displayName="Input DEM / DTM Raster (metric CRS)",
            name="input_dem",
            datatype="GPRasterLayer",
            parameterType="Required",
            direction="Input",
        )
        p_resamp = arcpy.Parameter(
            displayName="Resample DEM Resolution [m] (0 = keep original)",
            name="target_resolution",
            datatype="GPDouble",
            parameterType="Optional",
            direction="Input",
        )
        p_resamp.value = 0.0

        p_interval = arcpy.Parameter(
            displayName="Contour Interval [m]",
            name="contour_interval",
            datatype="GPDouble",
            parameterType="Required",
            direction="Input",
            category="Contours & Noise Filtering",
        )
        p_interval.value = 1.0

        p_mult_k = arcpy.Parameter(
            displayName="Threshold Multiplier k (k * pi * r)",
            name="multiplier_k",
            datatype="GPDouble",
            parameterType="Optional",
            direction="Input",
            category="Contours & Noise Filtering",
        )
        p_mult_k.value = 1.0

        p_custom_len = arcpy.Parameter(
            displayName="Custom Minimum Contour Length [m] (overrides k * pi * r when > 0)",
            name="custom_min_length",
            datatype="GPDouble",
            parameterType="Optional",
            direction="Input",
            category="Contours & Noise Filtering",
        )
        p_custom_len.value = 0.0

        p_closed = arcpy.Parameter(
            displayName="Filter minimum length for closed loops only",
            name="closed_only",
            datatype="GPBoolean",
            parameterType="Optional",
            direction="Input",
            category="Contours & Noise Filtering",
        )
        p_closed.value = True

        p_grid_type = arcpy.Parameter(
            displayName="Basic Grid Type",
            name="grid_type",
            datatype="GPString",
            parameterType="Required",
            direction="Input",
            category="Grid & Slope Parameters",
        )
        p_grid_type.filter.type = "ValueList"
        p_grid_type.filter.list = ["SQUARE", "HEXAGON"]
        p_grid_type.value = "SQUARE"

        p_grid_size = arcpy.Parameter(
            displayName="Grid Cell Size [m]",
            name="grid_size",
            datatype="GPDouble",
            parameterType="Required",
            direction="Input",
            category="Grid & Slope Parameters",
        )
        p_grid_size.value = 50.0

        p_min_cov = arcpy.Parameter(
            displayName="Minimum DEM Coverage Ratio (dem_pixel, 0.01 - 1.0)",
            name="min_coverage",
            datatype="GPDouble",
            parameterType="Required",
            direction="Input",
            category="Grid & Slope Parameters",
        )
        p_min_cov.value = 0.75

        p_ri_field = arcpy.Parameter(
            displayName="RI Unit for Output GeoTIFF Raster (vector table contains all 5)",
            name="raster_ri_field",
            datatype="GPString",
            parameterType="Required",
            direction="Input",
            category="Grid & Slope Parameters",
        )
        p_ri_field.filter.type = "ValueList"
        p_ri_field.filter.list = RI_FIELDS
        p_ri_field.value = "RI_m_m2"

        p_slope_pct = arcpy.Parameter(
            displayName="Compute Slope in Percent (unchecked = degrees)",
            name="slope_percent",
            datatype="GPBoolean",
            parameterType="Optional",
            direction="Input",
            category="Grid & Slope Parameters",
        )
        p_slope_pct.value = False

        # Stage A / Stage B focal filters + Comparison Mode
        p_stage_a = arcpy.Parameter(
            displayName="Stage A: Enable Input DEM Smoothing (before contours)",
            name="enable_stage_a",
            datatype="GPBoolean",
            parameterType="Optional",
            direction="Input",
            category="Focal Filters & Comparison Mode",
        )
        p_stage_a.value = False

        p_stage_a_stat = arcpy.Parameter(
            displayName="Stage A Filter Statistic",
            name="stage_a_stat",
            datatype="GPString",
            parameterType="Optional",
            direction="Input",
            category="Focal Filters & Comparison Mode",
        )
        p_stage_a_stat.filter.type = "ValueList"
        p_stage_a_stat.filter.list = FILTER_TYPES
        p_stage_a_stat.value = "Mean"

        p_stage_a_win = arcpy.Parameter(
            displayName="Stage A Window Size (pixels or meters)",
            name="stage_a_window",
            datatype="GPDouble",
            parameterType="Optional",
            direction="Input",
            category="Focal Filters & Comparison Mode",
        )
        p_stage_a_win.value = 3.0

        p_stage_a_meters = arcpy.Parameter(
            displayName="Stage A Window in Meters (unchecked = pixels)",
            name="stage_a_in_meters",
            datatype="GPBoolean",
            parameterType="Optional",
            direction="Input",
            category="Focal Filters & Comparison Mode",
        )
        p_stage_a_meters.value = False

        p_stage_b = arcpy.Parameter(
            displayName="Stage B: Enable Output RI Raster Smoothing (post-processing)",
            name="enable_stage_b",
            datatype="GPBoolean",
            parameterType="Optional",
            direction="Input",
            category="Focal Filters & Comparison Mode",
        )
        p_stage_b.value = False

        p_stage_b_stat = arcpy.Parameter(
            displayName="Stage B Filter Statistic",
            name="stage_b_stat",
            datatype="GPString",
            parameterType="Optional",
            direction="Input",
            category="Focal Filters & Comparison Mode",
        )
        p_stage_b_stat.filter.type = "ValueList"
        p_stage_b_stat.filter.list = FILTER_TYPES
        p_stage_b_stat.value = "Mean"

        p_stage_b_win = arcpy.Parameter(
            displayName="Stage B Window Size (pixels or meters)",
            name="stage_b_window",
            datatype="GPDouble",
            parameterType="Optional",
            direction="Input",
            category="Focal Filters & Comparison Mode",
        )
        p_stage_b_win.value = 3.0

        p_stage_b_meters = arcpy.Parameter(
            displayName="Stage B Window in Meters (unchecked = pixels)",
            name="stage_b_in_meters",
            datatype="GPBoolean",
            parameterType="Optional",
            direction="Input",
            category="Focal Filters & Comparison Mode",
        )
        p_stage_b_meters.value = False

        p_dual = arcpy.Parameter(
            displayName="Comparison Mode (Dual Run: Raw vs Smoothed + Error Metrics)",
            name="comparison_mode",
            datatype="GPBoolean",
            parameterType="Optional",
            direction="Input",
            category="Focal Filters & Comparison Mode",
        )
        p_dual.value = False

        # Outputs
        p_out_grid = arcpy.Parameter(
            displayName="Output RI Grid Feature Class (.shp / FileGDB)",
            name="output_grid",
            datatype="DEFeatureClass",
            parameterType="Required",
            direction="Output",
        )
        p_out_raster = arcpy.Parameter(
            displayName="Output RI Raster (.tif)",
            name="output_raster",
            datatype="DERasterDataset",
            parameterType="Optional",
            direction="Output",
        )
        p_out_contours = arcpy.Parameter(
            displayName="Output Filtered Contours (optional)",
            name="output_contours",
            datatype="DEFeatureClass",
            parameterType="Optional",
            direction="Output",
        )
        p_out_slope = arcpy.Parameter(
            displayName="Output Slope Raster (optional)",
            name="output_slope",
            datatype="DERasterDataset",
            parameterType="Optional",
            direction="Output",
        )
        p_out_rejected = arcpy.Parameter(
            displayName="Output Rejected Contours (optional)",
            name="output_rejected",
            datatype="DEFeatureClass",
            parameterType="Optional",
            direction="Output",
        )
        p_out_csv = arcpy.Parameter(
            displayName="Output Statistics Report (.csv, optional)",
            name="output_stats_csv",
            datatype="DEFile",
            parameterType="Optional",
            direction="Output",
        )
        p_out_csv.filter.list = ["csv"]

        p_out_xlsx = arcpy.Parameter(
            displayName="Output Histogram Excel Report (.xlsx with chart, optional)",
            name="output_hist_xlsx",
            datatype="DEFile",
            parameterType="Optional",
            direction="Output",
        )
        p_out_xlsx.filter.list = ["xlsx"]

        return [
            p_dem, p_resamp,
            p_interval, p_mult_k, p_custom_len, p_closed,
            p_grid_type, p_grid_size, p_min_cov, p_ri_field, p_slope_pct,
            p_stage_a, p_stage_a_stat, p_stage_a_win, p_stage_a_meters,
            p_stage_b, p_stage_b_stat, p_stage_b_win, p_stage_b_meters,
            p_dual,
            p_out_grid, p_out_raster, p_out_contours, p_out_slope, p_out_rejected,
            p_out_csv, p_out_xlsx,
        ]

    def updateParameters(self, parameters):
        # Toggle multiplier_k vs custom_min_length (mirroring QGIS v1.0.4 behavior)
        custom_len = parameters[4].value or 0.0
        parameters[3].enabled = (custom_len <= 0.0)

        stage_a_on = bool(parameters[11].value)
        for idx in (12, 13, 14):
            parameters[idx].enabled = stage_a_on

        stage_b_on = bool(parameters[15].value)
        for idx in (16, 17, 18):
            parameters[idx].enabled = stage_b_on

    def execute(self, parameters, messages):
        dem_input = parameters[0].valueAsText
        target_res = float(parameters[1].value or 0.0)
        interval = float(parameters[2].value)
        mult_k = float(parameters[3].value or 1.0)
        custom_len = float(parameters[4].value or 0.0)
        closed_only = bool(parameters[5].value)
        grid_type = parameters[6].valueAsText
        grid_size = float(parameters[7].value)
        min_cov = float(parameters[8].value)
        ri_field = parameters[9].valueAsText
        slope_pct = bool(parameters[10].value)

        stage_a_on = bool(parameters[11].value)
        stage_a_stat = parameters[12].valueAsText or "Mean"
        stage_a_win = float(parameters[13].value or 3.0)
        stage_a_m = bool(parameters[14].value)

        stage_b_on = bool(parameters[15].value)
        stage_b_stat = parameters[16].valueAsText or "Mean"
        stage_b_win = float(parameters[17].value or 3.0)
        stage_b_m = bool(parameters[18].value)

        dual_run = bool(parameters[19].value)

        out_grid = parameters[20].valueAsText
        out_raster = parameters[21].valueAsText
        out_contours = parameters[22].valueAsText
        out_slope = parameters[23].valueAsText
        out_rejected = parameters[24].valueAsText
        out_csv = parameters[25].valueAsText
        out_xlsx = parameters[26].valueAsText

        if dual_run and not (stage_a_on or stage_b_on):
            raise arcpy.ExecuteError(
                "Comparison Mode requires at least one focal filter (Stage A and/or Stage B) to be enabled."
            )

        meta = inspect_dem(dem_input)
        if meta["is_geographic"]:
            raise arcpy.ExecuteError(
                f"Input DEM uses a geographic CRS ({meta['crs_name']}). "
                "Please project it to a metric CRS (e.g., UTM or EPSG:2180) first."
            )

        messages.addMessage(
            f"DEM: {meta['crs_name']} | Pixel: {meta['rx']:.3f} x {meta['ry']:.3f} m | "
            f"Default threshold pi*r: {meta['min_contour_len']:.2f} m | Suggested grid: {meta['suggested_grid']:.1f} m"
        )

        tmp_dir = tempfile.mkdtemp(prefix="ri_arcpy_")
        work_dem = dem_input
        if target_res > 0 and abs(target_res - meta["resolution"]) > 1e-4:
            is_up = target_res < meta["resolution"]
            if is_up:
                messages.addWarningMessage(
                    "WARNING: Upsampling selected. Interpolation does not add real terrain detail."
                )
            resamp_tif = os.path.join(tmp_dir, "dem_resampled.tif")
            work_dem = resample_dem(dem_input, target_res, is_up, resamp_tif)
            meta = inspect_dem(work_dem)

        if grid_size < meta["min_stable_grid"]:
            messages.addWarningMessage(
                f"STATISTICAL WARNING: Grid cell ({grid_size} m) < 10x DEM pixel ({meta['min_stable_grid']:.1f} m)."
            )

        def _run_pipeline(dem_src, grid_dst, raster_dst, contours_dst, slope_dst, rej_dst, apply_b):
            slp_path = slope_dst or os.path.join(tmp_dir, f"slope_{os.path.basename(grid_dst)}.tif")
            compute_slope(dem_src, slope_pct, slp_path)
            cnt_path = contours_dst or os.path.join("in_memory", f"cnt_{abs(hash(grid_dst)) % 100000}")
            generate_and_filter_contours(
                dem_src, interval, meta["resolution"], mult_k,
                custom_len if custom_len > 0 else None, closed_only,
                cnt_path, rej_dst, messages
            )
            compute_ri_grid(dem_src, cnt_path, slp_path, grid_size, grid_type, min_cov, grid_dst, messages)
            final_ras = None
            if raster_dst:
                if apply_b:
                    raw_ras = os.path.join(tmp_dir, f"ri_raw_{abs(hash(raster_dst)) % 100000}.tif")
                    rasterize_ri_grid(grid_dst, dem_src, grid_size, grid_type, ri_field, raw_ras)
                    apply_focal_filter_raster(raw_ras, stage_b_stat, stage_b_win, stage_b_m, raster_dst, messages)
                else:
                    rasterize_ri_grid(grid_dst, dem_src, grid_size, grid_type, ri_field, raster_dst)
                final_ras = raster_dst
            return grid_dst, final_ras

        comp_stats = None
        if dual_run and (not stage_a_on) and stage_b_on:
            # Stage B-only optimization (same as QGIS v1.0.3+): compute contours & grid ONCE!
            messages.addMessage("Comparison Mode (Stage B only): computing contours and grid once...")
            raw_ras = _add_suffix(out_raster, "_raw") if out_raster else os.path.join(tmp_dir, "ri_raw.tif")
            _run_pipeline(work_dem, out_grid, raw_ras, out_contours, out_slope, out_rejected, apply_b=False)
            smooth_ras = out_raster or os.path.join(tmp_dir, "ri_smoothed.tif")
            apply_focal_filter_raster(raw_ras, stage_b_stat, stage_b_win, stage_b_m, smooth_ras, messages)
            ref_arr, _ = raster_to_float_array(raw_ras)
            tst_arr, _ = raster_to_float_array(smooth_ras)
            comp_stats = compute_comparison_stats(ref_arr.ravel(), tst_arr.ravel())
            active_raster = smooth_ras
        elif dual_run and stage_a_on:
            messages.addMessage("Comparison Mode (Pass 1/2 — Raw without smoothing)...")
            raw_grid = _add_suffix(out_grid, "_raw")
            raw_ras = _add_suffix(out_raster, "_raw") if out_raster else None
            _run_pipeline(work_dem, raw_grid, raw_ras, None, None, None, apply_b=False)

            messages.addMessage("Comparison Mode (Pass 2/2 — Smoothed)...")
            dem_a = os.path.join(tmp_dir, "dem_stage_a.tif")
            apply_focal_filter_raster(work_dem, stage_a_stat, stage_a_win, stage_a_m, dem_a, messages)
            _run_pipeline(dem_a, out_grid, out_raster, out_contours, out_slope, out_rejected, apply_b=stage_b_on)

            if stage_b_on and raw_ras and out_raster:
                ref_arr, _ = raster_to_float_array(raw_ras)
                tst_arr, _ = raster_to_float_array(out_raster)
                comp_stats = compute_comparison_stats(ref_arr.ravel(), tst_arr.ravel())
            else:
                ref_vals = {r[0]: r[1] for r in arcpy.da.SearchCursor(raw_grid, ["grid_id", ri_field])}
                tst_vals = {r[0]: r[1] for r in arcpy.da.SearchCursor(out_grid, ["grid_id", ri_field])}
                common = sorted(set(ref_vals.keys()) & set(tst_vals.keys()))
                comp_stats = compute_comparison_stats([ref_vals[k] for k in common], [tst_vals[k] for k in common])
            active_raster = out_raster
        else:
            dem_use = work_dem
            if stage_a_on:
                dem_a = os.path.join(tmp_dir, "dem_stage_a.tif")
                dem_use = apply_focal_filter_raster(work_dem, stage_a_stat, stage_a_win, stage_a_m, dem_a, messages)
            _run_pipeline(dem_use, out_grid, out_raster, out_contours, out_slope, out_rejected, apply_b=stage_b_on)
            active_raster = out_raster

        # Descriptive statistics from output grid
        grid_vals = [r[0] for r in arcpy.da.SearchCursor(out_grid, [ri_field]) if r[0] is not None]
        desc_stats = compute_descriptive_stats(grid_vals)
        _log_stats(messages, f"Descriptive Statistics ({ri_field})", desc_stats)
        if comp_stats:
            _log_stats(messages, "Comparison Statistics (Raw vs Smoothed)", comp_stats)

        if out_csv:
            export_stats_csv(out_csv, desc_stats, comp_stats)
            messages.addMessage(f"Statistics CSV saved: {out_csv}")

        if out_xlsx:
            if active_raster and arcpy.Exists(active_raster):
                arr, _ = raster_to_float_array(active_raster)
                hdata = compute_histogram_data(arr.ravel(), num_bins=20, title=f"Relief Index ({ri_field})")
            else:
                hdata = compute_histogram_data(grid_vals, num_bins=20, title=f"Relief Index ({ri_field})")
            export_histogram_xlsx(out_xlsx, hdata)
            messages.addMessage(f"Histogram Excel (.xlsx) saved: {out_xlsx}")


class FocalFilterTool(object):
    def __init__(self):
        self.label = "4. Focal Filter (DEM / RI Raster)"
        self.description = "Applies a NoData-safe moving-window filter (Mean, Median, Gaussian, SD, Min, Max) to a raster."
        self.canRunInBackground = False

    def getParameterInfo(self):
        p_in = arcpy.Parameter(
            displayName="Input Raster",
            name="input_raster",
            datatype="GPRasterLayer",
            parameterType="Required",
            direction="Input",
        )
        p_stat = arcpy.Parameter(
            displayName="Filter Statistic",
            name="filter_stat",
            datatype="GPString",
            parameterType="Required",
            direction="Input",
        )
        p_stat.filter.type = "ValueList"
        p_stat.filter.list = FILTER_TYPES
        p_stat.value = "Mean"
        p_win = arcpy.Parameter(
            displayName="Window Size",
            name="window_size",
            datatype="GPDouble",
            parameterType="Required",
            direction="Input",
        )
        p_win.value = 3.0
        p_m = arcpy.Parameter(
            displayName="Window Size in Meters (unchecked = pixels)",
            name="in_meters",
            datatype="GPBoolean",
            parameterType="Optional",
            direction="Input",
        )
        p_m.value = False
        p_out = arcpy.Parameter(
            displayName="Output Filtered Raster (.tif)",
            name="output_raster",
            datatype="DERasterDataset",
            parameterType="Required",
            direction="Output",
        )
        return [p_in, p_stat, p_win, p_m, p_out]

    def execute(self, parameters, messages):
        apply_focal_filter_raster(
            parameters[0].valueAsText,
            parameters[1].valueAsText,
            float(parameters[2].value),
            bool(parameters[3].value),
            parameters[4].valueAsText,
            messages,
        )


class CompareStatisticsTool(object):
    def __init__(self):
        self.label = "5. Compare Statistics (Descriptive & Error Metrics)"
        self.description = "Computes descriptive statistics and comparison metrics (ME, MAE, RMSE, R2, Pearson r, Spearman rho)."
        self.canRunInBackground = False

    def getParameterInfo(self):
        p_ref = arcpy.Parameter(
            displayName="Reference Raster",
            name="ref_raster",
            datatype="GPRasterLayer",
            parameterType="Required",
            direction="Input",
        )
        p_tst = arcpy.Parameter(
            displayName="Test Raster (optional)",
            name="test_raster",
            datatype="GPRasterLayer",
            parameterType="Optional",
            direction="Input",
        )
        p_csv = arcpy.Parameter(
            displayName="Output Statistics Report (.csv)",
            name="output_csv",
            datatype="DEFile",
            parameterType="Required",
            direction="Output",
        )
        p_csv.filter.list = ["csv"]
        return [p_ref, p_tst, p_csv]

    def execute(self, parameters, messages):
        ref_arr, _ = raster_to_float_array(parameters[0].valueAsText)
        desc = compute_descriptive_stats(ref_arr.ravel())
        _log_stats(messages, "Descriptive Statistics", desc)

        comp = None
        if parameters[1].valueAsText:
            tst_arr, _ = raster_to_float_array(parameters[1].valueAsText)
            if ref_arr.shape != tst_arr.shape:
                raise arcpy.ExecuteError(
                    f"Raster dimensions do not match: {ref_arr.shape} vs {tst_arr.shape}."
                )
            comp = compute_comparison_stats(ref_arr.ravel(), tst_arr.ravel())
            _log_stats(messages, "Comparison Statistics", comp)

        export_stats_csv(parameters[2].valueAsText, desc, comp)
        messages.addMessage(f"Saved CSV report: {parameters[2].valueAsText}")


class HistogramExportTool(object):
    def __init__(self):
        self.label = "6. Histogram & Excel / CSV / PNG Export"
        self.description = "Generates raster histogram (2-100 bins) and exports to Excel (.xlsx with chart), CSV, and PNG."
        self.canRunInBackground = False

    def getParameterInfo(self):
        p_ras = arcpy.Parameter(
            displayName="Input Raster",
            name="input_raster",
            datatype="GPRasterLayer",
            parameterType="Required",
            direction="Input",
        )
        p_bins = arcpy.Parameter(
            displayName="Number of Bins (2-100)",
            name="num_bins",
            datatype="GPLong",
            parameterType="Required",
            direction="Input",
        )
        p_bins.value = 20
        p_xlsx = arcpy.Parameter(
            displayName="Output Excel (.xlsx with embedded chart)",
            name="out_xlsx",
            datatype="DEFile",
            parameterType="Optional",
            direction="Output",
        )
        p_xlsx.filter.list = ["xlsx"]
        p_csv = arcpy.Parameter(
            displayName="Output CSV Table (.csv)",
            name="out_csv",
            datatype="DEFile",
            parameterType="Optional",
            direction="Output",
        )
        p_csv.filter.list = ["csv"]
        p_png = arcpy.Parameter(
            displayName="Output Chart Image (.png)",
            name="out_png",
            datatype="DEFile",
            parameterType="Optional",
            direction="Output",
        )
        p_png.filter.list = ["png"]
        return [p_ras, p_bins, p_xlsx, p_csv, p_png]

    def execute(self, parameters, messages):
        ras_path = parameters[0].valueAsText
        arr, _ = raster_to_float_array(ras_path)
        hdata = compute_histogram_data(
            arr.ravel(), int(parameters[1].value), title=f"Histogram: {os.path.basename(ras_path)}"
        )
        if parameters[2].valueAsText:
            export_histogram_xlsx(parameters[2].valueAsText, hdata)
            messages.addMessage(f"Saved Excel: {parameters[2].valueAsText}")
        if parameters[3].valueAsText:
            export_histogram_csv(parameters[3].valueAsText, hdata)
            messages.addMessage(f"Saved CSV: {parameters[3].valueAsText}")
        if parameters[4].valueAsText:
            export_histogram_png(parameters[4].valueAsText, hdata)
            messages.addMessage(f"Saved PNG: {parameters[4].valueAsText}")


class DownloadGUGiKDEMTool(object):
    def __init__(self):
        self.label = "1. Download GUGiK DTM (Poland — WCS 1 m / 5 m)"
        self.description = "Downloads Polish GUGiK DTM (PL-EVRF2007-NH, EPSG:2180) via WCS with automatic tiling."
        self.canRunInBackground = False

    def getParameterInfo(self):
        p_ext = arcpy.Parameter(
            displayName="Study Area Layer (Extent)",
            name="extent_layer",
            datatype="GPLayer",
            parameterType="Required",
            direction="Input",
        )
        p_res = arcpy.Parameter(
            displayName="WCS Resolution",
            name="resolution",
            datatype="GPString",
            parameterType="Required",
            direction="Input",
        )
        p_res.filter.type = "ValueList"
        p_res.filter.list = ["1 m (GRID1)", "5 m (GRID5)"]
        p_res.value = "1 m (GRID1)"
        p_out = arcpy.Parameter(
            displayName="Output GeoTIFF (.tif)",
            name="output_tif",
            datatype="DERasterDataset",
            parameterType="Required",
            direction="Output",
        )
        return [p_ext, p_res, p_out]

    def execute(self, parameters, messages):
        ext = arcpy.Describe(parameters[0].valueAsText).extent
        ext_2180 = project_extent(ext, 2180)
        res_m = 1.0 if "1 m" in parameters[1].valueAsText else 5.0
        download_gugik_wcs(ext_2180, res_m, parameters[2].valueAsText, messages=messages)


class DownloadGlobalDEMTool(object):
    def __init__(self):
        self.label = "2. Download Global DEM (30 m)"
        self.description = "Downloads SRTM GL1, ALOS AW3D30, ASTER GDEM v3, or Copernicus DEM GLO-30 with auto-reprojection."
        self.canRunInBackground = False

    def getParameterInfo(self):
        p_ext = arcpy.Parameter(
            displayName="Study Area Layer (Extent)",
            name="extent_layer",
            datatype="GPLayer",
            parameterType="Required",
            direction="Input",
        )
        p_ds = arcpy.Parameter(
            displayName="Global DEM Dataset",
            name="dataset",
            datatype="GPString",
            parameterType="Required",
            direction="Input",
        )
        p_ds.filter.type = "ValueList"
        p_ds.filter.list = [
            "Copernicus DEM GLO-30 (30 m)",
            "SRTM GL1 (30 m — OpenTopography)",
            "ALOS AW3D30 (30 m — OpenTopography)",
            "ASTER GDEM v3 (30 m — Earthdata / NASADEM)",
        ]
        p_ds.value = "Copernicus DEM GLO-30 (30 m)"

        p_crs = arcpy.Parameter(
            displayName="Auto-Reproject Output CRS",
            name="reproject_mode",
            datatype="GPString",
            parameterType="Required",
            direction="Input",
        )
        p_crs.filter.type = "ValueList"
        p_crs.filter.list = ["Auto UTM Zone (meters)", "EPSG:2180 (PL-1992)", "Keep EPSG:4326"]
        p_crs.value = "Auto UTM Zone (meters)"

        p_ot = arcpy.Parameter(
            displayName="OpenTopography API Key (optional)",
            name="opentopo_key",
            datatype="GPStringHidden",
            parameterType="Optional",
            direction="Input",
        )
        p_ed = arcpy.Parameter(
            displayName="NASA Earthdata Bearer Token (optional)",
            name="earthdata_token",
            datatype="GPStringHidden",
            parameterType="Optional",
            direction="Input",
        )
        p_out = arcpy.Parameter(
            displayName="Output GeoTIFF (.tif)",
            name="output_tif",
            datatype="DERasterDataset",
            parameterType="Required",
            direction="Output",
        )
        return [p_ext, p_ds, p_crs, p_ot, p_ed, p_out]

    def execute(self, parameters, messages):
        ext = arcpy.Describe(parameters[0].valueAsText).extent
        ext_4326 = project_extent(ext, 4326)
        out_path, epsg = download_global_dem(
            ext_4326,
            parameters[1].valueAsText,
            parameters[2].valueAsText,
            parameters[5].valueAsText,
            parameters[3].valueAsText or "",
            parameters[4].valueAsText or "",
            messages=messages,
        )
        messages.addMessage(f"Saved Global DEM ({epsg}): {out_path}")
