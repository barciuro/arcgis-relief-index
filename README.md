# Relief Index (RI) — ArcGIS Pro Python Toolbox (v1.0.6)

ArcGIS Pro port of the QGIS **Relief Index** plugin by Bartłomiej Szypuła (`bartlomiej.szypula@us.edu.pl`).

## Requirements
- **ArcGIS Pro 3.x** (Python 3 + `arcpy` + `numpy` + `matplotlib`)
- **Spatial Analyst** extension (for `Contour`, `Slope`, and `ZonalStatisticsAsTable`)

## Installation in ArcGIS Pro
1. Unzip `Relief_Index_ArcGIS_Pro_v1_0_6.zip` to a permanent folder (e.g., `C:\GIS\Relief_Index_ArcGIS_Pro`).
2. In ArcGIS Pro, open the **Catalog** pane.
3. Right-click **Toolboxes** → **Add Toolbox**.
4. Select `ReliefIndex.pyt` from the extracted folder.
5. Expand **Relief Index (RI)** to access all 6 geoprocessing tools.

## Included Tools (Workflow Order)
1. **Download GUGiK DTM (Poland — WCS 1 m / 5 m)** — automatic tiling & mosaic to EPSG:2180.
2. **Download Global DEM (30 m)** — SRTM GL1, ALOS AW3D30, ASTER GDEM v3, Copernicus GLO-30 with auto-reprojection.
3. **Calculate Relief Index (RI)** — full pipeline (DEM resampling, Stage A & Stage B focal filters, contour generation & `k * pi * r` / custom noise filtering, Square or Hexagonal grid, `dem_pixel` coverage threshold, all 5 RI units `RI_m_m2`, `RI_m_ar`, `RI_m_ha`, `RI_m_km2`, `RI_km_km2`, `slope_mean`, `H_min_mx`, GeoTIFF rasterization, Comparison Mode, CSV stats, and `.xlsx` histogram with embedded chart).
4. **Focal Filter (DEM / RI Raster)** — standalone NoData-safe moving-window filter (Mean, Median, Gaussian, SD, Min, Max; pixels or meters) for post-processing or ModelBuilder workflows.
5. **Compare Statistics** — descriptive statistics and comparison error metrics (ME, MAE, RMSE, R², Pearson r, Spearman ρ) exported to CSV.
6. **Histogram & Excel / CSV / PNG Export** — standalone raster histogram export.
