"""
Online DEM download clients for ArcGIS Pro:
- Polish GUGiK DTM: WCS (1 m / 5 m with automatic tiling & mosaic to EPSG:2180) and WFS Skorowidze
- Global 30 m DEMs: SRTM GL1, ALOS AW3D30 (OpenTopography API), ASTER GDEM v3 (NASA Earthdata / MPC NASADEM),
  Copernicus DEM GLO-30 (OpenTopography / Microsoft Planetary Computer STAC)
- Automatic reprojection to metric CRS (Auto-UTM or EPSG:2180)
"""
import json
import math
import os
import tempfile
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import arcpy

USER_AGENT = "ArcGISPro-ReliefIndex-Toolbox/1.0.6"

DEFAULT_GUGIK_WCS_1M = (
    "https://mapy.geoportal.gov.pl/wss/service/PZGIK/NMT/GRID1/WCS/DigitalTerrainModelFormatTIFF"
)
DEFAULT_GUGIK_WCS_5M = (
    "https://mapy.geoportal.gov.pl/wss/service/PZGIK/NMT/GRID5/WCS/DigitalTerrainModelFormatTIFF"
)
DEFAULT_GUGIK_WFS_INDEX = (
    "https://mapy.geoportal.gov.pl/wss/service/PZGIK/NumerycznyModelTerenuEVRF2007/WFS/Skorowidze"
)

OPENTOPO_API_URL = "https://portal.opentopography.org/API/globaldem"
MPC_STAC_SEARCH_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
MPC_SIGN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"
LPDAAC_ASTER_BASE = "https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/ASTGTM.003"


def _http_get(url: str, headers: dict = None, timeout: int = 120) -> bytes:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme}")
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_post_json(url: str, payload: dict, timeout: int = 60) -> bytes:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def compute_utm_epsg(lon: float, lat: float) -> int:
    zone = max(1, min(60, int(math.floor((lon + 180.0) / 6.0)) + 1))
    return (32600 if lat >= 0.0 else 32700) + zone


def project_extent(extent, dst_epsg: int):
    dst_sr = arcpy.SpatialReference(dst_epsg)
    if extent.spatialReference and extent.spatialReference.factoryCode == dst_epsg:
        return extent
    return extent.projectAs(dst_sr)


def compute_tiles(xmin: float, ymin: float, xmax: float, ymax: float, max_tile_m: float) -> list:
    w = xmax - xmin
    h = ymax - ymin
    if w <= 0 or h <= 0:
        raise ValueError("Invalid download extent (zero width or height).")
    nx = max(1, int(math.ceil(w / max_tile_m)))
    ny = max(1, int(math.ceil(h / max_tile_m)))
    dx = w / nx
    dy = h / ny
    tiles = []
    for ix in range(nx):
        for iy in range(ny):
            tiles.append((xmin + ix * dx, ymin + iy * dy, xmin + (ix + 1) * dx, ymin + (iy + 1) * dy))
    return tiles


def _discover_wcs_coverage_id(wcs_url: str) -> str:
    cap_url = f"{wcs_url}?SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCapabilities"
    fallback = "DTM_PL-EVRF2007-NH_TIFF"
    try:
        raw = _http_get(cap_url, timeout=30)
        root = ET.fromstring(raw)
        for elem in root.iter():
            tag = elem.tag.split("}")[-1]
            if tag in ("CoverageId", "Identifier") and elem.text and elem.text.strip():
                return elem.text.strip()
    except Exception:
        return fallback
    return fallback


def download_gugik_wcs(extent_2180, resolution_m: float, out_tif: str, wcs_url: str = None, messages=None) -> str:
    if not wcs_url:
        wcs_url = DEFAULT_GUGIK_WCS_1M if resolution_m <= 2.5 else DEFAULT_GUGIK_WCS_5M

    max_tile_m = 2000.0 if resolution_m <= 2.5 else 10000.0
    tiles = compute_tiles(
        extent_2180.XMin, extent_2180.YMin, extent_2180.XMax, extent_2180.YMax, max_tile_m
    )
    if len(tiles) > 64:
        raise RuntimeError(
            f"Selected area requires {len(tiles)} WCS tiles (>64). Reduce extent or use 5 m resolution / WFS mode."
        )

    coverage_id = _discover_wcs_coverage_id(wcs_url)
    tmp_dir = tempfile.mkdtemp(prefix="gugik_wcs_")
    tile_files = []

    if messages:
        messages.addMessage(f"Downloading GUGiK WCS ({resolution_m:.0f} m), tiles: {len(tiles)}...")

    for idx, (x0, y0, x1, y1) in enumerate(tiles, start=1):
        w_px = max(2, int(round((x1 - x0) / resolution_m)))
        h_px = max(2, int(round((y1 - y0) / resolution_m)))

        params_100 = urllib.parse.urlencode({
            "SERVICE": "WCS",
            "VERSION": "1.0.0",
            "REQUEST": "GetCoverage",
            "COVERAGE": coverage_id,
            "CRS": "EPSG:2180",
            "BBOX": f"{x0:.2f},{y0:.2f},{x1:.2f},{y1:.2f}",
            "WIDTH": w_px,
            "HEIGHT": h_px,
            "FORMAT": "image/tiff",
        })
        url_100 = f"{wcs_url}?{params_100}"
        url_201 = (
            f"{wcs_url}?SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage"
            f"&COVERAGEID={urllib.parse.quote(coverage_id)}"
            f"&FORMAT=image/tiff"
            f"&SUBSET=x({x0:.2f},{x1:.2f})&SUBSET=y({y0:.2f},{y1:.2f})"
            f"&SUBSETTINGCRS=http://www.opengis.net/def/crs/EPSG/0/2180"
        )

        data = None
        last_err = None
        for try_url in (url_100, url_201):
            try:
                raw = _http_get(try_url)
                if raw[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
                    data = raw
                    break
                last_err = raw[:250].decode("utf-8", errors="ignore")
            except Exception as exc:
                last_err = str(exc)

        if data is None:
            raise RuntimeError(f"GUGiK WCS failed on tile {idx}/{len(tiles)}: {last_err}")

        tpath = os.path.join(tmp_dir, f"tile_{idx:03d}.tif")
        with open(tpath, "wb") as fh:
            fh.write(data)
        tile_files.append(tpath)
        if messages:
            messages.addMessage(f"Downloaded tile {idx}/{len(tiles)}.")

    out_folder, out_name = os.path.split(out_tif)
    sr_2180 = arcpy.SpatialReference(2180)
    if len(tile_files) == 1:
        with open(tile_files[0], "rb") as src, open(out_tif, "wb") as dst:
            dst.write(src.read())
        arcpy.management.DefineProjection(out_tif, sr_2180)
    else:
        arcpy.management.MosaicToNewRaster(
            input_rasters=tile_files,
            output_location=out_folder,
            raster_dataset_name_with_extension=out_name,
            coordinate_system_for_the_raster=sr_2180,
            pixel_type="32_BIT_FLOAT",
            number_of_bands=1,
            mosaic_method="MEAN",
        )
    return out_tif


def download_global_dem(
    extent_4326,
    dataset: str,
    reproject_mode: str,
    out_tif: str,
    opentopo_key: str = "",
    earthdata_token: str = "",
    messages=None,
) -> tuple:
    """Downloads SRTM GL1, ALOS AW3D30, ASTER GDEM v3, or Copernicus DEM GLO-30 and optionally reprojects."""
    tmp_dir = tempfile.mkdtemp(prefix="global_dem_")
    raw_tif = os.path.join(tmp_dir, "raw_4326.tif")

    def _download_ot(demtype):
        if not opentopo_key:
            raise RuntimeError(
                f"{demtype} requires a free OpenTopography API key (portal.opentopography.org)."
            )
        params = urllib.parse.urlencode({
            "demtype": demtype,
            "south": f"{extent_4326.YMin:.6f}",
            "north": f"{extent_4326.YMax:.6f}",
            "west": f"{extent_4326.XMin:.6f}",
            "east": f"{extent_4326.XMax:.6f}",
            "outputFormat": "GTiff",
            "API_Key": opentopo_key.strip(),
        })
        if messages:
            messages.addMessage(f"Downloading {demtype} from OpenTopography API...")
        raw = _http_get(f"{OPENTOPO_API_URL}?{params}")
        if raw[:4] not in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
            raise RuntimeError(f"OpenTopography API error: {raw[:250].decode('utf-8', errors='ignore')}")
        with open(raw_tif, "wb") as fh:
            fh.write(raw)

    def _download_mpc(collection):
        if messages:
            messages.addMessage(f"Querying Microsoft Planetary Computer ({collection})...")
        payload = {
            "collections": [collection],
            "bbox": [extent_4326.XMin, extent_4326.YMin, extent_4326.XMax, extent_4326.YMax],
            "limit": 16,
        }
        data = json.loads(_http_post_json(MPC_STAC_SEARCH_URL, payload).decode("utf-8"))
        feats = data.get("features", [])
        if not feats:
            raise RuntimeError(f"No tiles found in Planetary Computer collection '{collection}'.")

        tile_paths = []
        for idx, feat in enumerate(feats, start=1):
            assets = feat.get("assets", {})
            asset = assets.get("data") or assets.get("elevation") or assets.get("dem")
            if not asset or "href" not in asset:
                continue
            href = asset["href"]
            signed = json.loads(
                _http_get(f"{MPC_SIGN_URL}?href={urllib.parse.quote(href, safe='')}", timeout=30).decode("utf-8")
            ).get("href", href)
            tpath = os.path.join(tmp_dir, f"mpc_{idx:02d}.tif")
            if messages:
                messages.addMessage(f"Downloading tile {idx}/{len(feats)}...")
            with open(tpath, "wb") as fh:
                fh.write(_http_get(signed, timeout=180))
            tile_paths.append(tpath)

        if len(tile_paths) == 1:
            mosaic_tif = tile_paths[0]
        else:
            arcpy.management.MosaicToNewRaster(
                input_rasters=tile_paths,
                output_location=tmp_dir,
                raster_dataset_name_with_extension="mpc_mosaic.tif",
                coordinate_system_for_the_raster=arcpy.SpatialReference(4326),
                pixel_type="32_BIT_FLOAT",
                number_of_bands=1,
            )
            mosaic_tif = os.path.join(tmp_dir, "mpc_mosaic.tif")

        rect_str = f"{extent_4326.XMin} {extent_4326.YMin} {extent_4326.XMax} {extent_4326.YMax}"
        arcpy.management.Clip(mosaic_tif, rect_str, raw_tif)

    if "SRTM" in dataset:
        _download_ot("SRTMGL1")
    elif "ALOS" in dataset:
        _download_ot("AW3D30")
    elif "ASTER" in dataset:
        if earthdata_token:
            lat_min, lat_max = int(math.floor(extent_4326.YMin)), int(math.floor(extent_4326.YMax))
            lon_min, lon_max = int(math.floor(extent_4326.XMin)), int(math.floor(extent_4326.XMax))
            tiles = []
            for lat in range(lat_min, lat_max + 1):
                ns = "N" if lat >= 0 else "S"
                for lon in range(lon_min, lon_max + 1):
                    ew = "E" if lon >= 0 else "W"
                    tname = f"ASTGTMV003_{ns}{abs(lat):02d}{ew}{abs(lon):03d}"
                    url = f"{LPDAAC_ASTER_BASE}/{tname}_dem.tif"
                    raw = _http_get(url, headers={"Authorization": f"Bearer {earthdata_token.strip()}"})
                    tpath = os.path.join(tmp_dir, f"{tname}_dem.tif")
                    with open(tpath, "wb") as fh:
                        fh.write(raw)
                    tiles.append(tpath)
            if len(tiles) == 1:
                mosaic_tif = tiles[0]
            else:
                arcpy.management.MosaicToNewRaster(
                    tiles, tmp_dir, "aster_mosaic.tif", arcpy.SpatialReference(4326), "32_BIT_FLOAT", None, 1
                )
                mosaic_tif = os.path.join(tmp_dir, "aster_mosaic.tif")
            rect_str = f"{extent_4326.XMin} {extent_4326.YMin} {extent_4326.XMax} {extent_4326.YMax}"
            arcpy.management.Clip(mosaic_tif, rect_str, raw_tif)
        else:
            if messages:
                messages.addWarningMessage(
                    "No NASA Earthdata token provided — using open NASADEM (30 m) from Planetary Computer."
                )
            _download_mpc("nasadem")
    else:
        if opentopo_key:
            _download_ot("COP30")
        else:
            _download_mpc("cop-dem-glo-30")

    if "4326" in reproject_mode:
        with open(raw_tif, "rb") as src, open(out_tif, "wb") as dst:
            dst.write(src.read())
        return out_tif, "EPSG:4326"

    if "2180" in reproject_mode:
        dst_epsg = 2180
    else:
        cx = 0.5 * (extent_4326.XMin + extent_4326.XMax)
        cy = 0.5 * (extent_4326.YMin + extent_4326.YMax)
        dst_epsg = compute_utm_epsg(cx, cy)

    if messages:
        messages.addMessage(f"Reprojecting DEM to EPSG:{dst_epsg} (Bilinear)...")
    arcpy.management.ProjectRaster(
        in_raster=raw_tif,
        out_raster=out_tif,
        out_coor_system=arcpy.SpatialReference(dst_epsg),
        resampling_type="BILINEAR",
    )
    return out_tif, f"EPSG:{dst_epsg}"
