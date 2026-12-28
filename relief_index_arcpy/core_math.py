"""
Pure-Python / NumPy mathematical engine for Relief Index (ArcGIS Pro):
- Two-stage focal filters (Mean, Median, Gaussian, SD, Min, Max) with NoData preservation
- Descriptive statistics (N, min, max, mean, median, mode, SD, variance, Q1, Q3, IQR, P5, P10, P90, P95)
- Comparison statistics (ME, MAE, RMSE, R2, Pearson r, Spearman rho)
- Histogram calculation + export to CSV, PNG (matplotlib), and Excel (.xlsx with embedded chart, pure OOXML)
"""
import csv
import math
import zipfile
import numpy as np


FILTER_MEAN = "Mean"
FILTER_MEDIAN = "Median"
FILTER_GAUSSIAN = "Gaussian"
FILTER_SD = "SD"
FILTER_MIN = "Min"
FILTER_MAX = "Max"

FILTER_TYPES = [
    FILTER_MEAN,
    FILTER_MEDIAN,
    FILTER_GAUSSIAN,
    FILTER_SD,
    FILTER_MIN,
    FILTER_MAX,
]


def window_meters_to_pixels(window_m: float, pixel_size_m: float) -> int:
    """Converts window size in meters to an odd integer >= 3 pixels."""
    if pixel_size_m <= 0:
        return 3
    n = int(round(window_m / pixel_size_m))
    if n < 3:
        n = 3
    if n % 2 == 0:
        n += 1
    return n


def apply_focal_filter_array(arr: np.ndarray, stat: str, window_px: int) -> np.ndarray:
    """
    Applies a moving-window focal filter to a 2D float64 array where NaN represents NoData.
    Preserves NoData mask strictly (NoData pixels remain NaN).
    """
    data = np.asarray(arr, dtype=np.float64)
    if window_px < 3:
        window_px = 3
    if window_px % 2 == 0:
        window_px += 1

    valid_mask = np.isfinite(data)
    if not np.any(valid_mask):
        return data.copy()

    pad = window_px // 2
    padded = np.pad(data, pad_width=pad, mode="constant", constant_values=np.nan)
    h, w = data.shape

    # Sliding window view (NumPy >= 1.20, standard in ArcGIS Pro)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (window_px, window_px))
    flat = windows.reshape(h, w, window_px * window_px)

    if stat == FILTER_MEAN:
        with np.errstate(all="ignore"):
            out = np.nanmean(flat, axis=2)
    elif stat == FILTER_MEDIAN:
        with np.errstate(all="ignore"):
            out = np.nanmedian(flat, axis=2)
    elif stat == FILTER_SD:
        with np.errstate(all="ignore"):
            out = np.nanstd(flat, axis=2, ddof=0)
    elif stat == FILTER_MIN:
        with np.errstate(all="ignore"):
            out = np.nanmin(flat, axis=2)
    elif stat == FILTER_MAX:
        with np.errstate(all="ignore"):
            out = np.nanmax(flat, axis=2)
    elif stat == FILTER_GAUSSIAN:
        sigma = max(0.5, window_px / 4.0)
        ax = np.arange(-pad, pad + 1, dtype=np.float64)
        xx, yy = np.meshgrid(ax, ax)
        kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2)).ravel()
        w_valid = np.isfinite(flat)
        w_sum = np.sum(w_valid * kernel[None, None, :], axis=2)
        val_sum = np.sum(np.where(w_valid, flat, 0.0) * kernel[None, None, :], axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(w_sum > 0, val_sum / w_sum, np.nan)
    else:
        raise ValueError(f"Unsupported focal filter statistic: {stat}")

    out = np.where(valid_mask, out, np.nan)
    return out


def compute_all_ri_units(length_m: float, area_m2: float) -> dict:
    """Computes Relief Index in all 5 standard units."""
    if area_m2 <= 0:
        return {
            "RI_m_m2": 0.0,
            "RI_m_ar": 0.0,
            "RI_m_ha": 0.0,
            "RI_m_km2": 0.0,
            "RI_km_km2": 0.0,
        }
    return {
        "RI_m_m2": round(length_m / area_m2, 8),
        "RI_m_ar": round(length_m / (area_m2 / 100.0), 6),
        "RI_m_ha": round(length_m / (area_m2 / 10_000.0), 6),
        "RI_m_km2": round(length_m / (area_m2 / 1_000_000.0), 4),
        "RI_km_km2": round((length_m / 1000.0) / (area_m2 / 1_000_000.0), 6),
    }


def compute_descriptive_stats(values) -> dict:
    """Computes descriptive statistics for a 1D iterable/array of finite floats."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"N": 0}

    q1, med, q3 = np.percentile(arr, [25.0, 50.0, 75.0])
    p5, p10, p90, p95 = np.percentile(arr, [5.0, 10.0, 90.0, 95.0])

    # Mode (rounded to 4 decimal places for continuous RI data)
    rounded = np.round(arr, 4)
    uniq, counts = np.unique(rounded, return_counts=True)
    mode_val = float(uniq[int(np.argmax(counts))])

    return {
        "N": n,
        "Min": float(np.min(arr)),
        "Max": float(np.max(arr)),
        "Mean": float(np.mean(arr)),
        "Median": float(med),
        "Mode": mode_val,
        "SD": float(np.std(arr, ddof=0)),
        "Variance": float(np.var(arr, ddof=0)),
        "Q1": float(q1),
        "Q3": float(q3),
        "IQR": float(q3 - q1),
        "P5": float(p5),
        "P10": float(p10),
        "P90": float(p90),
        "P95": float(p95),
    }


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average-tie ranking without requiring scipy."""
    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    ranks = np.empty(a.size, dtype=np.float64)
    i = 0
    n = a.size
    while i < n:
        j = i
        while j + 1 < n and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def compute_comparison_stats(ref_values, test_values) -> dict:
    """Computes ME, MAE, RMSE, R2, Pearson r, and Spearman rho between paired arrays."""
    ref = np.asarray(ref_values, dtype=np.float64)
    tst = np.asarray(test_values, dtype=np.float64)
    mask = np.isfinite(ref) & np.isfinite(tst)
    ref = ref[mask]
    tst = tst[mask]
    n = int(ref.size)
    if n == 0:
        return {"N": 0}

    diff = tst - ref
    me = float(np.mean(diff))
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))

    ss_res = float(np.sum((ref - tst) ** 2))
    ss_tot = float(np.sum((ref - np.mean(ref)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 1.0

    if n > 1 and np.std(ref) > 0 and np.std(tst) > 0:
        pearson_r = float(np.corrcoef(ref, tst)[0, 1])
        r_ref = _rankdata(ref)
        r_tst = _rankdata(tst)
        spearman_rho = float(np.corrcoef(r_ref, r_tst)[0, 1])
    else:
        pearson_r = float("nan")
        spearman_rho = float("nan")

    return {
        "N": n,
        "ME": me,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Pearson_r": pearson_r,
        "Spearman_rho": spearman_rho,
    }


def export_stats_csv(filepath: str, desc_stats: dict, comp_stats: dict = None):
    """Exports descriptive and optional comparison statistics to UTF-8 BOM CSV (semicolon-delimited for Excel)."""
    with open(filepath, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh, delimiter=";")
        writer.writerow(["Section", "Metric", "Value"])
        for k, v in (desc_stats or {}).items():
            writer.writerow(["Descriptive", k, f"{v:.6f}" if isinstance(v, float) else v])
        if comp_stats:
            for k, v in comp_stats.items():
                writer.writerow(["Comparison", k, f"{v:.6f}" if isinstance(v, float) else v])


def compute_histogram_data(values, num_bins: int = 20, title: str = "Relief Index Histogram") -> dict:
    """Computes histogram bins, counts, percentages, and summary stats."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("No valid (non-NoData) values available for histogram.")

    num_bins = max(2, min(100, int(num_bins)))
    counts, edges = np.histogram(arr, bins=num_bins)
    total = int(arr.size)
    pcts = (counts / total) * 100.0
    cum_pcts = np.cumsum(pcts)
    labels = [f"{edges[i]:.4f} – {edges[i + 1]:.4f}" for i in range(len(counts))]

    return {
        "title": title,
        "N": total,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "sd": float(np.std(arr, ddof=0)),
        "edges": edges.tolist(),
        "counts": counts.tolist(),
        "pcts": pcts.tolist(),
        "cum_pcts": cum_pcts.tolist(),
        "labels": labels,
    }


def _xml_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def export_histogram_csv(filepath: str, hist_data: dict):
    with open(filepath, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh, delimiter=";")
        writer.writerow(["Bin", "From", "To", "Count", "Share_%", "Cumulative_%"])
        for i, cnt in enumerate(hist_data["counts"]):
            writer.writerow([
                i + 1,
                f"{hist_data['edges'][i]:.6f}",
                f"{hist_data['edges'][i + 1]:.6f}",
                cnt,
                f"{hist_data['pcts'][i]:.4f}",
                f"{hist_data['cum_pcts'][i]:.4f}",
            ])


def export_histogram_xlsx(filepath: str, hist_data: dict):
    """Exports histogram summary, bin table, and embedded bar chart to Excel (.xlsx) using pure OOXML."""
    def _str_cell(ref, text):
        return f'<c r="{ref}" t="inlineStr"><is><t>{_xml_escape(text)}</t></is></c>'

    def _num_cell(ref, val):
        return f'<c r="{ref}"><v>{val}</v></c>'

    rows_xml = [f'<row r="1">{_str_cell("A1", hist_data["title"])}</row>']
    summary = [
        ("N (pixels)", hist_data["N"]),
        ("Min", round(hist_data["min"], 6)),
        ("Max", round(hist_data["max"], 6)),
        ("Mean", round(hist_data["mean"], 6)),
        ("Median", round(hist_data["median"], 6)),
        ("SD", round(hist_data["sd"], 6)),
    ]
    for idx, (lbl, val) in enumerate(summary, start=3):
        rows_xml.append(f'<row r="{idx}">{_str_cell(f"A{idx}", lbl)}{_num_cell(f"B{idx}", val)}</row>')

    start_row = 10
    headers = ["Bin", "Range", "From", "To", "Count", "Share (%)", "Cumulative (%)"]
    cols = ["A", "B", "C", "D", "E", "F", "G"]
    hdr_cells = "".join(_str_cell(f"{c}{start_row}", h) for c, h in zip(cols, headers))
    rows_xml.append(f'<row r="{start_row}">{hdr_cells}</row>')

    n_bins = len(hist_data["counts"])
    for i in range(n_bins):
        r = start_row + 1 + i
        cells = (
            _num_cell(f"A{r}", i + 1)
            + _str_cell(f"B{r}", hist_data["labels"][i])
            + _num_cell(f"C{r}", round(hist_data["edges"][i], 6))
            + _num_cell(f"D{r}", round(hist_data["edges"][i + 1], 6))
            + _num_cell(f"E{r}", hist_data["counts"][i])
            + _num_cell(f"F{r}", round(hist_data["pcts"][i], 4))
            + _num_cell(f"G{r}", round(hist_data["cum_pcts"][i], 4))
        )
        rows_xml.append(f'<row r="{r}">{cells}</row>')

    end_row = start_row + n_bins
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheetData>{"".join(rows_xml)}</sheetData>'
        '<drawing r:id="rId1"/>'
        '</worksheet>'
    )

    cat_pts = "".join(
        f'<c:pt idx="{i}"><c:v>{_xml_escape(hist_data["labels"][i])}</c:v></c:pt>'
        for i in range(n_bins)
    )
    val_pts = "".join(
        f'<c:pt idx="{i}"><c:v>{hist_data["counts"][i]}</c:v></c:pt>'
        for i in range(n_bins)
    )
    chart_title = _xml_escape(hist_data["title"])
    chart_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<c:chart>'
        f'<c:title><c:tx><c:rich><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>{chart_title}</a:t></a:r></a:p></c:rich></c:tx><c:overlay val="0"/></c:title>'
        '<c:plotArea><c:layout/>'
        '<c:barChart><c:barDir val="col"/><c:grouping val="clustered"/><c:gapWidth val="20"/>'
        '<c:ser><c:idx val="0"/><c:order val="0"/>'
        f'<c:cat><c:strRef><c:f>Histogram!$B${start_row + 1}:$B${end_row}</c:f><c:strCache><c:ptCount val="{n_bins}"/>{cat_pts}</c:strCache></c:strRef></c:cat>'
        f'<c:val><c:numRef><c:f>Histogram!$E${start_row + 1}:$E${end_row}</c:f><c:numCache><c:ptCount val="{n_bins}"/>{val_pts}</c:numCache></c:numRef></c:val>'
        '</c:ser><c:axId val="1"/><c:axId val="2"/></c:barChart>'
        '<c:catAx><c:axId val="1"/><c:scaling><c:orientation val="minMax"/></c:scaling><c:delete val="0"/><c:axPos val="b"/><c:crossAx val="2"/></c:catAx>'
        '<c:valAx><c:axId val="2"/><c:scaling><c:orientation val="minMax"/></c:scaling><c:delete val="0"/><c:axPos val="l"/><c:crossAx val="1"/></c:valAx>'
        '</c:plotArea><c:legend><c:legendPos val="b"/><c:overlay val="0"/></c:legend>'
        '</c:chart></c:chartSpace>'
    )

    drawing_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<xdr:wsDr xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<xdr:twoCellAnchor>'
        '<xdr:from><xdr:col>8</xdr:col><xdr:colOff>0</xdr:colOff><xdr:row>1</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:from>'
        '<xdr:to><xdr:col>18</xdr:col><xdr:colOff>0</xdr:colOff><xdr:row>24</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:to>'
        '<xdr:graphicFrame macro=""><xdr:nvGraphicFramePr><xdr:cNvPr id="2" name="Histogram"/><xdr:cNvGraphicFramePr/></xdr:nvGraphicFramePr>'
        '<xdr:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/></xdr:xfrm>'
        '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        '<c:chart xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" r:id="rId1"/>'
        '</a:graphicData></a:graphic></xdr:graphicFrame><xdr:clientData/></xdr:twoCellAnchor></xdr:wsDr>'
    )

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/drawings/drawing1.xml" ContentType="application/vnd.openxmlformats-officedocument.drawing+xml"/>'
        '<Override PartName="/xl/charts/chart1.xml" ContentType="application/vnd.openxmlformats-officedocument.drawingml.chart+xml"/>'
        '</Types>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Histogram" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    workbook_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '</Relationships>'
    )
    sheet_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/drawing" Target="../drawings/drawing1.xml"/>'
        '</Relationships>'
    )
    drawing_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart" Target="../charts/chart1.xml"/>'
        '</Relationships>'
    )

    with zipfile.ZipFile(filepath, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types.encode("utf-8"))
        zf.writestr("_rels/.rels", root_rels.encode("utf-8"))
        zf.writestr("xl/workbook.xml", workbook_xml.encode("utf-8"))
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels.encode("utf-8"))
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml.encode("utf-8"))
        zf.writestr("xl/worksheets/_rels/sheet1.xml.rels", sheet_rels.encode("utf-8"))
        zf.writestr("xl/drawings/drawing1.xml", drawing_xml.encode("utf-8"))
        zf.writestr("xl/drawings/_rels/drawing1.xml.rels", drawing_rels.encode("utf-8"))
        zf.writestr("xl/charts/chart1.xml", chart_xml.encode("utf-8"))


def export_histogram_png(filepath: str, hist_data: dict):
    """Exports histogram chart to PNG using matplotlib (included in ArcGIS Pro)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    edges = np.asarray(hist_data["edges"], dtype=np.float64)
    counts = np.asarray(hist_data["counts"], dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = (edges[1:] - edges[:-1]) * 0.92

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.bar(centers, counts, width=widths, color="#2B6CB0", edgecolor="#1E3A5F", alpha=0.88)
    ax.axvline(hist_data["mean"], color="#E53E3E", linestyle="--", linewidth=1.6, label=f"Mean = {hist_data['mean']:.4f}")
    ax.axvline(hist_data["median"], color="#38A169", linestyle="--", linewidth=1.6, label=f"Median = {hist_data['median']:.4f}")
    ax.set_title(hist_data["title"], fontsize=12, fontweight="bold")
    ax.set_xlabel("Value")
    ax.set_ylabel("Count (pixels)")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(filepath, dpi=150)
    plt.close(fig)
