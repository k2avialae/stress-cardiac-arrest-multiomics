#!/usr/bin/env python3
"""
Stage 0: Data Ingestion & Programmatic Inspection
Downloads all public GEO datasets (GSE116250, GSE29540, GSE263648, GSE92696),
extracts GSE263648_RAW.tar, and inspects headers, sample metadata, dimensions,
value distributions, and extracted filenames prior to downstream parsing.
"""

import gzip
import json
import os
import tarfile
import urllib.request
from pathlib import Path

import GEOparse
import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
GSE263648_DIR = RAW_DIR / "GSE263648"
RAW_DIR.mkdir(parents=True, exist_ok=True)
GSE263648_DIR.mkdir(parents=True, exist_ok=True)


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    """Download a file via streaming HTTP with progress logging."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] Already exists: {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest

    print(f"[DOWNLOAD] {url} -> {dest}")
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        with open(tmp_dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
        print(f"[DONE] {dest.name}: {downloaded / 1e6:.2f} MB (header total={total / 1e6:.2f} MB)")
    tmp_dest.rename(dest)
    return dest


def inspect_gse_metadata(gse_id: str, gse) -> dict:
    """Inspect GEOparse GSE object metadata without assuming key formats."""
    gse_info = {
        "gse_id": gse_id,
        "n_samples": len(gse.gsms),
        "gpls": {},
        "sample_metadata_preview": [],
        "characteristic_keys": {},
    }
    for gpl_name, gpl in gse.gpls.items():
        gse_info["gpls"][gpl_name] = {
            "title": gpl.metadata.get("title", []),
            "table_shape": list(gpl.table.shape) if gpl.table is not None else None,
            "table_columns": list(gpl.table.columns) if gpl.table is not None else [],
            "head_rows": gpl.table.head(3).astype(str).to_dict(orient="records") if gpl.table is not None else [],
        }

    char_value_counts = {}
    for idx, (gsm_name, gsm) in enumerate(gse.gsms.items()):
        meta = gsm.metadata
        chars = meta.get("characteristics_ch1", [])
        for c in chars:
            if ":" in c:
                k, v = c.split(":", 1)
                k, v = k.strip(), v.strip()
            else:
                k, v = "_raw", c.strip()
            char_value_counts.setdefault(k, {})
            char_value_counts[k][v] = char_value_counts[k].get(v, 0) + 1

        if idx < 10:
            gse_info["sample_metadata_preview"].append({
                "gsm": gsm_name,
                "title": meta.get("title", []),
                "source_name_ch1": meta.get("source_name_ch1", []),
                "characteristics_ch1": chars,
                "supplementary_file": meta.get("supplementary_file", []),
                "table_shape": list(gsm.table.shape) if gsm.table is not None else None,
                "table_columns": list(gsm.table.columns) if gsm.table is not None else [],
            })

    # Also summarize sample value distribution from pivoted expression if tables exist
    first_gsm = next(iter(gse.gsms.values()))
    if first_gsm.table is not None and not first_gsm.table.empty and "VALUE" in first_gsm.table.columns:
        try:
            piv = gse.pivot_samples("VALUE")
            vals = piv.apply(pd.to_numeric, errors="coerce").values.flatten()
            vals_clean = vals[~np.isnan(vals)]
            gse_info["pivot_shape"] = list(piv.shape)
            gse_info["value_stats"] = {
                "min": float(np.min(vals_clean)) if len(vals_clean) else None,
                "p25": float(np.percentile(vals_clean, 25)) if len(vals_clean) else None,
                "median": float(np.median(vals_clean)) if len(vals_clean) else None,
                "p75": float(np.percentile(vals_clean, 75)) if len(vals_clean) else None,
                "max": float(np.max(vals_clean)) if len(vals_clean) else None,
                "n_nan": int(np.isnan(vals).sum()),
            }
        except Exception as e:
            gse_info["pivot_error"] = str(e)

    # Cap unique values displayed per key to keep JSON readable
    gse_info["characteristic_keys"] = {
        k: (v if len(v) <= 25 else {"_n_unique": len(v), "_sample_values": list(v.items())[:10]})
        for k, v in char_value_counts.items()
    }
    return gse_info


def main():
    report = {}

    # 1. GSE116250 (Human LV Bulk RNA-seq RPKM)
    print("\n" + "=" * 70)
    print("1. GSE116250 (Human Left Ventricle Bulk RNA-seq RPKM)")
    print("=" * 70)
    gse116250_url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE116nnn/GSE116250/suppl/GSE116250_rpkm.txt.gz"
    gse116250_path = download_file(gse116250_url, RAW_DIR / "GSE116250_rpkm.txt.gz")
    with gzip.open(gse116250_path, "rt") as f:
        header_lines = [f.readline().strip() for _ in range(5)]
    df_116250 = pd.read_csv(gse116250_path, sep="\t")
    num_cols = df_116250.select_dtypes(include=[np.number]).columns.tolist()
    vals = df_116250[num_cols].values.flatten()
    vals_clean = vals[~np.isnan(vals)]
    report["GSE116250"] = {
        "file_size_bytes": gse116250_path.stat().st_size,
        "shape": list(df_116250.shape),
        "columns": list(df_116250.columns),
        "n_numeric_cols": len(num_cols),
        "non_numeric_cols": [c for c in df_116250.columns if c not in num_cols],
        "head_first_5_cols": df_116250.iloc[:5, :6].astype(str).to_dict(orient="records"),
        "value_stats": {
            "min": float(np.min(vals_clean)),
            "median": float(np.median(vals_clean)),
            "p95": float(np.percentile(vals_clean, 95)),
            "max": float(np.max(vals_clean)),
            "n_nan": int(np.isnan(vals).sum()),
        },
    }
    print(f"GSE116250 shape: {df_116250.shape}")
    print(f"Non-numeric columns: {report['GSE116250']['non_numeric_cols']}")
    print(f"First 10 columns: {list(df_116250.columns)[:10]}")
    print(f"Value stats: {report['GSE116250']['value_stats']}")

    # Also fetch GSE116250 SOFT metadata (no expression tables needed, silent) to inspect clinical covariates
    try:
        gse116250_geo = GEOparse.get_GEO("GSE116250", destdir=str(RAW_DIR), silent=True)
        report["GSE116250_metadata"] = inspect_gse_metadata("GSE116250", gse116250_geo)
        print(f"GSE116250 GEO metadata: {len(gse116250_geo.gsms)} samples")
        print(f"GSE116250 characteristic keys: {list(report['GSE116250_metadata']['characteristic_keys'].keys())}")
    except Exception as e:
        print(f"[WARN] Could not fetch GSE116250 GEO metadata: {e}")
        report["GSE116250_metadata_error"] = str(e)

    # 2. GSE29540 (Human Peripheral Blood Post-Cardiac Arrest Microarray)
    print("\n" + "=" * 70)
    print("2. GSE29540 (Human Peripheral Blood Post-Cardiac Arrest Microarray)")
    print("=" * 70)
    gse29540 = GEOparse.get_GEO("GSE29540", destdir=str(RAW_DIR), silent=True)
    report["GSE29540"] = inspect_gse_metadata("GSE29540", gse29540)
    soft_29540 = RAW_DIR / "GSE29540_family.soft.gz"
    report["GSE29540"]["file_size_bytes"] = soft_29540.stat().st_size if soft_29540.exists() else None
    print(f"GSE29540 samples: {report['GSE29540']['n_samples']}, pivot: {report['GSE29540'].get('pivot_shape')}")
    print(f"GSE29540 GPLs: {list(report['GSE29540']['gpls'].keys())}")
    print(f"GSE29540 characteristic keys: {report['GSE29540']['characteristic_keys']}")
    print(f"GSE29540 value stats: {report['GSE29540'].get('value_stats')}")

    # 3. GSE263648 (Mouse LV Chronic Stress snRNA-seq)
    print("\n" + "=" * 70)
    print("3. GSE263648 (Mouse Left Ventricle Chronic Stress snRNA-seq)")
    print("=" * 70)
    gse263648_url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE263nnn/GSE263648/suppl/GSE263648_RAW.tar"
    tar_path = download_file(gse263648_url, RAW_DIR / "GSE263648_RAW.tar")
    extracted_existing = list(GSE263648_DIR.iterdir())
    if not extracted_existing:
        print(f"[EXTRACT] Extracting {tar_path.name} -> {GSE263648_DIR}")
        with tarfile.open(tar_path, "r") as tar:
            tar.extractall(path=GSE263648_DIR, filter="data")
    else:
        print(f"[SKIP] Already extracted ({len(extracted_existing)} entries in {GSE263648_DIR})")

    extracted_files = sorted(
        [
            {"name": p.name, "size_bytes": p.stat().st_size}
            for p in GSE263648_DIR.rglob("*")
            if p.is_file()
        ],
        key=lambda x: x["name"],
    )
    report["GSE263648"] = {
        "tar_size_bytes": tar_path.stat().st_size,
        "n_extracted_files": len(extracted_files),
        "extracted_files": extracted_files,
    }
    print(f"GSE263648_RAW.tar size: {tar_path.stat().st_size / 1e6:.2f} MB")
    print(f"Extracted {len(extracted_files)} files:")
    for ef in extracted_files:
        print(f"  - {ef['name']} ({ef['size_bytes'] / 1e6:.2f} MB)")

    try:
        gse263648_geo = GEOparse.get_GEO("GSE263648", destdir=str(RAW_DIR), silent=True)
        report["GSE263648_metadata"] = inspect_gse_metadata("GSE263648", gse263648_geo)
        # Store all 8 sample titles and characteristics explicitly
        report["GSE263648_all_samples"] = [
            {
                "gsm": gsm_name,
                "title": gsm.metadata.get("title", []),
                "source_name_ch1": gsm.metadata.get("source_name_ch1", []),
                "characteristics_ch1": gsm.metadata.get("characteristics_ch1", []),
                "supplementary_file": gsm.metadata.get("supplementary_file", []),
            }
            for gsm_name, gsm in gse263648_geo.gsms.items()
        ]
        print(f"GSE263648 GEO samples ({len(gse263648_geo.gsms)}):")
        for s in report["GSE263648_all_samples"]:
            print(f"  {s['gsm']}: title={s['title']} | chars={s['characteristics_ch1']}")
    except Exception as e:
        print(f"[WARN] Could not fetch GSE263648 GEO metadata: {e}")
        report["GSE263648_metadata_error"] = str(e)

    # 4. GSE92696 (Optional External Validation Post-Cardiac Arrest Microarray)
    print("\n" + "=" * 70)
    print("4. GSE92696 (Optional External Validation Post-Cardiac Arrest Microarray)")
    print("=" * 70)
    try:
        gse92696 = GEOparse.get_GEO("GSE92696", destdir=str(RAW_DIR), silent=True)
        report["GSE92696"] = inspect_gse_metadata("GSE92696", gse92696)
        soft_92696 = RAW_DIR / "GSE92696_family.soft.gz"
        report["GSE92696"]["file_size_bytes"] = soft_92696.stat().st_size if soft_92696.exists() else None
        print(f"GSE92696 samples: {report['GSE92696']['n_samples']}, pivot: {report['GSE92696'].get('pivot_shape')}")
        print(f"GSE92696 GPLs: {list(report['GSE92696']['gpls'].keys())}")
        print(f"GSE92696 characteristic keys: {report['GSE92696']['characteristic_keys']}")
        print(f"GSE92696 value stats: {report['GSE92696'].get('value_stats')}")
    except Exception as e:
        print(f"[WARN] GSE92696 unavailable: {e}")
        report["GSE92696"] = {"error": str(e)}

    out_json = RAW_DIR / "stage0_inspection.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[SUCCESS] Saved full Stage 0 inspection report to {out_json}")


if __name__ == "__main__":
    main()
