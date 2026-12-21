#!/usr/bin/env python3
"""Stream processed traces from locked DANDI:000289 sessions. No movies."""
import json, os, sys
from pathlib import Path
import numpy as np
import remfile, h5py

HERE = Path(__file__).resolve().parents[1]
MANIFEST = HERE / "dandi000289_manifest.json"
OUT = HERE / "data"
OUT.mkdir(exist_ok=True)

SESSIONS = [
    "sub-1/sub-1_ses-20201019T000000_behavior+ophys.nwb",
    "sub-2/sub-2_ses-20201020T000000_behavior+ophys.nwb",
    "sub-3/sub-3_ses-20201020T000000_behavior+ophys.nwb",
    "sub-5/sub-5_ses-20201110T000000_behavior+ophys.nwb",
    "sub-6/sub-6_ses-20201111T000000_behavior+ophys.nwb",
]

def dec(v):
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.ndarray) and v.dtype == object:
        return np.array([dec(x) for x in v], dtype=object)
    return v

def extract_one(rec):
    url = rec["s3"]
    path = rec["path"]
    print(f"streaming {path} ({rec['size']/1e9:.3f} GB archive file, traces only)", flush=True)
    f = h5py.File(remfile.File(url), "r")
    fluor = f["processing/ophys/Fluorescence/RoiResponseSeries/data"][:]
    fts = f["processing/ophys/Fluorescence/RoiResponseSeries/timestamps"][:]
    cue = f["processing/behavior/Position/SpatialSeries/data"][:]
    cts = f["processing/behavior/Position/SpatialSeries/timestamps"][:]
    masks = f["processing/ophys/ImageSegmentation/PlaneSegmentation/image_mask"][:]
    roi_ids = f["processing/ophys/ImageSegmentation/PlaneSegmentation/id"][:]
    trials = f["intervals/trials"]
    cue_contrast = trials["cue_contrast"][:]
    t_start = trials["start_time"][:]
    t_stop = trials["stop_time"][:]
    trial_id = trials["id"][:]
    contrast_desc = dec(trials["cue_contrast"].attrs.get("description", b""))
    meta = dict(
        path=path,
        asset_id=rec.get("asset_id", ""),
        sha256=rec.get("sha256", ""),
        s3=url,
        archive_size=int(rec["size"]),
        session_description=str(dec(f["session_description"][()])),
        identifier=str(dec(f["identifier"][()])),
        session_start_time=str(dec(f["session_start_time"][()])),
        subject_id=str(dec(f["general/subject/subject_id"][()])),
        sex=str(dec(f["general/subject/sex"][()])),
        genotype=str(dec(f["general/subject/genotype"][()])),
        indicator=str(dec(f["general/optophysiology/imaging_plane/indicator"][()])),
        location=str(dec(f["general/optophysiology/imaging_plane/location"][()])),
        imaging_rate_attr=float(f["general/optophysiology/imaging_plane/imaging_rate"][()]),
        reference_frame=str(dec(f["processing/behavior/Position/SpatialSeries/reference_frame"][()])),
        fluorescence_description=str(dec(f["processing/ophys/Fluorescence/RoiResponseSeries"].attrs.get("description", b""))),
        contrast_description=str(contrast_desc),
        n_frames=int(fluor.shape[0]),
        n_rois=int(fluor.shape[1]),
        dt_median=float(np.median(np.diff(fts))),
        t_span=float(fts[-1] - fts[0]),
    )
    f.close()
    # ROI centroids
    cents = np.full((masks.shape[0], 2), np.nan)
    npix = np.zeros(masks.shape[0], dtype=int)
    for i, m in enumerate(masks):
        ys, xs = np.where(m > 0)
        npix[i] = len(xs)
        if len(xs):
            cents[i, 0] = xs.mean()
            cents[i, 1] = ys.mean()
    out = OUT / (path.replace("/", "__") + ".npz")
    np.savez_compressed(
        out,
        fluorescence=fluor.astype(np.float64),
        fluor_timestamps=fts.astype(np.float64),
        cue=cue.astype(np.float64),
        cue_timestamps=cts.astype(np.float64),
        roi_centroids=cents,
        roi_npix=npix,
        roi_ids=roi_ids,
        cue_contrast=cue_contrast.astype(np.float64),
        trial_start=t_start.astype(np.float64),
        trial_stop=t_stop.astype(np.float64),
        trial_id=trial_id,
        meta=json.dumps(meta),
    )
    print(f"  wrote {out} fluor={fluor.shape} dt={meta['dt_median']:.4f} contrast={cue_contrast}", flush=True)
    return meta

def main():
    man = {r["path"]: r for r in json.loads(MANIFEST.read_text())}
    metas = []
    for p in SESSIONS:
        if p not in man:
            raise SystemExit(f"missing from manifest: {p}")
        metas.append(extract_one(man[p]))
    (OUT / "sessions_meta.json").write_text(json.dumps(metas, indent=1))
    print("done", len(metas), "sessions")

if __name__ == "__main__":
    main()
