"""Stage `fit`: Anny body per selected person from the tracks (+ SAM 3D Body when present)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from frolic.config import FrolicConfig
from frolic.fit.anny_model import make_body
from frolic.fit.fitter import FitInputs, PersonFitter
from frolic.io.tracks import Tracks
from frolic.io.workdir import WorkDir
from frolic.log import get_logger
from frolic.skeleton import J

log = get_logger(__name__)


def pick_device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        log.warning("CUDA not available, fitting on the CPU")
        return torch.device("cpu")
    return torch.device(name)


def load_sam_inputs(mhr_dir: Path, pid: str, n_frames: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    f = mhr_dir / f"{pid}.npz"
    if not f.exists():
        return None, None
    z = np.load(f)
    kp = np.asarray(z["kp"], np.float32)
    if "have" in z.files:
        kp = kp.copy()
        kp[~np.asarray(z["have"], bool)] = np.nan
    if len(kp) < n_frames:
        kp = np.concatenate([kp, np.full((n_frames - len(kp), *kp.shape[1:]), np.nan, np.float32)])
    vf = mhr_dir / f"{pid}_verts.npy"
    verts = np.load(vf, mmap_mode="r") if vf.exists() else None
    return kp[:n_frames], verts


def contact_frames(X: np.ndarray, all_tracks: Tracks | None, pid: str, dist_m: float) -> np.ndarray | None:
    """(N,) True where any joint of X is within dist_m of another tracked person's wrist (same frame grid only)."""
    if dist_m <= 0 or all_tracks is None or all_tracks.n_frames != len(X):
        return None
    wr = [J["wrist_l"], J["wrist_r"]]
    out = np.zeros(len(X), bool)
    for k, other in enumerate(all_tracks.ids):
        if other == pid:
            continue
        W = all_tracks.xyz[k][:, wr]
        with np.errstate(all="ignore"):
            d = np.linalg.norm(X[:, :, None, :] - W[:, None, :, :], axis=-1).reshape(len(X), -1)
        out |= np.nan_to_num(np.nanmin(np.where(np.isfinite(d), d, np.inf), axis=1), nan=np.inf) < dist_m
    log.info("fit: %s within %.2f m of another person's wrist in %d frames", pid, dist_m, int(out.sum()))
    return out


def run(cfg: FrolicConfig, work: WorkDir) -> dict[str, Any]:
    tracks = Tracks.load(work.fit_input_tracks)
    full = work.stage_dir("track") / "tracks.npz"
    all_tracks = Tracks.load(full) if cfg.fit.contact_m > 0 and full.exists() else None
    out_dir = work.stage_dir("fit")
    dev = pick_device(cfg.fit.device)
    fps = cfg.fit_fps
    body = make_body(cfg.fit.backend, dev, cfg.fit.anny_cache, cfg.fit.dense_n, cfg.fit.segments)
    np.save(out_dir / "faces.npy", np.asarray(body.faces, np.int32))
    fitter = PersonFitter(body, cfg.fit, fps)
    mhr_dir = work.stage_dir("sam3d") / "mhr"
    cuts = [int(c) for c in tracks.meta.get("cuts", [])]
    info: dict[str, Any] = {"people": {}}
    for stale in out_dir.glob("*.npz"):  # fits of an earlier selection would otherwise be exported with these tracks
        if stale.stem not in tracks.ids:
            log.info("fit: removing %s from an earlier selection", stale.name)
            stale.unlink()
            (out_dir / f"{stale.stem}_verts.npy").unlink(missing_ok=True)
    for k, pid in enumerate(tracks.ids):
        sam_kp, sam_verts = load_sam_inputs(mhr_dir, pid, tracks.n_frames) if cfg.sam3d.enabled else (None, None)
        ff = mhr_dir / "faces.npy"
        sam_faces = np.load(ff) if sam_verts is not None and ff.exists() else None
        inp = FitInputs(
            tracks.xyz[k], tracks.single_view[k], tracks.observed[k], sam_kp, sam_verts, cuts, cfg.people.get(pid),
            contact=contact_frames(tracks.xyz[k], all_tracks, pid, cfg.fit.contact_m),
            sam_faces=sam_faces,
        )
        res = fitter.fit(inp, pid)
        if res is None:
            info["people"][pid] = {"skipped": "too few frames"}
            continue
        res.frame0 = tracks.frame0
        verts = fitter.vertices(res) if cfg.fit.write_vertices else None
        res.save(out_dir / f"{pid}.npz", verts)
        info["people"][pid] = {
            "stature_m": round(res.stature, 3),
            "frames": int(res.have.sum()),
            **{k_: v for k_, v in res.diagnostics.items() if isinstance(v, (int, float)) or v is None},
        }
    with open(out_dir / "fit.json", "w") as fh:
        json.dump(info, fh, indent=1)
    return info
