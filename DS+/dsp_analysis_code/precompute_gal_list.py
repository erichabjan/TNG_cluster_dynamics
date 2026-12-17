#!/usr/bin/env python3
"""
Precompute the DS+ galaxy lists of one simulation's clusters using a
probabilistic g-band cut: P(M_g <= -18 | M*).

Run: cl_dyn env, precompute_gal_list.slurm (one array task per simulation).
"""
import os
import argparse
import multiprocessing as mp

import h5py
import numpy as np
from sklearn.isotonic import IsotonicRegression

OUT_ROOT = "/projects/mccleary_group/habjan.e/TNG/Data/dsp_sidm_exp/"

TNG_SIMS = ("TNG300-1", "TNG300-2", "TNG300-3")
BAHAMAS_SIMS = ("CDMb", "SIDM0.1b", "SIDM0.3b", "SIDM1b", "vdSIDMb")
CLUSTER_IDS = {**{s: range(0, 100) for s in TNG_SIMS},
               **{s: range(1, 101) for s in BAHAMAS_SIMS}}


TNG_CATALOG_DIRS = ("/home/habjan.e/TNG/Data/TNG_data",
                    "/projects/mccleary_group/habjan.e/TNG/Data/TNG_data")
TNG_MFOF_TOP100 = {"TNG300-1": "/projects/mccleary_group/habjan.e/TNG/Data/TNG_data/"
                               "TNG300-1_GroupMass_top100.npz"}
TNG_H = 0.6774
TNG_A = 1.0 
TNG_BOX_CKPC_H = 205000.0

BAHAMAS_DATA_ROOT = "/projects/mccleary_group/habjan.e/TNG/Data/"
BAHAMAS_BOX_CMPC_H = 400.0

MAG_CUT_G = -18.0
GALAXY_CUT_SEED = 42
CALIBRATION_HALOS = 100

_MAG_CALIBRATION = None


def _init_worker(mag_calibration):
    global _MAG_CALIBRATION
    _MAG_CALIBRATION = mag_calibration

def _catalog_path(sim, field):
    for d in TNG_CATALOG_DIRS:
        p = os.path.join(d, f"{sim}_{field}.hdf5")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no {sim}_{field}.hdf5 in {TNG_CATALOG_DIRS}")


def _read(sim, field, rows=slice(None)):
    group = "Subhalo" if field.startswith("Subhalo") else "Group"
    with h5py.File(_catalog_path(sim, field), "r") as f:
        return np.asarray(f[group][field][rows])


def tng_fof_rows(sim, cluster_ids):
    grnr = _read(sim, "SubhaloGrNr")
    if np.any(grnr[1:] < grnr[:-1]):
        raise RuntimeError(f"{sim} SubhaloGrNr is not sorted")
    ids = np.asarray(list(cluster_ids))
    starts = np.searchsorted(grnr, ids, side="left")
    stops = np.searchsorted(grnr, ids, side="right")
    return {int(c): (int(a), int(b)) for c, a, b in zip(ids, starts, stops)}


def _tng_mfof(sim, cluster_id):
    """Mfof (GroupMass), 1e10 Msun/h."""
    if sim in TNG_MFOF_TOP100:
        return float(np.load(TNG_MFOF_TOP100[sim])["GroupMass"][cluster_id])
    return float(_read(sim, "GroupMass", cluster_id))


### 'Galaxy' selection

def load_cluster_member_calibration():
    mstar, mag_g = [], []
    for sim in TNG_SIMS:
        stop = tng_fof_rows(sim, [CALIBRATION_HALOS - 1])[CALIBRATION_HALOS - 1][1]
        mstar.append(_read(sim, "SubhaloMassType", slice(0, stop))[:, 4])
        mag_g.append(_read(sim, "SubhaloStellarPhotometrics", slice(0, stop))[:, 4])

    mstar = np.concatenate(mstar).astype(np.float64) * 1e10 / TNG_H
    mag_g = np.concatenate(mag_g).astype(np.float64)
    return mstar, mag_g


def mag_g_proxy_mask(
    mstar_cal,
    mag_g_cal,
    mstar_target,
    mag_cut=-18.0,
    logmass_bins=None,
    min_bin_count=30,
    seed=None,
    return_info=False,
):
    """
    P(mag_g <= mag_cut | Mstar).

    Parameters
    ----------
    mstar_cal : array-like
        Stellar masses in the calibration simulation.
    mag_g_cal : array-like
        Corresponding g-band absolute magnitudes.
    mstar_target : array-like
        Stellar masses in the simulation to which the selection is applied.
    mag_cut : float, default=-18
        Magnitude threshold. Objects with mag_g <= mag_cut pass.
    logmass_bins : array-like, optional
        Bin edges in log10(stellar mass). By default, 0.15-dex bins are used.
    min_bin_count : int, default=30
        Minimum number of calibration objects required in a mass bin.
    seed : int, optional
        Random seed for reproducible masks.
    return_info : bool, default=False
        If True, also return selection probabilities and calibration details.

    Returns
    -------
    mask : ndarray of bool
        Boolean selection mask for `mstar_target`.

    info : dict, optional
        Returned only when `return_info=True`.
    """
    mstar_cal = np.asarray(mstar_cal, dtype=float)
    mag_g_cal = np.asarray(mag_g_cal, dtype=float)
    mstar_target = np.asarray(mstar_target, dtype=float)

    if mstar_cal.shape != mag_g_cal.shape:
        raise ValueError("mstar_cal and mag_g_cal must have the same shape.")

    # Remove invalid calibration entries.
    valid_cal = (
        np.isfinite(mstar_cal)
        & np.isfinite(mag_g_cal)
        & (mstar_cal > 0)
    )

    logm_cal = np.log10(mstar_cal[valid_cal])
    passes_mag_cut = mag_g_cal[valid_cal] <= mag_cut

    if logmass_bins is None:
        lower = np.floor(logm_cal.min() / 0.15) * 0.15
        upper = np.ceil(logm_cal.max() / 0.15) * 0.15 + 0.15
        logmass_bins = np.arange(lower, upper, 0.15)
    else:
        logmass_bins = np.asarray(logmass_bins, dtype=float)

    bin_centers = 0.5 * (logmass_bins[:-1] + logmass_bins[1:])

    n_all, _ = np.histogram(logm_cal, bins=logmass_bins)
    n_pass, _ = np.histogram(logm_cal[passes_mag_cut], bins=logmass_bins)

    raw_completeness = np.divide(
        n_pass,
        n_all,
        out=np.full(n_all.shape, np.nan, dtype=float),
        where=n_all > 0,
    )

    usable = (n_all >= min_bin_count) & np.isfinite(raw_completeness)

    if usable.sum() < 2:
        raise ValueError(
            "Too few populated stellar-mass bins to calibrate the selection."
        )

    calibration_mass = bin_centers[usable]

    # Enforce the physically expected non-decreasing completeness with mass.
    isotonic = IsotonicRegression(
        increasing=True,
        y_min=0.0,
        y_max=1.0,
        out_of_bounds="clip",
    )

    fitted_completeness = isotonic.fit_transform(
        calibration_mass,
        raw_completeness[usable],
        sample_weight=n_all[usable],
    )

    # Calculate selection probabilities for the target simulation.
    target_valid = np.isfinite(mstar_target) & (mstar_target > 0)
    probabilities = np.zeros(mstar_target.shape, dtype=float)

    probabilities[target_valid] = np.interp(
        np.log10(mstar_target[target_valid]),
        calibration_mass,
        fitted_completeness,
        left=0.0,
        right=1.0,
    )

    rng = np.random.default_rng(seed)
    mask = target_valid & (
        rng.random(mstar_target.shape) < probabilities
    )

    if return_info:
        info = {
            "probability": probabilities,
            "bin_centers_log10": bin_centers,
            "n_all": n_all,
            "n_pass": n_pass,
            "raw_completeness": raw_completeness,
            "calibration_logmass": calibration_mass,
            "fitted_completeness": fitted_completeness,
        }
        return mask, info

    return mask


### Load subfind subhalos in physical units

def _wrap(d, box):
    return (d + 0.5 * box) % box - 0.5 * box


def load_tng_fof(sim, cluster_id, rows):
    """FoF subhalos of TNG300 halo"""
    start, stop = rows
    sl = slice(start, stop)
    h, a = TNG_H, TNG_A

    pos = _read(sim, "SubhaloPos", sl).astype(np.float64)                # ckpc/h
    d = _wrap(pos - pos[0], TNG_BOX_CKPC_H)
    return {
        "pos_kpc": d * a / h,
        "vel_kms": _read(sim, "SubhaloVel", sl).astype(np.float64),      # peculiar km/s
        "mstar_msun": _read(sim, "SubhaloMassType", sl)[:, 4].astype(np.float64) * 1e10 / h,
        "attrs": {
            "h": h,
            "a": a,
            "M200_msun": float(_read(sim, "Group_M_Crit200", cluster_id)) * 1e10 / h,
            "R200_kpc": float(_read(sim, "Group_R_Crit200", cluster_id)) * a / h,
            "Mfof_msun": _tng_mfof(sim, cluster_id) * 1e10 / h,
            "center_cmpc_h": pos[0] / 1e3,
            "first_subhalo_id": start,
        },
    }


def load_bahamas_fof(sim, cluster_id):
    """
    FoF subhalos of BAHAMAS cluster
    """
    data = np.load(os.path.join(BAHAMAS_DATA_ROOT, sim, f"GrNm_{cluster_id:03d}.npz"))
    h, a = float(data["h"]), float(data["a"])

    pos = data["sub_pos"].astype(np.float64)                             # cMpc/h
    d = _wrap(pos - pos[0], BAHAMAS_BOX_CMPC_H)
    return {
        "pos_kpc": d * 1e3 * a / h,
        "vel_kms": data["sub_vel"].astype(np.float64),
        "mstar_msun": data["sub_massTotal"][:, 4].astype(np.float64),
        "attrs": {
            "h": h,
            "a": a,
            "M200_msun": float(data["M200"]),
            "R200_kpc": float(data["R200"]) * 1e3 * a / h,
            "Mfof_msun": float(data["Mfof"]),
            "center_cmpc_h": pos[0],
        },
    }


### Multi threading of per cluster jobs 


def gal_list_path(sim, cluster_id):
    return os.path.join(OUT_ROOT, sim, "gal_lists", f"cluster_{cluster_id}.hdf5")


def process_cluster(job):
    sim, cluster_id, rows = job
    if sim in TNG_SIMS:
        fof = load_tng_fof(sim, cluster_id, rows)
    else:
        fof = load_bahamas_fof(sim, cluster_id)

    mstar_cal, mag_g_cal = _MAG_CALIBRATION
    bright, info = mag_g_proxy_mask(
        mstar_cal=mstar_cal,
        mag_g_cal=mag_g_cal,
        mstar_target=fof["mstar_msun"],
        mag_cut=MAG_CUT_G,
        seed=GALAXY_CUT_SEED,
        return_info=True,
    )
    bright[0] = True
    keep = np.flatnonzero(bright)

    # BCG rest frame
    central_vel = fof["vel_kms"][0]
    vel = fof["vel_kms"] - central_vel

    path = gal_list_path(sim, cluster_id)
    tmp = path + ".tmp"
    with h5py.File(tmp, "w") as f:
        f.create_dataset("pos_kpc", data=fof["pos_kpc"][keep])
        f.create_dataset("vel_kms", data=vel[keep])
        f.create_dataset("mstar_msun", data=fof["mstar_msun"][keep])
        f.create_dataset("p_select", data=info["probability"][keep])
        f.create_dataset("fof_row", data=keep.astype(np.int64))

        cal = f.create_group("calibration")
        cal.create_dataset("logmass", data=info["calibration_logmass"])
        cal.create_dataset("completeness", data=info["fitted_completeness"])

        f.attrs.update(fof["attrs"])
        f.attrs["simulation"] = sim
        f.attrs["cluster_id"] = cluster_id
        f.attrs["n_fof"] = bright.size
        f.attrs["n_galaxies"] = keep.size
        f.attrs["central_vel_kms"] = central_vel
        f.attrs["mag_cut_g"] = MAG_CUT_G
        f.attrs["galaxy_cut_seed"] = GALAXY_CUT_SEED
        f.attrs["calibration_sample"] = (f"FoF members of halos 0-{CALIBRATION_HALOS - 1} "
                                         f"of {', '.join(TNG_SIMS)}")
        f.attrs["n_calibration"] = int(np.sum(mstar_cal > 0))
    os.replace(tmp, path)

    return cluster_id, bright.size, keep.size


def main():
    parser = argparse.ArgumentParser(description="Precompute the DS+ galaxy lists of one simulation")
    parser.add_argument("simulation", choices=TNG_SIMS + BAHAMAS_SIMS)
    parser.add_argument("cluster_ids", nargs="*", type=int,
                        help="clusters to process (default: all 100 of the simulation)")
    args = parser.parse_args()
    sim = args.simulation
    cluster_ids = args.cluster_ids or list(CLUSTER_IDS[sim])

    corenum = int(os.environ.get("SLURM_CPUS_PER_TASK", len(os.sched_getaffinity(0))))
    print(f"Precomputing {len(cluster_ids)} {sim} galaxy lists with {corenum} CPUs", flush=True)

    mag_calibration = load_cluster_member_calibration()
    print(f"g-band cut: M_g <= {MAG_CUT_G} calibrated on {np.sum(mag_calibration[0] > 0)} "
          f"FoF members (M* > 0) of TNG300 halos 0-{CALIBRATION_HALOS - 1}, "
          f"seed={GALAXY_CUT_SEED}", flush=True)

    if sim in TNG_SIMS:
        rows = tng_fof_rows(sim, cluster_ids)
    else:
        rows = {c: None for c in cluster_ids}
    os.makedirs(os.path.dirname(gal_list_path(sim, cluster_ids[0])), exist_ok=True)

    jobs = [(sim, c, rows[c]) for c in cluster_ids]
    with mp.Pool(processes=min(corenum, len(jobs)), initializer=_init_worker,
                 initargs=(mag_calibration,)) as pool:
        for cluster_id, n_fof, n_gal in pool.imap_unordered(process_cluster, jobs):
            print(f"{sim} cluster {cluster_id}: {n_gal} galaxies of {n_fof} FoF subhalos", flush=True)

    print("Successfully ran precompute_gal_list.py")


if __name__ == "__main__":
    main()
