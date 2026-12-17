#!/usr/bin/env python3
"""
Make one table for all DS+ run with: 

    sims               simulation name

    per DS+ group:
    g_sim              simulation index
    g_cluster_id       cluster id
    g_proj_index       projection
    g_richness         richness
    g_M_virial         projected virial mass [Msun]
    g_r_cen            projected distance of the group centroid from BCG [R200]

    per cluster:
    c_sim              simulation index
    c_cluster_id       cluster id
    c_center_cmpc_h    position of the central [cMpc/h]
"""
import os
from multiprocessing import Pool

import h5py
import numpy as np

DATA_ROOT = "/projects/mccleary_group/habjan.e/TNG/Data/dsp_sidm_exp/"
OUT_DIR = os.path.join(DATA_ROOT, "dsp_sidm_helpers")
SIMS = ("TNG300-1", "TNG300-2", "TNG300-3", "CDMb", "SIDM0.1b", "SIDM0.3b", "SIDM1b", "vdSIDMb")


def cluster_ids(sim):
    """TNG300 halos 0-99, BAHAMAS GrNm_001-100."""
    return range(0, 100) if sim.startswith("TNG300") else range(1, 101)


def one_cluster(task):
    s, sim, cid = task
    with h5py.File(os.path.join(DATA_ROOT, sim, "dsp_results", f"cluster_{cid}.hdf5"), "r") as f:
        cl = dict(sim=s, cluster_id=cid, center_cmpc_h=np.asarray(f.attrs["center_cmpc_h"], float))
        if not f.attrs["dsp_ran"]:
            return cl, None
        R200 = float(f.attrs["R200_kpc"])
        g = {k: f["groups"][k][:] for k in ("proj_index", "label", "richness", "M_virial")}
        alloc = f["dsp/allocation"][:, :, [8, 9, 10]]

    r_cen = np.full(g["label"].size, np.nan)
    for p in range(alloc.shape[0]):
        lab = alloc[p, :, 0].astype(np.int64)
        xy = alloc[p, :, 1:3]
        for row in np.flatnonzero(g["proj_index"] == p):
            m = lab == g["label"][row]
            assert m.sum() == g["richness"][row]
            r_cen[row] = np.hypot(*xy[m].mean(axis=0))

    n_rows = g["label"].size
    grp = dict(sim=np.full(n_rows, s, np.int8), cluster_id=np.full(n_rows, cid, np.int16),
               proj_index=g["proj_index"].astype(np.int16), richness=g["richness"].astype(np.int16),
               M_virial=g["M_virial"], r_cen=r_cen / R200)
    return cl, grp


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "dsp_groups.npz")
    corenum = int(os.environ.get("SLURM_CPUS_PER_TASK", len(os.sched_getaffinity(0))))

    tasks = [(s, sim, cid) for s, sim in enumerate(SIMS) for cid in cluster_ids(sim)]
    with Pool(corenum) as pool:
        out = pool.map(one_cluster, tasks, chunksize=4)
    cls = [c for c, _ in out]
    grps = [g for _, g in out if g is not None]
    groups = {k: np.concatenate([g[k] for g in grps]) for k in grps[0]}
    clusters = {k: np.array([c[k] for c in cls]) for k in cls[0]}

    np.savez(out_path, sims=np.array(SIMS), **{"g_" + k: v for k, v in groups.items()},
             **{"c_" + k: v for k, v in clusters.items()})
    for s, sim in enumerate(SIMS):
        m = groups["sim"] == s
        print(f"{sim:9s} groups={m.sum():6d}  median richness={np.median(groups['richness'][m]):.0f}  "
              f"median r_cen={np.median(groups['r_cen'][m]):.3f}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
