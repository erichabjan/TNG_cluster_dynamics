#!/usr/bin/env python3
"""
DS+ and virial-mass analysis. HDF5 output:

    projections         (P, 3)      viewing directions
    fof_row             (N,)        row in the FoF subhalo list
    per_projection/     (P,)        M_virial, M_munari [Msun], sigma_los [km/s],
                                    shape_2d, n_groups
    groups/             (G,)        every DS+ group of every projection
    dsp/candidates      (P, R, 11)  milaDS candidate table
    dsp/allocation      (P, N, 13)  milaDS galaxy allocation
    dsp/summary         (S, 8)      milaDS group summary
    attrs: h, M200, R200, Mfof, shape_3d, triaxiality, DS+ settings
"""
import os
import sys
import time
import argparse
import tempfile
import multiprocessing as mp
from functools import partial

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import dsp_sidm_utils as dsu


def main():
    parser = argparse.ArgumentParser(description="DS+ and virial masses of one cluster over many projections")
    parser.add_argument("simulation", choices=dsu.SIMULATIONS)
    parser.add_argument("cluster_id", type=int)
    parser.add_argument("--n-proj", type=int, default=dsu.N_PROJECTIONS,
                        help="number of projections to run (default: all; fewer for tests)")
    parser.add_argument("--overwrite", action="store_true",
                        help="rerun a cluster that already has results")
    args = parser.parse_args()
    sim, cluster_id = args.simulation, args.cluster_id

    out_path = dsu.result_path(sim, cluster_id)
    if os.path.exists(out_path) and not args.overwrite:
        print(f"{out_path} exists; skipping (use --overwrite to rerun)")
        return

    gal = dsu.load_gal_list(sim, cluster_id)
    projections = dsu.load_projection_array()[:args.n_proj]
    shape_3d, triaxiality = dsu.shape_index_3d(gal["pos_kpc"])
    n_gal = gal["pos_kpc"].shape[0]

    corenum = int(os.environ.get("SLURM_CPUS_PER_TASK", len(os.sched_getaffinity(0))))
    print(f"{sim} cluster {cluster_id}: {n_gal} galaxies, {len(projections)} projections, "
          f"{corenum} CPUs, h = {gal['attrs']['h']}", flush=True)
    if n_gal < dsu.DSP_MIN_GALAXIES:
        print(f"Fewer than {dsu.DSP_MIN_GALAXIES} galaxies: DS+ skipped, masses and shapes only",
              flush=True)

    t0 = time.time()
    results = [None] * len(projections)
    cwd = os.getcwd()
    # milaDS writes text copies of its outputs into the working directory.
    with tempfile.TemporaryDirectory(prefix=f"dsp_{sim}_{cluster_id}_") as tmp:
        os.chdir(tmp)
        job = partial(dsu.analyse_projection, gal, sim, cluster_id)
        with mp.Pool(processes=min(corenum, len(projections))) as pool:
            for res in pool.imap_unordered(job, enumerate(projections)):
                results[res["proj_index"]] = res
                print(f"projection {res['proj_index']}: {len(res['group_label'])} DS+ groups "
                      f"({time.time() - t0:.0f} s elapsed)", flush=True)
        os.chdir(cwd)

    dsu.write_results(out_path, gal, projections, results, shape_3d, triaxiality, time.time() - t0)
    print(f"Wrote {out_path} in {time.time() - t0:.0f} s")
    print("Successfully ran analysis_script.py")


if __name__ == "__main__":
    main()
