#!/usr/bin/env python3
"""
Stellar mass gaps of every cluster:

    sim          simulation name
    cluster_id   cluster id 
    M12          M*_BCG / M*_2nd
    M14          M*_BCG / M*_4th
"""
import os
import sys

import h5py
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from build_group_table import DATA_ROOT, OUT_DIR, SIMS, cluster_ids


def gaps(m_bcg, m_sat):
    """M12 and M14"""
    s = np.sort(m_sat)[::-1]
    return (m_bcg / s[0] if s.size >= 1 else np.nan,
            m_bcg / s[2] if s.size >= 3 else np.nan)


def one_cluster(sim, cid):
    with h5py.File(os.path.join(DATA_ROOT, sim, "gal_lists", f"cluster_{cid}.hdf5"), "r") as f:
        m = f["mstar_msun"][:]
    return gaps(m[0], m[1:])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "stellar_gap.npz")

    rows = [(sim, cid, *one_cluster(sim, cid)) for sim in SIMS for cid in cluster_ids(sim)]
    sim, cluster_id, m12, m14 = (np.array(col) for col in zip(*rows))
    np.savez(out_path, sim=sim, cluster_id=cluster_id, M12=m12, M14=m14)
    for s in SIMS:
        m = sim == s
        print(f"{s:9s} clusters {m.sum()}  M14 defined: {np.isfinite(m14[m]).sum()}  "
              f"median M14 {np.nanmedian(m14[m]):.1f}  M12 < 1: {(m12[m] < 1).sum()}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
