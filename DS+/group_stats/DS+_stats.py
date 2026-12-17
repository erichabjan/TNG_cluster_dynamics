#!/usr/bin/env python3
"""
Computes DS+ performance statistics across the 100 TNG300-1 clusters.

All statistics are evaluated under three substructure-size cut policies
(no_cuts / min3 / min3_maxsqrtN) with backgrounds excluded:
  1. ARI
  2. Completeness
  3. Purity
  4. Fragmentation fraction
  5. Merging fraction 
"""

import numpy as np
import pandas as pd
import h5py
import sys
import os

dirc_path = '/home/habjan.e/'
sys.path.append(dirc_path + "TNG/TNG_cluster_dynamics")
import TNG_DA

N_CLUSTERS = 100
N_PROJ     = 100

CASE_PARAMS = {
    'no_cuts':       (None, None), 
    'min3':          (3,    None),
    'min3_maxsqrtN': (3,    'sqrtN'),
}
CASE_NAMES = list(CASE_PARAMS.keys())

def _apply_size_cut_int(labels, *, bg_label=-1, min_size=None, max_size=None):
    """find every non-background group that meets the cut policy."""
    out = labels.copy()
    valid = out != bg_label
    if not valid.any():
        return out
    uniq, inv = np.unique(out[valid], return_inverse=True)
    counts = np.bincount(inv)
    fail = np.zeros(uniq.size, dtype=bool)
    if min_size is not None:
        fail |= counts < min_size
    if max_size is not None:
        fail |= counts >= max_size
    if fail.any():
        out[np.isin(out, uniq[fail])] = bg_label
    return out


def _binary_substructure(labels, *, bg_label=-1, min_size=None, max_size=None):
    """mask for substructures that meet the policy and background cuts"""
    out = np.zeros(labels.shape, dtype=np.int8)
    valid = labels != bg_label
    if not valid.any():
        return out
    uniq, inv = np.unique(labels[valid], return_inverse=True)
    counts = np.bincount(inv)
    keep = np.ones(uniq.size, dtype=bool)
    if min_size is not None:
        keep &= counts >= min_size
    if max_size is not None:
        keep &= counts < max_size
    out[valid] = keep[inv].astype(np.int8)
    return out

DSP_DATA     = '/projects/mccleary_group/habjan.e/TNG/Data/dsp_sidm_exp/TNG300-1/'
RS_DATA      = '/projects/mccleary_group/habjan.e/TNG/Data/rockstar_output/TNG300-1_rockstar_output/'
SUBHALO_MASS = '/projects/mccleary_group/habjan.e/TNG/Data/TNG_data/TNG300-1_SubhaloMass.hdf5'
SAVE_DIR     = DSP_DATA + 'group_stats/'
os.makedirs(SAVE_DIR, exist_ok=True)

RS_COLS = [
    "id", "parent_id", "pos_0", "pos_1", "pos_2", "pos_3", "pos_4", "pos_5",
    "num_p", "mass_grav_est", "mgrav_bound", "vrms", "vmax", "rvmax", "rs",
    "kin_to_pot", "Xoff",
]

cluster_mass       = np.zeros(N_CLUSTERS)
tng_m200           = np.zeros(N_CLUSTERS)
triax_arr          = np.zeros(N_CLUSTERS)

ari_cases = {c: np.full((N_CLUSTERS, N_PROJ), np.nan) for c in CASE_NAMES}
cmp_cases = {c: np.full((N_CLUSTERS, N_PROJ), np.nan) for c in CASE_NAMES}
pur_cases = {c: np.full((N_CLUSTERS, N_PROJ), np.nan) for c in CASE_NAMES}

# Fragmentation
frag_cl_list      = []
frag_proj_list    = []
frag_rsid_list    = []
frag_case_lists   = {c: [] for c in CASE_NAMES}
frag_max_lists    = {c: [] for c in CASE_NAMES}   # max_b M_ab
frag_rsmass_list  = []

# Merging
merge_cl_list     = []
merge_proj_list   = []
merge_dsid_list   = []
merge_case_lists  = {c: [] for c in CASE_NAMES}
merge_max_lists   = {c: [] for c in CASE_NAMES}   # max_a M_ab
merge_com_list    = []


for cl_id in range(N_CLUSTERS):
    print(f"[{cl_id + 1:3d}/{N_CLUSTERS}] Cluster {cl_id}", flush=True)

    with h5py.File(DSP_DATA + f'dsp_results/cluster_{cl_id}.hdf5', 'r') as f:
        assert f.attrs['n_projections'] == N_PROJ
        dsp_groups = f['dsp/allocation'][:, :, 8]
        h = float(f.attrs['h'])
        cluster_mass[cl_id] = f.attrs['Mfof_msun']
        tng_m200[cl_id]     = np.log10(f.attrs['M200_msun'])
        triax_arr[cl_id]    = f.attrs['triaxiality']
        first_sub = int(f.attrs['first_subhalo_id'])

    with h5py.File(DSP_DATA + f'gal_lists/cluster_{cl_id}.hdf5', 'r') as f:
        pos     = f['pos_kpc'][:]
        fof_row = f['fof_row'][:]
        n_fof   = int(f.attrs['n_fof'])

    group = np.load(RS_DATA + f'matched_subhalo_members_{cl_id}.npy')[fof_row]

    with h5py.File(SUBHALO_MASS, 'r') as f:
        sub_masses = f['Subhalo/SubhaloMass'][first_sub:first_sub + n_fof][fof_row] * 1e10 / h

    N_gal = len(group)
    assert dsp_groups.shape == (N_PROJ, N_gal)
    gal_r = np.sqrt(np.sum(pos**2, axis=1))

    rs_df = pd.read_csv(
        RS_DATA + f'rockstar_subhalos_{cl_id}.list',
        sep=r"\s+", comment="#", names=RS_COLS, engine="python",
    )
    rs_ids_cat = np.array(rs_df['id'], dtype=int)
    max_rsid   = rs_ids_cat.max() + 1 if len(rs_ids_cat) > 0 else 1
    rs_mass_lut = np.zeros(max_rsid)
    rs_mass_lut[rs_ids_cat] = np.array(rs_df['mgrav_bound'])

    rs_int = TNG_DA._as_int_labels_with_nan_bg(group, bg_label=-1)
    dsp_int = np.empty(dsp_groups.shape, dtype=np.int64)
    for r in range(N_PROJ):
        dsp_int[r] = TNG_DA._map_ds_background(
            dsp_groups[r], ds_bg_label=-1, unified_bg=-1,
        )

    sqrtN = int(np.sqrt(N_gal))
    case_frag_per_proj  = {c: {} for c in CASE_NAMES}
    case_merge_per_proj = {c: {} for c in CASE_NAMES}
    case_fmax_per_proj  = {c: {} for c in CASE_NAMES}
    case_mmax_per_proj  = {c: {} for c in CASE_NAMES}

    for case_name, (min_sz, max_sz_spec) in CASE_PARAMS.items():
        max_sz = sqrtN if max_sz_spec == 'sqrtN' else max_sz_spec

        rs_case = _apply_size_cut_int(
            rs_int, bg_label=-1, min_size=min_sz, max_size=max_sz,
        )
        tng_bin = _binary_substructure(
            rs_int, bg_label=-1, min_size=min_sz, max_size=max_sz,
        )
        n_real = int(tng_bin.sum())

        for r in range(N_PROJ):
            dsp_case_row = _apply_size_cut_int(
                dsp_int[r], bg_label=-1, min_size=min_sz, max_size=max_sz,
            )
            dsp_bin = _binary_substructure(
                dsp_int[r], bg_label=-1, min_size=min_sz, max_size=max_sz,
            )

            ari_cases[case_name][cl_id, r] = TNG_DA.adjusted_rand_index(
                rs_case, dsp_case_row,
                include_rs_bg=False, include_ds_bg=False, bg_label=-1,
            )

            n_dsp  = int(dsp_bin.sum())
            n_both = int((tng_bin & dsp_bin).sum())
            cmp_cases[case_name][cl_id, r] = (
                n_both / n_real if n_real > 0 else np.nan
            )
            pur_cases[case_name][cl_id, r] = (
                n_both / n_dsp if n_dsp > 0 else np.nan
            )

            f_frag, frag_rs_ids, frag_max = TNG_DA.fragmentation_per_rockstar_subhalo(
                rs_case, dsp_case_row,
                include_rs_bg=True, include_ds_bg=True, bg_label=-1,
                return_counts=True,
            )
            case_frag_per_proj[case_name][r] = dict(
                zip(frag_rs_ids.tolist(), f_frag.tolist())
            )
            case_fmax_per_proj[case_name][r] = dict(
                zip(frag_rs_ids.tolist(), frag_max.tolist())
            )

            f_merge, merge_ds_ids, merge_max = TNG_DA.merging_per_ds_group(
                rs_case, dsp_case_row,
                include_rs_bg=True, include_ds_bg=True, bg_label=-1,
                return_counts=True,
            )
            case_merge_per_proj[case_name][r] = dict(
                zip(merge_ds_ids.tolist(), f_merge.tolist())
            )
            case_mmax_per_proj[case_name][r] = dict(
                zip(merge_ds_ids.tolist(), merge_max.tolist())
            )

    for r in range(N_PROJ):
        no_cuts_frag = case_frag_per_proj['no_cuts'].get(r, {})
        rs_ids_sorted = sorted(no_cuts_frag.keys())
        if rs_ids_sorted:
            rs_ids_arr = np.array(rs_ids_sorted, dtype=np.int64)
            nf = rs_ids_arr.size
            frag_cl_list.append(np.full(nf, cl_id, dtype=np.int32))
            frag_proj_list.append(np.full(nf, r, dtype=np.int32))
            frag_rsid_list.append(rs_ids_arr)
            for case_name in CASE_NAMES:
                d = case_frag_per_proj[case_name].get(r, {})
                vals = np.array(
                    [d.get(int(rid), np.nan) for rid in rs_ids_arr],
                    dtype=float,
                )
                frag_case_lists[case_name].append(vals)
                d = case_fmax_per_proj[case_name].get(r, {})
                frag_max_lists[case_name].append(np.array(
                    [d.get(int(rid), np.nan) for rid in rs_ids_arr],
                    dtype=float,
                ))
            safe = np.clip(rs_ids_arr.astype(int), 0, max_rsid - 1)
            frag_rsmass_list.append(
                np.where(rs_ids_arr.astype(int) < max_rsid,
                         rs_mass_lut[safe], np.nan)
            )

        no_cuts_merge = case_merge_per_proj['no_cuts'].get(r, {})
        ds_ids_sorted = sorted(no_cuts_merge.keys())
        if ds_ids_sorted:
            ds_ids_arr = np.array(ds_ids_sorted, dtype=np.int64)
            nm = ds_ids_arr.size
            merge_cl_list.append(np.full(nm, cl_id, dtype=np.int32))
            merge_proj_list.append(np.full(nm, r, dtype=np.int32))
            merge_dsid_list.append(ds_ids_arr)
            for case_name in CASE_NAMES:
                d = case_merge_per_proj[case_name].get(r, {})
                vals = np.array(
                    [d.get(int(did), np.nan) for did in ds_ids_arr],
                    dtype=float,
                )
                merge_case_lists[case_name].append(vals)
                d = case_mmax_per_proj[case_name].get(r, {})
                merge_max_lists[case_name].append(np.array(
                    [d.get(int(did), np.nan) for did in ds_ids_arr],
                    dtype=float,
                ))

            ds = TNG_DA._map_ds_background(
                dsp_groups[r], ds_bg_label=-1, unified_bg=-1
            )
            keep = (rs_int != -1) & (ds != -1)
            kidx = np.where(keep)[0]
            ds_k = ds[keep]
            com = np.full(nm, np.nan)
            for g in range(nm):
                sel = kidx[ds_k == int(ds_ids_arr[g])]
                if len(sel) > 0:
                    w  = sub_masses[sel]
                    tw = w.sum()
                    com[g] = ((w * gal_r[sel]).sum() / tw
                              if tw > 0 else gal_r[sel].mean())
            merge_com_list.append(com)

# save CSV files
print("Saving results", flush=True)

ci = np.repeat(np.arange(N_CLUSTERS), N_PROJ)
pi = np.tile(np.arange(N_PROJ), N_CLUSTERS)

case_cols = {
    'cluster_id':       ci,
    'projection_idx':   pi,
}
for c in CASE_NAMES:
    case_cols[f'ari_{c}']          = ari_cases[c].ravel()
    case_cols[f'completeness_{c}'] = cmp_cases[c].ravel()
    case_cols[f'purity_{c}']       = pur_cases[c].ravel()
case_cols.update({
    'cluster_mass':     np.repeat(cluster_mass,   N_PROJ),
    'm200':             np.repeat(tng_m200,       N_PROJ),
    'triaxiality':      np.repeat(triax_arr,      N_PROJ),
})
pd.DataFrame(case_cols).to_csv(SAVE_DIR + 'dsp_cases_stats.csv', index=False)
print("saved dsp_cases_stats.csv")

if frag_cl_list:
    fc = np.concatenate(frag_cl_list)
    fp = np.concatenate(frag_proj_list)
    frag_df = {
        'cluster_id':          fc,
        'projection_idx':      fp,
        'rockstar_subhalo_id': np.concatenate(frag_rsid_list),
    }
    for c in CASE_NAMES:
        frag_df[f'fragmentation_{c}'] = np.concatenate(frag_case_lists[c])
    for c in CASE_NAMES:
        frag_df[f'max_b_Mab_{c}'] = pd.array(np.concatenate(frag_max_lists[c])).astype('Int64')
    frag_df.update({
        'rockstar_mass':    np.concatenate(frag_rsmass_list),
        'cluster_mass':     cluster_mass[fc],
        'm200':             tng_m200[fc],
        'triaxiality':      triax_arr[fc],
    })
    pd.DataFrame(frag_df).to_csv(
        SAVE_DIR + 'fragmentation_stats.csv', index=False
    )
    print("saved fragmentation_stats.csv")

if merge_cl_list:
    mc = np.concatenate(merge_cl_list)
    mp = np.concatenate(merge_proj_list)
    merge_df = {
        'cluster_id':     mc,
        'projection_idx': mp,
        'ds_subhalo_id':  np.concatenate(merge_dsid_list),
    }
    for c in CASE_NAMES:
        merge_df[f'merging_{c}'] = np.concatenate(merge_case_lists[c])
    for c in CASE_NAMES:
        merge_df[f'max_a_Mab_{c}'] = pd.array(np.concatenate(merge_max_lists[c])).astype('Int64')
    merge_df.update({
        'substructure_com_r': np.concatenate(merge_com_list),
        'cluster_mass':       cluster_mass[mc],
        'm200':               tng_m200[mc],
        'triaxiality':        triax_arr[mc],
    })
    pd.DataFrame(merge_df).to_csv(
        SAVE_DIR + 'merging_stats.csv', index=False
    )
    print("saved merging_stats.csv")

print("All done!")
