"""
Functions for the DS+ SIDM experiment

python -c "import dsp_sidm_utils as dsu; dsu.write_projection_array()"
"""
import os
import io
import sys
import zlib
import shutil
import warnings
import contextlib
import subprocess

import h5py
import numpy as np
from scipy.spatial.distance import pdist

MILADS_DIR = "/home/habjan.e/TNG/Codes/DS+/MilaDS"
sys.path.append(MILADS_DIR)
import milaDS

DATA_ROOT = "/projects/mccleary_group/habjan.e/TNG/Data/dsp_sidm_exp/"
PROJECTION_PATH = os.path.join(DATA_ROOT, "projections.npy")
SIMULATIONS = ("TNG300-1", "TNG300-2", "TNG300-3",
               "CDMb", "SIDM0.1b", "SIDM0.3b", "SIDM1b", "vdSIDMb")
N_PROJECTIONS = 100

# DS+ settings
DSP_SIMS = 1000
DSP_PLIM_P = 1
DSP_NG_JUMP = 1
DSP_SEED = 42
DSP_MIN_GALAXIES = 10

# Munari et al. 2013
MUNARI_CLUSTER = (1095.0, 0.336)
MUNARI_GROUP = (1199.0, 0.365)

G_SI = 6.6743e-11
KPC_M = 3.086e19
MSUN_KG = 1.989e30

CANDIDATE_COLUMNS = ("idx_gal", "gal_id", "Ngal", "Ri_avr_kpc", "size_kpc", "sigma_kms",
                     "delta_v", "delta_sigma", "P_v", "P_sigma", "Pmin")
ALLOCATION_COLUMNS = ("idx_gal", "galID", "Ngal_initial", "Ngal_final", "Rij_kpc", "size_kpc",
                      "sigma_kms", "Pmin", "GrNr", "x_kpc", "y_kpc", "V_LOS_kms", "galID_main")
SUMMARY_COLUMNS = ("GrNr", "Ngal", "Rij_kpc", "size_kpc", "sigma_kms", "Vmean_kms",
                   "Pmin", "Pmin_avr")


def gal_list_path(sim, cluster_id):
    return os.path.join(DATA_ROOT, sim, "gal_lists", f"cluster_{cluster_id}.hdf5")


def result_path(sim, cluster_id):
    return os.path.join(DATA_ROOT, sim, "dsp_results", f"cluster_{cluster_id}.hdf5")


def load_gal_list(sim, cluster_id):
    """One cluster's galaxy list (precompute_gal_list.py): the arrays the analysis uses plus its attrs."""
    with h5py.File(gal_list_path(sim, cluster_id), "r") as f:
        gal = {k: f[k][:] for k in ("pos_kpc", "vel_kms", "fof_row")}
        gal["attrs"] = dict(f.attrs)
    return gal

### helpers to make evenly spaced unit vectors

def make_projection_array(n=N_PROJECTIONS):
    """
    n unit vectors evenly spaced over the upper hemisphere
    """
    i = np.arange(n)
    z = 1.0 - (i + 0.5) / n
    phi = i * np.pi * (3.0 - np.sqrt(5.0))
    r = np.sqrt(1.0 - z ** 2)
    return np.column_stack((r * np.cos(phi), r * np.sin(phi), z))


def write_projection_array():
    np.save(PROJECTION_PATH, make_projection_array())


def load_projection_array():
    return np.load(PROJECTION_PATH)


### Projection and shapes 

def project_3d_to_2d(positions, velocities, viewing_direction=np.array([0, 0, 1])):
    """
    Args:
        positions (numpy.ndarray): Array of shape (N, 3) containing 3D positions.
        velocities (numpy.ndarray): Array of shape (N, 3) containing 3D velocities.
        viewing_direction (numpy.ndarray): 1D array of shape (3,) specifying the viewing direction.

    Returns:
        tuple: 2D positions and velocities on the projected plane.
    """
    # Normalize the viewing direction
    viewing_direction = viewing_direction / np.linalg.norm(viewing_direction)

    # Find two orthogonal vectors in the plane perpendicular to the viewing direction
    if np.allclose(viewing_direction, [0, 0, 1]):
        orthogonal1 = np.array([1, 0, 0]).astype(np.float64)

    else:
        orthogonal1 = np.cross(viewing_direction, [0, 0, 1]).astype(np.float64)

    orthogonal1 /= np.linalg.norm(orthogonal1)
    orthogonal2 = np.cross(viewing_direction, orthogonal1)
    orthogonal2 /= np.linalg.norm(orthogonal2)

    # Project positions onto the 2D plane
    x_2d = np.dot(positions, orthogonal1)
    y_2d = np.dot(positions, orthogonal2)
    positions_2d = np.vstack((x_2d, y_2d)).T

    # Project velocities onto the 2D plane
    los_velocity = np.dot(velocities, viewing_direction)

    return positions_2d, los_velocity


def compute_covariance_3d(positions):
    """
    Args:
        positions (numpy.ndarray): Array of shape (N, 3).

    Returns:
        numpy.ndarray: 3x3 covariance matrix.
    """
    # Center the positions
    mean_pos = np.mean(positions, axis=0)
    centered = positions - mean_pos

    # Covariance
    cov_3d = np.dot(centered.T, centered) / positions.shape[0]
    return cov_3d


def shape_index_3d(positions):
    """
    Args:
        positions (numpy.ndarray): Array of shape (N, 3).

    Returns:
        float: c/a where c = sqrt(lambda_min) and a = sqrt(lambda_max).
    """
    cov_3d = compute_covariance_3d(positions)
    eigenvals, _ = np.linalg.eig(cov_3d)
    # Sort eigenvalues: largest to smallest
    sorted_vals = np.sort(eigenvals)[::-1]
    a = np.sqrt(sorted_vals[0])  # largest axis
    b = np.sqrt(sorted_vals[1])  # middle axis
    c = np.sqrt(sorted_vals[2])  # smallest axis

    T = (a**2 - b**2) / (a**2 - c**2)
    sphericity = c / a

    return sphericity, T


def compute_covariance_2d(positions_2d):
    """
    Args:
        positions_2d (numpy.ndarray): Array of shape (N, 2).

    Returns:
        numpy.ndarray: 2x2 covariance matrix.
    """
    mean_pos = np.mean(positions_2d, axis=0)
    centered = positions_2d - mean_pos

    cov_2d = np.dot(centered.T, centered) / positions_2d.shape[0]
    return cov_2d


def shape_index_2d(positions_2d):
    """
    Args:
        positions_2d (numpy.ndarray): Array of shape (N, 2).

    Returns:
        float: The ratio (minor / major) of the distribution in 2D.
    """
    cov_2d = compute_covariance_2d(positions_2d)
    eigenvals, _ = np.linalg.eig(cov_2d)
    # Sort eigenvalues: largest to smallest
    sorted_vals = np.sort(eigenvals)[::-1]
    major = np.sqrt(sorted_vals[0])
    minor = np.sqrt(sorted_vals[1])

    return minor / major


# DS+

def projection_seed(sim, cluster_id, proj_index):
    """
    seed for one DS+ run
    """
    key = [DSP_SEED, zlib.crc32(str(sim).encode("utf-8")), int(cluster_id), int(proj_index)]
    return int(np.random.SeedSequence(key).generate_state(1)[0])


def milads_commit():
    """print the Git commit of the MilaDS clone"""
    try:
        return subprocess.run(["git", "-C", MILADS_DIR, "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_dsp(positions_2d, velocity, seed, cluster_name):
    """
    DS+ on one projection
    """
    if len(velocity) < DSP_MIN_GALAXIES:
        return None

    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        candidates, allocation, summary = milaDS.DSp_groups(
            Xcoor=positions_2d[:, 0], Ycoor=positions_2d[:, 1], Vlos=velocity, Zclus=0,
            nsims=DSP_SIMS, Plim_P=DSP_PLIM_P, Ng_jump=DSP_NG_JUMP, seed=seed,
            cluster_name=cluster_name)

    shutil.rmtree(os.path.join("data_DS_results", cluster_name), ignore_errors=True)

    return (np.asarray(candidates, dtype=np.float64),
            np.asarray(allocation, dtype=np.float64),
            np.asarray(summary, dtype=np.float64).reshape(-1, len(SUMMARY_COLUMNS)))


# Masses 

def _virial_mass(position_2d, los_velocity):
    """
    Projected virial mass 3 sigma_LOS^2 R_harm / G [Msun] and sigma_LOS [km/s]
    """
    n = len(los_velocity)
    sum_inverse_r = np.sum(1.0 / pdist(position_2d * KPC_M))
    r_harm = ((1 / (n * (n - 1))) * sum_inverse_r) ** -1
    sigma = np.std(los_velocity * 1e3, ddof=1)
    return 3 * sigma ** 2 * r_harm / G_SI / MSUN_KG, sigma * 1e-3


def virial_mass_velocity(position_2d, los_velocity, groups):
    """
    Virial masses and LOS velocity dispersions of the cluster and DS+ groups
    """
    m_cluster, sigma_cluster = _virial_mass(position_2d, los_velocity)

    labels, richness = np.unique(groups[groups != -1], return_counts=True)
    m_groups = np.full(labels.size, np.nan)
    sigma_groups = np.full(labels.size, np.nan)
    for k, label in enumerate(labels):
        if richness[k] > 1:
            in_group = groups == label
            m_groups[k], sigma_groups[k] = _virial_mass(position_2d[in_group], los_velocity[in_group])

    return m_cluster, sigma_cluster, labels, richness, m_groups, sigma_groups


def munari_mass(sigma_los, h, A_1D, alpha):
    """
    Munari et al. 2013 mass 
    """
    return 1e15 / h * (np.asarray(sigma_los) / A_1D) ** (1.0 / alpha)


def analyse_projection(gal, sim, cluster_id, task):
    proj_index, proj_vec = task
    h = float(gal["attrs"]["h"])
    pos, vel = gal["pos_kpc"], gal["vel_kms"]

    pos_2d, vel_los = project_3d_to_2d(pos, vel, viewing_direction=proj_vec)
    dsp = run_dsp(pos_2d, vel_los, seed=projection_seed(sim, cluster_id, proj_index),
                  cluster_name=f"{sim}_{cluster_id}_{proj_index}")

    # Without DS+ (too few galaxies) every galaxy is background.
    if dsp is None:
        groups = np.full(len(vel_los), -1, dtype=np.int64)
    else:
        groups = dsp[1][:, 8].astype(np.int64)
    m_cl, sigma_cl, labels, richness, m_gr, sigma_gr = virial_mass_velocity(pos_2d, vel_los, groups)

    return {
        "proj_index": proj_index,
        "dsp": dsp,
        "M_virial": m_cl,
        "sigma_los": sigma_cl,
        "M_munari": munari_mass(sigma_cl, h, *MUNARI_CLUSTER),
        "shape_2d": np.real(shape_index_2d(pos_2d)),
        "group_label": labels,
        "group_richness": richness,
        "group_M_virial": m_gr,
        "group_sigma_los": sigma_gr,
        "group_M_munari": munari_mass(sigma_gr, h, *MUNARI_GROUP),
    }


def write_results(path, gal, projections, results, shape_3d, triaxiality, runtime_s):
    """
    One cluster's HDF5 file
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dsp_ran = results[0]["dsp"] is not None

    def per_group(key):
        return np.concatenate([r[key] for r in results])

    tmp = path + ".tmp"
    with h5py.File(tmp, "w") as f:
        f.create_dataset("projections", data=projections)
        f.create_dataset("fof_row", data=gal["fof_row"])

        per = f.create_group("per_projection")
        for key in ("M_virial", "sigma_los", "M_munari", "shape_2d"):
            per.create_dataset(key, data=np.array([r[key] for r in results]))
        per.create_dataset("n_groups", data=np.array([len(r["group_label"]) for r in results]))

        grp = f.create_group("groups")
        grp.create_dataset("proj_index", data=np.concatenate(
            [np.full(len(r["group_label"]), r["proj_index"], dtype=np.int64) for r in results]))
        for key in ("label", "richness", "M_virial", "sigma_los", "M_munari"):
            grp.create_dataset(key, data=per_group("group_" + key))

        if dsp_ran:
            dsp = f.create_group("dsp")
            dsp.create_dataset("candidates", data=np.stack([r["dsp"][0] for r in results]),
                               compression="gzip", compression_opts=4)
            dsp.create_dataset("allocation", data=np.stack([r["dsp"][1] for r in results]))
            dsp.create_dataset("summary", data=np.concatenate([r["dsp"][2] for r in results]))
            dsp.create_dataset("summary_proj_index", data=np.concatenate(
                [np.full(len(r["dsp"][2]), r["proj_index"], dtype=np.int64) for r in results]))
            dsp["candidates"].attrs["columns"] = ",".join(CANDIDATE_COLUMNS)
            dsp["allocation"].attrs["columns"] = ",".join(ALLOCATION_COLUMNS)
            dsp["summary"].attrs["columns"] = ",".join(SUMMARY_COLUMNS)

        f.attrs.update(gal["attrs"])
        f.attrs["n_projections"] = len(projections)
        f.attrs["shape_3d"] = np.real(shape_3d)
        f.attrs["triaxiality"] = np.real(triaxiality)
        f.attrs["dsp_ran"] = dsp_ran
        f.attrs["dsp_nsims"] = DSP_SIMS
        f.attrs["dsp_plim_p"] = DSP_PLIM_P
        f.attrs["dsp_ng_jump"] = DSP_NG_JUMP
        f.attrs["dsp_seed"] = DSP_SEED
        f.attrs["dsp_compare_method"] = "loess"
        f.attrs["milads_commit"] = milads_commit()
        f.attrs["munari_cluster_A_alpha"] = MUNARI_CLUSTER
        f.attrs["munari_group_A_alpha"] = MUNARI_GROUP
        f.attrs["runtime_s"] = runtime_s
    os.replace(tmp, path)
