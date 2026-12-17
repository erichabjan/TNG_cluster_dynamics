dirc_path = '/home/habjan.e/'

import sys
sys.path.append(dirc_path + 'TNG/Codes/DS+/MilaDS')
import milaDS

sys.path.append(dirc_path + 'TNG/Codes/TNG_workshop')
import iapi_TNG as iapi

sys.path.append("/home/habjan.e/TNG/Codes/Fourier_Analysis")
import Full_Fourier_analysis_code

import numpy as np
import h5py #most TNG data is downloaded as hdf5 files
import matplotlib.pyplot as plt
import os.path
import pandas as pd
from IPython.display import display, Markdown
import healpy as hp

baseUrl = 'http://www.tng-project.org/api/'

dirc=dirc_path + 'TNG/TNG_workshop/'
sim='TNG300-1'
r=iapi.get(baseUrl)

TNG_data_path = dirc_path + 'TNG/Data/'

simUrl = baseUrl+sim
simdata = iapi.get(simUrl)

def gettree(snapnum,subid):
    snapnum=str(snapnum)
    fName = TNG_data_path+'TNG_data/'+'sublink_mpb_'+str(subid)+'_'+str(snapnum)
    if os.path.exists(fName+'.hdf5'):
        return(fName+'.hdf5')
    url='https://www.tng-project.org/api/TNG300-1/snapshots/'+snapnum+'/subhalos/'+str(subid)+'/sublink/mpb.hdf5'
    tree=iapi.get(url,fName=fName)
    return(tree)



def get_cluster_props(cluster_ind):

    ### Arrays of the M_200 of halos and the halo centers, not necessarily galaxy clusters
    GroupMass = iapi.getHaloField(field = 'GroupMass', simulation=sim, snapshot=99, fileName= TNG_data_path+'TNG_data/'+sim+'_GroupMass', rewriteFile=0)
    halo_center = iapi.getHaloField(field = 'GroupPos', simulation=sim, snapshot=99, fileName=TNG_data_path+'TNG_data/'+sim+'_GroupPos', rewriteFile=0)

    ### Make a cluster mass cut, now we have galaxy cluters
    quan_val = np.log10(5 * 10**14)
    Group_num = iapi.getSubhaloField('SubhaloGrNr', simulation=sim, snapshot=99, fileName=TNG_data_path+'TNG_data/'+sim+'_SubhaloGrNr', rewriteFile=0) # Import array that identifies the halo each subhalo belongs to 
    h = simdata['hubble']
    halo_mass = GroupMass[cluster_ind] * 10**10 / h

    if halo_mass > 10**quan_val:
        display(Markdown(f"Cluster {cluster_ind} has a $M$ greater than {np.round(quan_val)} $\\log(M_\\odot)$"))
    else:
        display(Markdown(f"Cluster {cluster_ind} has a $M$ less than {np.round(quan_val)} $\\log(M_\\odot)$"))

    ### Pick a galaxy cluster
    sub_ind = np.where(Group_num == cluster_ind)[0]

    ### Find the center of the galaxy cluster
    pos_comoving = halo_center[cluster_ind, :] ## position in units c * kpc / h
    cm_pos = pos_comoving / simdata['hubble']

    ### Import Subhalo Positons, Velocities, Photometrics 
    sub_comoving = iapi.getSubhaloField('SubhaloPos', simulation=sim, snapshot=99, fileName=TNG_data_path+'TNG_data/'+sim+'_SubhaloPos', rewriteFile=0)
    sub_vel = iapi.getSubhaloField('SubhaloVel', simulation=sim, snapshot=99, fileName=TNG_data_path+'TNG_data/'+sim+'_SubhaloVel', rewriteFile=0)
    sub_photo = iapi.getSubhaloField('SubhaloStellarPhotometrics', snapshot=99, simulation=sim, fileName=TNG_data_path+'TNG_data/'+sim+'_SubhaloStellarPhotometrics', rewriteFile=0)
    sub_masses = iapi.getSubhaloField('SubhaloMass', snapshot=99, simulation=sim, fileName=TNG_data_path+'TNG_data/'+sim+'_SubhaloMass', rewriteFile=0)
    SubhaloMassType = iapi.getSubhaloField('SubhaloMassType', snapshot=99, simulation=sim, fileName=TNG_data_path+'TNG_data/'+sim+'_SubhaloMassType', rewriteFile=0)
    sub_masses, SubhaloMassType = sub_masses * 10**10 / h, SubhaloMassType*10**10 / h

    #L is length of box, halfbox is L/2
    sub_uncorrected_pos = sub_comoving / h
    L = np.max(sub_uncorrected_pos)
    halfbox = L / 2

    difpos = np.subtract(sub_uncorrected_pos, cm_pos)
    #Replace values that are affected by boundary conditions
    difpos = np.where( abs(difpos) > halfbox, abs(difpos)- L , difpos)
    distsq = np.sum(np.square(difpos),axis=1)

    ### Center the position array relative to the cluster, make arrays with cluster subhalo parameters
    cl_pos, cl_vel, cl_photo, cl_masses, cl_SubhaloMassType = difpos[sub_ind], sub_vel[sub_ind], sub_photo[sub_ind], sub_masses[sub_ind],  SubhaloMassType[sub_ind, :]

    ### Make a magnitude cut so that subhalos are actually galaxies, not DM halos 
    mag_cut = -18
    bright_ind = cl_photo[:, 4] < mag_cut
    pos, vel, photo, subhalo_masses, subhalo_type = cl_pos[bright_ind], cl_vel[bright_ind], cl_photo[bright_ind], cl_masses[bright_ind], cl_SubhaloMassType[bright_ind, :]

    subhalos = sub_ind[bright_ind]    ### This gives the index of each subhalo in the cluster

    ### Import the rockstar outputs for the FoF halo

    rockstar_path = f'/projects/mccleary_group/habjan.e/TNG/Data/rockstar_output/TNG300-1_rockstar_output/matched_subhalo_members_{cluster_ind}.npy'
    cl_sub_groups = np.load(rockstar_path)
    groups = cl_sub_groups[bright_ind]
    
    return pos, vel, groups, subhalo_masses, subhalo_type, h, halo_mass

def coord_cm_corr(cluster_ind, coordinates, boxsize = 205000, sim_in='TNG300-1'):

    """
    Corrects for TNG coordinates into cluster-centric coordinates
    
    Args:
        cluster_ind (integer): TNG cluster index.
        coordinates (numpy.ndarray): Array of shape (N, 3) containing TNG simulation coordinates.

    Returns:
        coordinates (numpy.ndarray): Array of shape (N, 3) with cluster-centric coordinates.
    """

    halo_center = iapi.getHaloField(field ='GroupPos', simulation=sim_in, snapshot=99, fileName=TNG_data_path+'TNG_data/'+sim_in+'_GroupPos', rewriteFile=0)
    pos_comoving = halo_center[cluster_ind, :] ## position in units c * kpc / h

    difpos = np.subtract(coordinates, pos_comoving)
    difpos = (difpos + 0.5 * boxsize) % boxsize - 0.5 * boxsize

    return difpos

def healpix_radial_density_cut(
    pos_xyz: np.ndarray,
    nside: int = 64,
    nbins: int = 30,
    rmin: float | None = None,
    rmax: float | None = None,
    density_thresh: float = 0.0,
    min_counts_per_bin: int = 5,
    min_points_per_pix: int = 50,
    nest: bool = False,
    fill_value: float = np.inf,
):
    """
    Drop points beyond a per-HEALPix-pixel radius where the (per-pixel) radial number density
    falls below `density_thresh`.

    Parameters
    ----------
    pos_xyz : (N,3) array
        Cartesian positions.
    nside : int
        HEALPix NSIDE. Total pixels = 12*nside^2. Increase for finer angular resolution.
    nbins : int
        Number of radial bins (log-spaced).
    rmin, rmax : float or None
        Radial range for binning. If None, computed from data (robust percentiles).
    density_thresh : float
        Threshold on number density n(r) [counts / volume] within each pixel.
        You choose the units via your position units.
    min_counts_per_bin : int
        Ignore bins with fewer than this many points when deciding the cutoff.
    min_points_per_pix : int
        Pixels with fewer points than this are considered too sparse; they get r_cut = fill_value.
    nest : bool
        HEALPix ordering.
    fill_value : float
        r_cut assigned to pixels with too few points or no detected drop below threshold.

    Returns
    -------
    keep_mask : (N,) bool
        True if point is kept.
    r_cut_by_pix : (npix,) float
        Per-pixel cutoff radius.
    pix_id : (N,) int
        Pixel id per point.
    """

    pos_xyz = np.asarray(pos_xyz)
    if pos_xyz.ndim != 2 or pos_xyz.shape[1] != 3:
        raise ValueError("pos_xyz must be shape (N,3)")

    # Convert to spherical coordinates
    x, y, z = pos_xyz[:, 0], pos_xyz[:, 1], pos_xyz[:, 2]
    r = np.sqrt(x*x + y*y + z*z)

    if rmin is None:
        rmin = np.percentile(r[r > 0], 1)
    if rmax is None:
        rmax = np.percentile(r, 99.5)

    if not (rmin > 0 and rmax > rmin):
        raise ValueError(f"Bad rmin/rmax: rmin={rmin}, rmax={rmax}")

    theta = np.arccos(np.clip(z / np.where(r == 0, 1.0, r), -1.0, 1.0))
    phi = np.mod(np.arctan2(y, x), 2*np.pi)

    npix = hp.nside2npix(nside)
    pix_id = hp.ang2pix(nside, theta, phi, nest=nest)

    # Log-spaced radial bins
    edges = np.logspace(np.log10(rmin), np.log10(rmax), nbins + 1)
    shell_vol = (4.0 / 3.0) * np.pi * (edges[1:]**3 - edges[:-1]**3)

    # Sort points by pixel for efficient group processing
    order = np.argsort(pix_id)
    pix_sorted = pix_id[order]
    r_sorted = r[order]

    # Find group boundaries
    uniq_pix, start_idx, counts = np.unique(pix_sorted, return_index=True, return_counts=True)
    end_idx = start_idx + counts

    r_cut_by_pix = np.full(npix, fill_value, dtype=float)

    # Loop over populated pixels
    for p, s, e, npts in zip(uniq_pix, start_idx, end_idx, counts):
        if npts < min_points_per_pix:
            continue

        rp = r_sorted[s:e]
        # Histogram counts in radial bins for this pixel
        hist, _ = np.histogram(rp, bins=edges)

        # Convert to number density per shell
        dens = hist / shell_vol

        # Consider only "reliable" bins
        reliable = hist >= min_counts_per_bin
        if not np.any(reliable):
            continue
        
        below = reliable & (dens < density_thresh)

        if np.any(below):
            # Cut at the *inner edge* of the first bin that goes below threshold
            first_bad = np.argmax(below)  # first True index
            r_cut_by_pix[p] = edges[first_bad]  # inner edge
        else:
            # Never drops below threshold within [rmin,rmax]
            r_cut_by_pix[p] = fill_value

    # Apply per-point radial cut based on its pixel
    r_cut_for_points = r_cut_by_pix[pix_id]
    keep_mask = r <= r_cut_for_points

    return keep_mask, r_cut_by_pix, pix_id

def project_3d_to_2d(positions, velocities, viewing_direction=np.array([0, 0, 1])):
    """
    Project 3D positions and velocities onto a 2D plane perpendicular to the viewing direction.
    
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

def run_dsp(positions_2d, velocity, in_groups, n_sims=1000, Plim_P = 1, Ng_jump=1, Ng_max=None, ddof=1, cluster_name = None):

    Ng_max = int(np.sqrt(len(velocity))) if Ng_max is None else Ng_max

    dsp_results = milaDS.DSp_groups(Xcoor=positions_2d[:, 0], Ycoor=positions_2d[:, 1], Vlos=velocity, Zclus=0, 
                                    nsims=n_sims, Plim_P = Plim_P, Ng_jump=Ng_jump, Ng_max=Ng_max, ddof=ddof, cluster_name = cluster_name)

    dsp_g = np.zeros(positions_2d.shape[0])
    tng_g = np.zeros(positions_2d.shape[0])

    groups = np.unique(in_groups)

    for group in groups:

        group_ind = np.where(group == in_groups)[0]

        if np.isnan(group):
            group_ind = np.where(np.isnan(groups))[0]
            
        if len(group_ind) >= 3 and len(group_ind) < int(np.sqrt(len(velocity))):
            ### 1 represents a subhalo that belongs to a substructure
            tng_g[group_ind] = 1
    
        else:
            ### 2 represents a subhalo that does not belong to a substructure
            tng_g[group_ind] = 2

    sub_grnu, sub_count = np.unique(dsp_results[1][:, 8], return_counts=True)
    sub_grnu_arr = dsp_results[1][:, 8]

    for i in range(len(sub_grnu)):

        group_dsp_arr = np.where(sub_grnu_arr == sub_grnu[i])[0]

        if sub_grnu[i] == -1:                              
            dsp_g[group_dsp_arr] = 2
            continue

        if sub_count[i] >= 3 and sub_count[i] < int(np.sqrt(len(velocity))):
            dsp_g[group_dsp_arr] = 1
    
        else:
            dsp_g[group_dsp_arr] = 2

    NDSp = len(np.where(dsp_g == 1)[0])
    Nreal = len(np.where(tng_g == 1)[0])
    NDSp_real = len(np.where((tng_g == 1) & (dsp_g == 1))[0])

    if Nreal == 0:
        C = np.nan
    else:
        C = NDSp_real / Nreal
    
    if NDSp == 0:
        P = np.nan
    else:
        P = NDSp_real / NDSp

    return dsp_results, C, P

def bootstrap_complteeness_purity(mc_in, pos_in, vel_in, in_groups, n_sims=1000, cluster_name = None):

    ### TNG subgroups

    C_arr, P_arr = np.zeros(mc_in), np.zeros(mc_in)
    tng_g = np.zeros(pos_in.shape[0])

    groups = np.unique(in_groups)

    for group in groups:

        group_ind = np.where(group == in_groups)[0]

        if np.isnan(group):
            group_ind = np.where(np.isnan(groups))[0]
            
        if len(group_ind) > 1 and len(group_ind) < int(np.sqrt(len(velocity))):
            ### 1 represents a subhalo that belongs to a substructure
            tng_g[group_ind] = 1
    
        else:
            ### 2 represents a subhalo that does not belong to a substructure
            tng_g[group_ind] = 2
    
    ### Run DS+ j times

    for j in range(mc_in):

        dsp_g = np.zeros(pos_in.shape[0])

        r_bootstrap = np.random.choice(a = vel_in)
        bool_bootstrap = vel_in != r_bootstrap

        mc_run = milaDS.DSp_groups(Xcoor=pos_in[bool_bootstrap, 0], Ycoor=pos_in[bool_bootstrap, 1], Vlos=vel_in[bool_bootstrap], Zclus=0, nsims=n_sims, Plim_P = 50, Ng_jump=1, cluster_name = cluster_name + str(j))

        ### DS+ subgroups

        sub_grnu, sub_count = np.unique(mc_run[1][:, 8], return_counts=True)
        sub_grnu_arr = mc_run[1][:, 8]

        for i in range(len(sub_grnu)):

            group_dsp_arr = np.where(sub_grnu_arr == sub_grnu[i])[0]

            if sub_count[i] > 1 and sub_count[i] < 30:
                dsp_g[group_dsp_arr] = 1
    
            else:
                dsp_g[group_dsp_arr] = 2


        NDSp = len(np.where(dsp_g == 1)[0])
        Nreal = len(np.where(tng_g == 1)[0])
        NDSp_real = len(np.where((tng_g == 1) & (dsp_g == 1))[0])
        C_arr[j] = NDSp_real / Nreal
        P_arr[j] = NDSp_real / NDSp
    
    return np.nanstd(C_arr), np.nanstd(P_arr)


def dsp_group_finder(dsp_output):

    sub_grnu, sub_count = np.unique(dsp_output[1][:, 8], return_counts=True)
    sub_grnu_arr = dsp_output[1][:, 8]

    return sub_grnu_arr


def Mass_Munari(groups, los_velcocity_arr, h = 0.6774, A_1D_sub = 1199, alpha_sub = 0.365, A_1D_halo = 1095, alpha_halo = 0.336):

    group_num = np.unique(groups)
    subhalo_mass = np.zeros(len(groups))

    for i in range(len(group_num)):

        group_i = np.where(groups == group_num[i])[0]

        if len(group_i) > 1 and len(group_i) < 30 and ~np.isnan(group_num[i]):

            mean_los_velocity_i = np.mean(los_velcocity_arr[group_i])
            los_velocity_disp_i = np.sqrt((1 / (len(group_i) - 1)) * np.sum((los_velcocity_arr[group_i] - mean_los_velocity_i)**2))

            subhalo_mass[group_i] = (los_velocity_disp_i / A_1D_sub)**(1 / alpha_sub) * h 
    
    mean_cluster_velocity = np.mean(los_velcocity_arr)
    los_velocity_disp = np.sqrt((1 / (len(groups) - 1)) * np.sum((los_velcocity_arr - mean_cluster_velocity)**2))
    
    halo_mass = (los_velocity_disp / A_1D_halo)**(1 / alpha_halo) * h 

    return halo_mass, subhalo_mass

def virial_mass_velocity(position_2d, los_velocity, groups):

    G = 6.6743 * 10**-11
    pos_2d = position_2d * 3.086 * 10**19  # from kpc to m
    vel_los = los_velocity * 10**3 # km/s to m/s

    ### Cluster mass

    N = len(pos_2d)
    r_ij = np.zeros((N, N))

    for i in range(N):
        for j in range(i+1, N):
            dist = np.sqrt(np.sum((pos_2d[i, :] - pos_2d[j, :])**2))
            r_ij[i, j] = dist
            r_ij[j, i] = dist 

    i_upper, j_upper = np.triu_indices(N, k=1)
    sum_inverse_r = np.sum(1.0 / r_ij[i_upper, j_upper])

    R_harm = ( (1 / (N * (N - 1))) * sum_inverse_r)**(-1)
    mean_cluster_velocity = np.mean(vel_los)
    vel_los_disp = np.sqrt((1 / (N - 1)) * np.sum((vel_los - mean_cluster_velocity)**2))
    M_cluster = (3 * vel_los_disp**2 * R_harm) / G


    ### Substructure masses

    group_nums = np.unique(groups)
    sub_masses = []
    sub_vel_disp = []

    for k in range(len(group_nums)):

        group_i_ind = np.where(groups == group_nums[k])[0]

        if len(group_i_ind) > 1 and len(group_i_ind) < 30 and ~np.isnan(group_nums[k]):

            N = len(group_i_ind)
            r_ij = np.zeros((N, N))

            for i in range(N):
                for j in range(i+1, N):
                    dist = np.sqrt(np.sum((pos_2d[group_i_ind][i, :] - pos_2d[group_i_ind][j, :])**2))
                    r_ij[i, j] = dist
                    r_ij[j, i] = dist 

            i_upper, j_upper = np.triu_indices(N, k=1)
            sum_inverse_r = np.sum(1.0 / r_ij[i_upper, j_upper])
            R_harm = ( (1 / (N * (N - 1))) * sum_inverse_r)**(-1)

            mean_sub_velocity = np.mean(vel_los[group_i_ind])
            vel_los_disp = np.sqrt((1 / (len(group_i_ind) - 1)) * np.sum((vel_los[group_i_ind] - mean_sub_velocity)**2))
            sub_vel_disp.append(vel_los_disp)

            M_sub = (3 * vel_los_disp**2 * R_harm) / G
            sub_masses.append(M_sub)
    
    sub_masses = np.array(sub_masses) / (1.989 * 10**30) ## Convert from kg to solar masses
    M_cluster = M_cluster / (1.989 * 10**30) ## Convert from kg to solar masses
    sub_vel_disp = np.array(sub_vel_disp) * 10**-3

    return M_cluster, sub_masses, sub_vel_disp


def compute_covariance_3d(positions):
    """
    Compute the 3x3 covariance matrix for a set of 3D points.
    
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
    Compute a simple 3D shape (sphericity) index for the distribution.
    For example, the ratio of the smallest principal axis to the largest (c/a).
    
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

def compute_covariance_2d(positions, velocities, proj_arr):
    """
    Compute the 2x2 covariance matrix for a set of 2D points.
    
    Args:
        positions_2d (numpy.ndarray): Array of shape (N, 2).
    
    Returns:
        numpy.ndarray: 2x2 covariance matrix.
    """

    positions_2d, los_vel = project_3d_to_2d(positions, velocities, proj_arr)

    mean_pos = np.mean(positions_2d, axis=0)
    centered = positions_2d - mean_pos
    
    cov_2d = np.dot(centered.T, centered) / positions_2d.shape[0]
    return cov_2d

def shape_index_2d(positions, velocities, proj_arr):
    """
    Compute a simple 2D shape index for the distribution.
    For example, the ratio of the smaller principal axis to the larger (sqrt(lambda_min / lambda_max)).
    
    Args:
        positions_2d (numpy.ndarray): Array of shape (N, 2).
    
    Returns:
        float: The ratio (minor / major) of the distribution in 2D.
    """
    cov_2d = compute_covariance_2d(positions, velocities, proj_arr)
    eigenvals, _ = np.linalg.eig(cov_2d)
    # Sort eigenvalues: largest to smallest
    sorted_vals = np.sort(eigenvals)[::-1]
    major = np.sqrt(sorted_vals[0])
    minor = np.sqrt(sorted_vals[1])
    
    return minor / major

def compare_3d_2d_shape(positions_3d, velocities_3d, viewing_direction):
    """
    Compare the 3D shape index with the 2D shape index from a projection.
    
    Args:
        positions_3d (numpy.ndarray): Shape (N, 3) for 3D positions.
        velocities_3d (numpy.ndarray): Shape (N, 3) for 3D velocities (used for projection).
        viewing_direction (numpy.ndarray): 1D array of shape (3,) specifying the viewing direction.
    
    Returns:
        tuple: (shape_3d, shape_2d, difference), where 'difference' = shape_2d - shape_3d
    """
    # 3D shape index
    shape_3d, T = shape_index_3d(positions_3d)
    
    # 2D shape index
    shape_2d = shape_index_2d(positions_3d, velocities_3d, viewing_direction)
    
    # Compare 
    difference = shape_2d - shape_3d
    return shape_3d, shape_2d, difference, T


def rotate_to_viewing_frame(positions: np.ndarray,
                            velocities: np.ndarray,
                            viewing_direction: np.ndarray):
    """
    Rotate 3-D positions and velocities into a frame whose +z-axis is
    the given viewing_direction.

    Parameters
    ----------
    positions : (N, 3) array_like
        Original positions.
    velocities : (N, 3) array_like
        Original velocities.
    viewing_direction : (3,) array_like
        Non-zero vector that defines the new coordinate system.

    Returns
    -------
    pos_rot : (N, 3) ndarray
        Positions in the new frame.
    vel_rot : (N, 3) ndarray
        Velocities in the new frame.
    """

    # -- 1. Normalise viewing_direction (w) -----------------------------------
    w = np.asarray(viewing_direction, dtype=np.float64)
    if w.shape != (3,) or not np.isfinite(w).all():
        raise ValueError("viewing_direction must be a finite 3-vector.")
    w /= np.linalg.norm(w)            # unit vector along new z-axis

    # -- 2. Build an orthonormal basis (u, v, w) ------------------------------
    # Choose a helper vector 'a' that is guaranteed not to be parallel to w:
    a = np.zeros(3)
    a[np.argmin(np.abs(w))] = 1.0     # axis with smallest |component|
    u = np.cross(w, a)
    u /= np.linalg.norm(u)            # first axis in the sky-plane
    v = np.cross(w, u)                # second axis, automatically unit

    # Rotation matrix: columns are the basis vectors expressed in the old frame
    R = np.column_stack((u, v, w))    # shape (3, 3), orthonormal

    # -- 3. Rotate positions and velocities -----------------------------------
    pos_rot = positions  @ R
    vel_rot = velocities @ R

    return pos_rot, vel_rot

### Particle Gridding data for coherence analysis

def _prep_grid_shape(ngrid):
    if isinstance(ngrid, int):
        Nx = Ny = Nz = int(ngrid)
    else:
        Nx, Ny, Nz = map(int, ngrid)
    if Nx <= 0 or Ny <= 0 or Nz <= 0:
        raise ValueError("ngrid must be positive")
    return Nx, Ny, Nz

def _filter_inbounds(positions, L):
    x, y, z = positions[:,0], positions[:,1], positions[:,2]
    m = (x >= -L) & (x < L) & (y >= -L) & (y < L) & (z >= -L) & (z < L)
    return m

def _cic_indices_weights_nonperiodic(p_chunk, L, N):
    Nx, Ny, Nz = N
    dx, dy, dz = (2.0*L)/Nx, (2.0*L)/Ny, (2.0*L)/Nz
    gx = (p_chunk[:,0] + L) / dx
    gy = (p_chunk[:,1] + L) / dy
    gz = (p_chunk[:,2] + L) / dz

    ix0 = np.floor(gx).astype(np.int64)
    iy0 = np.floor(gy).astype(np.int64)
    iz0 = np.floor(gz).astype(np.int64)

    fx = gx - ix0
    fy = gy - iy0
    fz = gz - iz0

    ix1 = ix0 + 1
    iy1 = iy0 + 1
    iz1 = iz0 + 1

    return (iz0, iz1), (iy0, iy1), (ix0, ix1), (fz, fy, fx), (Nz, Ny, Nx)

def _masked_add(flat, idx, w, Ntot):
    m = (idx >= 0) & (idx < Ntot)
    if np.any(m):
        np.add.at(flat, idx[m], w[m])

def _accumulate_cic_scalar_nonperiodic(grid, idxz, idxy, idxx, fzfyfx, w):
    Nz, Ny, Nx = grid.shape
    iz0, iz1 = idxz; iy0, iy1 = idxy; ix0, ix1 = idxx
    fz, fy, fx = fzfyfx

    wz0 = 1.0 - fz; wy0 = 1.0 - fy; wx0 = 1.0 - fx
    wz1 = fz;       wy1 = fy;       wx1 = fx

    w000 = wz0 * wy0 * wx0 * w
    w001 = wz0 * wy0 * wx1 * w
    w010 = wz0 * wy1 * wx0 * w
    w011 = wz0 * wy1 * wx1 * w
    w100 = wz1 * wy0 * wx0 * w
    w101 = wz1 * wy0 * wx1 * w
    w110 = wz1 * wy1 * wx0 * w
    w111 = wz1 * wy1 * wx1 * w

    flat = grid.ravel()
    stride_y = Nx
    stride_z = Ny * Nx
    Ntot = flat.size

    idx000 = iz0 * stride_z + iy0 * stride_y + ix0
    idx001 = iz0 * stride_z + iy0 * stride_y + ix1
    idx010 = iz0 * stride_z + iy1 * stride_y + ix0
    idx011 = iz0 * stride_z + iy1 * stride_y + ix1
    idx100 = iz1 * stride_z + iy0 * stride_y + ix0
    idx101 = iz1 * stride_z + iy0 * stride_y + ix1
    idx110 = iz1 * stride_z + iy1 * stride_y + ix0
    idx111 = iz1 * stride_z + iy1 * stride_y + ix1

    mz0 = (iz0 >= 0) & (iz0 < Nz); mz1 = (iz1 >= 0) & (iz1 < Nz)
    my0 = (iy0 >= 0) & (iy0 < Ny); my1 = (iy1 >= 0) & (iy1 < Ny)
    mx0 = (ix0 >= 0) & (ix0 < Nx); mx1 = (ix1 >= 0) & (ix1 < Nx)

    m000 = mz0 & my0 & mx0
    m001 = mz0 & my0 & mx1
    m010 = mz0 & my1 & mx0
    m011 = mz0 & my1 & mx1
    m100 = mz1 & my0 & mx0
    m101 = mz1 & my0 & mx1
    m110 = mz1 & my1 & mx0
    m111 = mz1 & my1 & mx1

    _masked_add(flat, idx000[m000], w000[m000], Ntot)
    _masked_add(flat, idx001[m001], w001[m001], Ntot)
    _masked_add(flat, idx010[m010], w010[m010], Ntot)
    _masked_add(flat, idx011[m011], w011[m011], Ntot)
    _masked_add(flat, idx100[m100], w100[m100], Ntot)
    _masked_add(flat, idx101[m101], w101[m101], Ntot)
    _masked_add(flat, idx110[m110], w110[m110], Ntot)
    _masked_add(flat, idx111[m111], w111[m111], Ntot)

def deposit_cic_scalar(positions, L, ngrid, weights=None, chunksize=1_000_000, dtype=np.float64):
    Nx, Ny, Nz = _prep_grid_shape(ngrid)
    grid = np.zeros((Nz, Ny, Nx), dtype=dtype)

    m = _filter_inbounds(positions, L)
    p = positions[m]
    if weights is None:
        w = np.ones(p.shape[0], dtype=dtype)
    else:
        w_full = np.asarray(weights, dtype=dtype)
        if w_full.shape[0] != positions.shape[0]:
            raise ValueError("weights must match positions length")
        w = w_full[m]

    N = p.shape[0]
    start = 0
    while start < N:
        end = min(start + chunksize, N)
        pc = p[start:end]
        wc = w[start:end]
        idxz, idxy, idxx, fzfyfx, _ = _cic_indices_weights_nonperiodic(pc, L, (Nx, Ny, Nz))
        _accumulate_cic_scalar_nonperiodic(grid, idxz, idxy, idxx, fzfyfx, wc)
        start = end
    return grid

def deposit_cic_velocity(positions, velocities, L, ngrid, mass=None, chunksize=1_000_000, dtype=np.float64):
    Nx, Ny, Nz = _prep_grid_shape(ngrid)
    momx = np.zeros((Nz, Ny, Nx), dtype=dtype)
    momy = np.zeros((Nz, Ny, Nx), dtype=dtype)
    momz = np.zeros((Nz, Ny, Nx), dtype=dtype)
    mgrid = np.zeros((Nz, Ny, Nx), dtype=dtype)

    m = _filter_inbounds(positions, L)
    p = positions[m]
    v = velocities[m]
    if v.shape != (p.shape[0], 3):
        raise ValueError("velocities must be (N,3) matching filtered positions")
    if mass is None:
        w = np.ones(p.shape[0], dtype=dtype)
    else:
        mass = np.asarray(mass, dtype=dtype)
        if mass.shape[0] != positions.shape[0]:
            raise ValueError("mass must match positions length")
        w = mass[m]

    N = p.shape[0]
    start = 0
    while start < N:
        end = min(start + chunksize, N)
        pc = p[start:end]
        vc = v[start:end].astype(dtype, copy=False)
        mc = w[start:end]
        idxz, idxy, idxx, fzfyfx, _ = _cic_indices_weights_nonperiodic(pc, L, (Nx, Ny, Nz))

        _accumulate_cic_scalar_nonperiodic(mgrid, idxz, idxy, idxx, fzfyfx, mc)
        _accumulate_cic_scalar_nonperiodic(momx, idxz, idxy, idxx, fzfyfx, mc * vc[:,0])
        _accumulate_cic_scalar_nonperiodic(momy, idxz, idxy, idxx, fzfyfx, mc * vc[:,1])
        _accumulate_cic_scalar_nonperiodic(momz, idxz, idxy, idxx, fzfyfx, mc * vc[:,2])

        start = end

    with np.errstate(invalid='ignore', divide='ignore'):
        vx = np.where(mgrid > 0, momx / mgrid, 0.0)
        vy = np.where(mgrid > 0, momy / mgrid, 0.0)
        vz = np.where(mgrid > 0, momz / mgrid, 0.0)

    return vx, vy, vz, mgrid

def voxel_size_from_L(L, ngrid):
    Nx, Ny, Nz = _prep_grid_shape(ngrid)
    dx, dy, dz = (2.0*L)/Nx, (2.0*L)/Ny, (2.0*L)/Nz
    # coherence.compute_coherence_3d expects (dz, dy, dx)
    return (dz, dy, dx)


def _vdc(n, base=2):
    """Van der Corput radical inverse sequence in [0,1)."""
    v = np.zeros(n, dtype=np.float64)
    denom = 1.0
    k = np.arange(n, dtype=np.int64)
    while np.any(k > 0):
        denom *= base
        k, rem = divmod(k, base)
        v += rem / denom
    return v

def DSP_Virial_analysis(cluster_number, proj_vector, dsp_sims, bootstrap_mc, bootstrap = False, ngrid_val = 512, L_val = 2150, n_bins = 30):

    ### Grab TNG data
    pos, vel, group, sub_masses_TNG, subhalo_type,h, halo_mass_TNG = get_cluster_props(cluster_number)

    sub_mass_list, sub_veldisp_list, dsp_result_list, sub_Munari_list = [], [], [], []

    shape_3d, T = shape_index_3d(positions = pos)

    ### Coherence analysis code

    #dm_fname = f'/projects/mccleary_group/habjan.e/TNG/Data/TNG_data/5r200_data/dm_within_5r200_{cluster_number}.hdf5'
    #with h5py.File(dm_fname, 'r') as f:
     #   dm_coordinates = f['PartType1']['Coordinates'][:]
      #  dm_velocities = f['PartType1']['Velocities'][:]

    #gas_fname = f'/projects/mccleary_group/habjan.e/TNG/Data/TNG_data/5r200_data/gas_within_5r200_{cluster_number}.hdf5'
    #with h5py.File(gas_fname, 'r') as f:
     #   gas_coordinates = f['PartType0']['Coordinates'][:]
      #  gas_velocities = f['PartType0']['Velocities'][:]
       # gas_masses = f['PartType0']['Masses'][:]
    
    #h = simdata['hubble']
    #r_200_clusters = iapi.getHaloField(field = 'Group_R_Crit200', simulation=sim, snapshot=99, fileName= TNG_data_path+'TNG_data/'+sim+'_Group_R_Crit200', rewriteFile=0)
    #r200 = r_200_clusters[cluster_number] / h
    #pixel = L_val / ngrid_val

    #dm_coords = coord_cm_corr(cluster_ind = cluster_number, coordinates = dm_coordinates) / h
    #mass_dm = np.zeros(dm_coords.shape[0]) + 5.9 * 10**7

    #gas_coords = coord_cm_corr(cluster_ind = cluster_number, coordinates = gas_coordinates) / h
    #mass_gas = (gas_masses * 10**10) / h

    #theta_v_arr = []
    #coh_v_arr = []
    #err_l_v_arr = []
    #err_u_v_arr = []

    for i in range(proj_vector.shape[0]):

        ### Project data to be observation-like
        pos_2d, vel_los = project_3d_to_2d(pos, vel, viewing_direction=proj_vector[i])

        ### Run DS+ and get back purity and completeness 
        dsp_results, C, P = run_dsp(pos_2d, vel_los, group, n_sims=dsp_sims, Plim_P = 1, Ng_jump=1, cluster_name = str(proj_vector[i]))

        ### Bootstrapping on purity and completeness
        if bootstrap:
            C_err, P_err = bootstrap_completeness_purity(mc_in = bootstrap_mc, pos_in = pos_2d, vel_in = vel_los, in_groups = group, 
                                                         n_sims=dsp_sims, cluster_name = str(proj_vector[i]));
        else: 
            C_err, P_err = np.nan, np.nan

        ### Find the DS+ Groups
        dsp_groups = dsp_group_finder(dsp_output = dsp_results)

        ### Find Virial Masses
        halo_mass_Virial, sub_masses_Virial, sub_veldisp_Virial = virial_mass_velocity(position_2d = pos_2d, los_velocity = vel_los, groups = dsp_groups)
        halo_Munari, sub_Munari = Mass_Munari(groups = dsp_groups, los_velcocity_arr = vel_los)

        shape_2d = shape_index_2d(positions = pos, velocities = vel, proj_arr = proj_vector[i])
        shape_diff = shape_2d - shape_3d

        ### Coherence analysis for projection
        #data_mask = np.ones((ngrid_val, ngrid_val),dtype=float)
        #dm_coords_ro, _ = rotate_to_viewing_frame(positions = dm_coords, velocities = np.empty_like(dm_coords), viewing_direction = proj_vector[i])
        #dm_cube = deposit_cic_scalar(positions = dm_coords_ro, L = L_val, ngrid = (ngrid_val, ngrid_val, ngrid_val), weights=mass_dm)
        #dm_2d = np.nansum(dm_cube, axis = 2)

        #gas_coords_ro, _ = rotate_to_viewing_frame(positions = gas_coords, velocities = np.empty_like(gas_coords), viewing_direction = proj_vector[i])
        #gas_cube = deposit_cic_scalar(positions = gas_coords_ro, L = L_val, ngrid = (ngrid_val, ngrid_val, ngrid_val), weights=mass_gas)
        #gas_2d = np.nansum(gas_cube, axis = 2)

        ### Angular binning
        #tet_1grid = Full_Fourier_analysis_code.make_theta_binning(
         #   dm_2d,        
          #  pixel_size=pixel,
           # nbins=n_bins
            #)
        
        ### Power spectra
        #sample_size= ngrid_val * ngrid_val

        #Fluctuation maps
        #image_mass = np.nan_to_num(dm_2d, nan=0.0)
        #image_gas = np.nan_to_num(gas_2d, nan=0.0)
        #average_mass = np.average(image_mass)
        #average_gas = np.average(image_gas)   
        #fluc_mass = (image_mass-average_mass)    
        #fluc_gas = (image_gas-average_gas)

        #windowed_mass = Full_Fourier_analysis_code.hann_window_power_spectrum(fluc_mass)
        #windowed_gas = Full_Fourier_analysis_code.hann_window_power_spectrum(fluc_gas)

        #grad=0
        #unit=0

        #k_p, pairs, amp, power, sig_p = Full_Fourier_analysis_code.auto_power_obs(windowed_mass, data_mask, tet_1grid, pixel, grad, unit, outfile = None, writefits = None )
        #k_p2, pairs2, amp2, power2, sig_p2 = Full_Fourier_analysis_code.auto_power_obs(windowed_gas, data_mask, tet_1grid, pixel, grad, unit, outfile = None, writefits = None )

        #power_cross, sig_p_cross = Full_Fourier_analysis_code.cross_power(windowed_mass, data_mask, amp, amp2, tet_1grid, pixel, unit)
        #c_ratio, err_l, err_u = Full_Fourier_analysis_code.full_coherence(power_cross, sig_p_cross, power, sig_p, power2, sig_p2, sample_size)

        #theta = 1.0 / k_p
        #coh_lower = err_l
        #coh_upper = err_u

        #valid = (
         #   np.isfinite(theta) &
          #  np.isfinite(c_ratio) &
           # np.isfinite(err_l) &
         #   np.isfinite(err_u) &
          #  (c_ratio >= 0)
           # )

        #s_cr, sigma_scr, theta_cr, sigma_theta = Full_Fourier_analysis_code.coherence_length_single(
         #   c_ratio[valid],
          #  coh_upper[valid],
           # coh_lower[valid],
         #   theta[valid],
         #   r200
          #  )

        if i == 0:

            df = pd.DataFrame({
                "Cluster Index": [cluster_number],
                "Projection x-Direction": [proj_vector[i,0]],
                "Projection y-Direction": [proj_vector[i,1]],
                "Projection z-Direction": [proj_vector[i,2]],
                "Completeness": [C],
                "Completeness Uncertainty": [C_err],
                "Purity": [P],
                "Purity Uncertainty": [P_err],
                "Halo Mass Harmonic": [halo_mass_Virial],
                "Halo Mass Munari": [halo_Munari],
                "3D shape": [shape_3d],
                "2D shape": [shape_2d],
                "Shape difference": [shape_diff],
                "Triaxiality": [T],
         #       "Coherence Length": [s_cr],
          #      "Coherence Length Uncertainty": [sigma_scr]
            })
        
        else: 

            df_new = pd.DataFrame({
                "Cluster Index": [cluster_number],
                "Projection x-Direction": [proj_vector[i,0]],
                "Projection y-Direction": [proj_vector[i,1]],
                "Projection z-Direction": [proj_vector[i,2]],
                "Completeness": [C],
                "Completeness Uncertainty": [C_err],
                "Purity": [P],
                "Purity Uncertainty": [P_err],
                "Halo Mass Harmonic": [halo_mass_Virial],
                "Halo Mass Munari": [halo_Munari],
                "3D shape": [shape_3d],
                "2D shape": [shape_2d],
                "Shape difference": [shape_diff],
                "Triaxiality": [T],
             #   "Coherence Length": [s_cr],
              #  "Coherence Length Uncertainty": [sigma_scr]
            })

            df = pd.concat([df, df_new], ignore_index=True)

        sub_mass_list.append(sub_masses_Virial), sub_veldisp_list.append(sub_veldisp_Virial)
        dsp_result_list.append(dsp_results), sub_Munari_list.append(sub_Munari)
      #  theta_v_arr.append(theta[valid] / r200)
      #  coh_v_arr.append(c_ratio[valid])
       # err_l_v_arr.append(np.clip(err_l[valid], 0.0, 1.0))
        #err_u_v_arr.append(np.clip(err_u[valid], 0.0, 1.0))

    return dsp_result_list, sub_mass_list, sub_veldisp_list, sub_Munari_list, df #, theta_v_arr, coh_v_arr, err_l_v_arr, err_u_v_arr, df

def bright_distinct_colors(n=100, s=0.95, v_hi=0.95, v_lo=0.80, method="vdc", h0=0.0):
    """
    Generate n bright, easy-to-distinguish colors as hex strings (matplotlib-friendly).

    method:
      - "vdc": low-discrepancy hue ordering (very good separation for consecutive colors)
      - "golden": golden-ratio stepping (also good)
      - "uniform": evenly spaced hues in order (NOT recommended for categorical use)
    """
    if method == "vdc":
        h = (h0 + _vdc(n, base=2)) % 1.0
    elif method == "golden":
        phi = 0.6180339887498949
        h = (h0 + np.arange(n) * phi) % 1.0
    elif method == "uniform":
        h = (h0 + np.arange(n) / n) % 1.0
    else:
        raise ValueError("method must be one of: 'vdc', 'golden', 'uniform'")

    # Two bright "rings" in value to reduce near-neighbor confusion (still bright).
    v = np.where((np.arange(n) % 2) == 0, v_hi, v_lo)

    # HSV -> RGB (vectorized)
    k = np.floor(h * 6).astype(int)
    f = h * 6 - k
    p = v * (1 - s)
    q = v * (1 - s * f)
    tt = v * (1 - s * (1 - f))
    k = k % 6

    r = np.empty(n); g = np.empty(n); b = np.empty(n)

    m = (k == 0); r[m], g[m], b[m] = v[m],  tt[m], p[m]
    m = (k == 1); r[m], g[m], b[m] = q[m],  v[m],  p[m]
    m = (k == 2); r[m], g[m], b[m] = p[m],  v[m],  tt[m]
    m = (k == 3); r[m], g[m], b[m] = p[m],  q[m],  v[m]
    m = (k == 4); r[m], g[m], b[m] = tt[m], p[m],  v[m]
    m = (k == 5); r[m], g[m], b[m] = v[m],  p[m],  q[m]

    rgb255 = np.clip(np.round(np.stack([r, g, b], axis=1) * 255), 0, 255).astype(np.uint8)
    return np.array([f"#{R:02X}{G:02X}{B:02X}" for R, G, B in rgb255], dtype=object)


def _as_int_labels_with_nan_bg(arr: np.ndarray, *, bg_label: int = -1) -> np.ndarray:
    """
    Convert labels to int and map NaNs -> bg_label.
    """
    a = np.asarray(arr)
    out = np.full(a.shape, bg_label, dtype=np.int64)
    m = np.isfinite(a)
    out[m] = a[m].astype(np.int64)
    return out


def _as_int_labels(arr: np.ndarray) -> np.ndarray:
    """
    Convert labels to int, mapping NaNs -> -1 (only used when caller intends to handle bg separately).
    """
    a = np.asarray(arr)
    out = np.full(a.shape, -1, dtype=np.int64)
    m = np.isfinite(a)
    out[m] = a[m].astype(np.int64)
    return out


def _map_ds_background(dsp_row: np.ndarray, *, ds_bg_label: int = -1, unified_bg: int = -1) -> np.ndarray:
    """
    Convert DS+ labels to int; map NaNs -> unified_bg and ds_bg_label -> unified_bg.
    """
    x = np.asarray(dsp_row)
    out = np.full(x.shape, unified_bg, dtype=np.int64)
    m = np.isfinite(x)
    out[m] = x[m].astype(np.int64)
    out[out == ds_bg_label] = unified_bg
    return out


def _comb2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.int64)
    return x * (x - 1) // 2


def _contingency(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Contingency matrix for integer labels (no ignoring here).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    t_ids, t_inv = np.unique(y_true, return_inverse=True)
    p_ids, p_inv = np.unique(y_pred, return_inverse=True)

    M = np.zeros((t_ids.size, p_ids.size), dtype=np.int64)
    np.add.at(M, (t_inv, p_inv), 1)
    return M


def _apply_background_policy(
    rs: np.ndarray,
    ds: np.ndarray,
    *,
    include_rs_bg: bool,
    include_ds_bg: bool,
    bg_label: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns filtered label vectors according to inclusion flags.
    If include_*_bg is False, galaxies with that background label are removed.
    """
    rs = np.asarray(rs, dtype=np.int64)
    ds = np.asarray(ds, dtype=np.int64)
    if rs.shape != ds.shape:
        raise ValueError("rs and ds must have same shape.")

    keep = np.ones(rs.shape, dtype=bool)
    if not include_rs_bg:
        keep &= (rs != bg_label)
    if not include_ds_bg:
        keep &= (ds != bg_label)

    return rs[keep], ds[keep]

def adjusted_rand_index(
    rs_labels: np.ndarray,
    ds_labels: np.ndarray,
    *,
    include_rs_bg: bool,
    include_ds_bg: bool,
    bg_label: int = -1,
) -> float:
    """
    ARI computed after applying background inclusion policy.
    Background is treated as label == bg_label.

    If you exclude background on one/both sides, galaxies that are background
    according to the excluded side are removed before ARI is computed.
    """
    rs_f, ds_f = _apply_background_policy(
        rs_labels, ds_labels,
        include_rs_bg=include_rs_bg,
        include_ds_bg=include_ds_bg,
        bg_label=bg_label,
    )
    n = rs_f.size
    if n < 2:
        return np.nan

    M = _contingency(rs_f, ds_f)

    sum_comb = _comb2(M).sum()
    row = M.sum(axis=1)
    col = M.sum(axis=0)
    sum_row = _comb2(row).sum()
    sum_col = _comb2(col).sum()
    total = _comb2(n)
    if total == 0:
        return np.nan

    expected = (sum_row * sum_col) / total
    max_index = 0.5 * (sum_row + sum_col)
    denom = max_index - expected
    if denom == 0:
        return 1.0 if sum_comb == expected else 0.0
    return float((sum_comb - expected) / denom)


def fragmentation_per_rockstar_subhalo(
    rs_labels: np.ndarray,
    ds_labels: np.ndarray,
    *,
    include_rs_bg: bool,
    include_ds_bg: bool,
    bg_label: int = -1,
    return_counts: bool = False,
) -> tuple[np.ndarray, ...]:
    """
    Compute f_a^frag for each real ROCKSTAR subhalo a.

    Implementation:
      - Apply galaxy filtering based on inclusion flags:
          if include_rs_bg=False: drop galaxies with rs==bg_label
          if include_ds_bg=False: drop galaxies with ds==bg_label
      - Iterate only over real ROCKSTAR labels (bg_label is always skipped — it
        is not a subhalo). For each such label a, N_a is the count of remaining
        galaxies with rs==a.
      - Best overlap is max_b M_ab restricted to real DS+ groups: bg_label is
        never eligible to be the dominant group, since DS+ losing rs subhalo
        members to background is a failure, not a "best match".
      - f_a = 1 - best_overlap / N_a; if no rs-a member is in any real DS+
        group then best_overlap = 0 and f_a = 1.0.

    Returns
    -------
    f_frag : (K,) fragmentation fractions (one per real ROCKSTAR subhalo)
    rs_ids : (K,) ROCKSTAR label ids aligned with f_frag (bg_label excluded)
    max_b_Mab : (K,) best overlaps max_b M_ab aligned with f_frag; only
                returned when return_counts=True
    """
    rs_f, ds_f = _apply_background_policy(
        rs_labels, ds_labels,
        include_rs_bg=include_rs_bg,
        include_ds_bg=include_ds_bg,
        bg_label=bg_label,
    )

    if rs_f.size == 0:
        empty = (np.array([], dtype=float), np.array([], dtype=np.int64))
        return empty + (np.array([], dtype=np.int64),) if return_counts else empty

    rs_ids_all = np.unique(rs_f)
    rs_ids = rs_ids_all[rs_ids_all != bg_label]
    f = np.full(rs_ids.shape, np.nan, dtype=float)
    max_b_Mab = np.zeros(rs_ids.shape, dtype=np.int64)

    for i, a in enumerate(rs_ids):
        m = (rs_f == a)
        N_a = int(m.sum())
        if N_a == 0:
            continue

        # Overlap counts with DS+ labels; bg is never eligible to be the max.
        uniq, cnt = np.unique(ds_f[m], return_counts=True)
        real = uniq != bg_label
        best = int(cnt[real].max()) if real.any() else 0
        f[i] = 1.0 - best / N_a
        max_b_Mab[i] = best

    if return_counts:
        return f, rs_ids, max_b_Mab
    return f, rs_ids

def merging_per_ds_group(
    rs_labels: np.ndarray,
    ds_labels: np.ndarray,
    *,
    include_rs_bg: bool,
    include_ds_bg: bool,
    bg_label: int = -1,
    return_counts: bool = False,
) -> tuple[np.ndarray, ...]:
    """
    Compute f_b^merge for each real DS+ group b.

    Implementation:
      - Apply galaxy filtering based on inclusion flags:
          if include_rs_bg=False: drop galaxies with rs==bg_label
          if include_ds_bg=False: drop galaxies with ds==bg_label
      - Iterate only over real DS+ labels (bg_label is always skipped — it is
        not a detected group). For each such label b, Nhat_b is the count of
        remaining galaxies with ds==b.
      - Dominant true label is max_a M_ab restricted to real ROCKSTAR
        subhalos: bg_label is never eligible to be the dominant true label,
        since DS+ wrapping rs-bg galaxies into a group is a contamination, not
        a "match".
      - f_b = 1 - dominant / Nhat_b; if no DS+ group b member is in any real
        rs subhalo then dominant = 0 and f_b = 1.0.

    Returns
    -------
    f_merge : (G,) merging fractions (one per real DS+ group)
    ds_ids  : (G,) DS+ label ids aligned with f_merge (bg_label excluded)
    max_a_Mab : (G,) dominant overlaps max_a M_ab aligned with f_merge; only
                returned when return_counts=True
    """
    rs_f, ds_f = _apply_background_policy(
        rs_labels, ds_labels,
        include_rs_bg=include_rs_bg,
        include_ds_bg=include_ds_bg,
        bg_label=bg_label,
    )

    if ds_f.size == 0:
        empty = (np.array([], dtype=float), np.array([], dtype=np.int64))
        return empty + (np.array([], dtype=np.int64),) if return_counts else empty

    ds_ids_all = np.unique(ds_f)
    ds_ids = ds_ids_all[ds_ids_all != bg_label]
    f = np.full(ds_ids.shape, np.nan, dtype=float)
    max_a_Mab = np.zeros(ds_ids.shape, dtype=np.int64)

    for j, b in enumerate(ds_ids):
        m = (ds_f == b)
        Nhat_b = int(m.sum())
        if Nhat_b == 0:
            continue

        uniq, cnt = np.unique(rs_f[m], return_counts=True)
        real = uniq != bg_label
        dom = int(cnt[real].max()) if real.any() else 0
        f[j] = 1.0 - dom / Nhat_b
        max_a_Mab[j] = dom

    if return_counts:
        return f, ds_ids, max_a_Mab
    return f, ds_ids

def evaluate_dsplus_runs(
    dsp_groups: np.ndarray,
    rockstar_group: np.ndarray,
    *,
    ds_bg_label: int = -1,
    rockstar_bg_is_nan: bool = True,
    bg_label: int = -1,

    # ARI background inclusion flags
    ari_include_rs_bg: bool = True,
    ari_include_ds_bg: bool = True,

    # Fragmentation background inclusion flags
    frag_include_rs_bg: bool = False,
    frag_include_ds_bg: bool = True,

    # Merging background inclusion flags
    merge_include_rs_bg: bool = False,
    merge_include_ds_bg: bool = False,
) -> dict:
    """
    Evaluate many DS+ runs (R, N) against one ROCKSTAR labeling (N,).

    Returns
    -------
    dict with:
      - ari: (R,)
      - frag: list length R, each entry (K_r,) fragmentation fractions
      - frag_rs_ids: list length R, each entry (K_r,) ROCKSTAR ids corresponding to frag[r]
      - merge: list length R, each entry (G_r,) merging fractions
      - merge_ds_ids: list length R, each entry (G_r,) DS+ ids corresponding to merge[r]
    """
    dsp_groups = np.asarray(dsp_groups)
    if dsp_groups.ndim != 2:
        raise ValueError("dsp_groups must have shape (R, N).")
    R, N = dsp_groups.shape

    # Map ROCKSTAR
    if rockstar_bg_is_nan:
        rs = _as_int_labels_with_nan_bg(rockstar_group, bg_label=bg_label)
    else:
        rs = np.asarray(rockstar_group, dtype=np.int64)

    ari = np.full(R, np.nan, dtype=float)
    frag_list, frag_ids_list = [], []
    merge_list, merge_ids_list = [], []

    for r in range(R):
        ds = _map_ds_background(dsp_groups[r], ds_bg_label=ds_bg_label, unified_bg=bg_label)

        ari[r] = adjusted_rand_index(
            rs, ds,
            include_rs_bg=ari_include_rs_bg,
            include_ds_bg=ari_include_ds_bg,
            bg_label=bg_label,
        )

        f_frag, rs_ids = fragmentation_per_rockstar_subhalo(
            rs, ds,
            include_rs_bg=frag_include_rs_bg,
            include_ds_bg=frag_include_ds_bg,
            bg_label=bg_label,
        )
        frag_list.append(f_frag)
        frag_ids_list.append(rs_ids)

        f_merge, ds_ids = merging_per_ds_group(
            rs, ds,
            include_rs_bg=merge_include_rs_bg,
            include_ds_bg=merge_include_ds_bg,
            bg_label=bg_label,
        )
        merge_list.append(f_merge)
        merge_ids_list.append(ds_ids)

    return {
        "ari": ari,
        "frag": frag_list,
        "frag_rs_ids": frag_ids_list,
        "merge": merge_list,
        "merge_ds_ids": merge_ids_list,
    }