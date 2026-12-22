# Reproduce the notebook preprocessing (xcroco) for the three domains with h5py + numpy,
# for Figures 4, 5 and 7. Output: npz with U, V at k=2, W at levels 2..17 and at all the levels
# down to 400 m, and hbl, per domain.

import os

import h5py
import numpy as np

from paths import WORKDIR, CACHE   # input/output folders, see paths.py


# --- input files ---
f = h5py.File(f'{WORKDIR}/croco_avg.0656.nc', 'r')
g = h5py.File(f'{WORKDIR}/grd_alb500sm.nc', 'r')

# parameters of the sigma coordinate (global attributes of the output file)
A = f.attrs
hc = float(np.ravel(A['hc'])[0])
sc_r = np.ravel(A['sc_r']).astype(float)
Cs_r = np.ravel(A['Cs_r']).astype(float)
sc_w = np.ravel(A['sc_w']).astype(float)
Cs_w = np.ravel(A['Cs_w']).astype(float)

# time index and fields on the inner rho points (as in xcroco)
T = 0
lat = g['lat_rho'][1:-1, 1:-1]
lon = g['lon_rho'][1:-1, 1:-1]
h = g['h'][1:-1, 1:-1]
zeta_full = f['zeta'][T, 1:-1, 1:-1].astype(float)


def zcoord(hh, zz, sc, cs):
    """Depth (m) of the sigma levels for bathymetry hh and free surface zz (CROCO Vtransform = 2)."""
    z0 = (hc * sc[:, None, None] + np.abs(hh)[None] * cs[:, None, None]) / (hc + np.abs(hh)[None])
    return z0 * (zz + hh)[None] + zz[None]


# --- fixed z-levels: depths of the sigma levels in the deepest column (k = 0 at the surface) ---
jd, idd = np.unravel_index(np.nanargmax(h), h.shape)
Z = np.sort(zcoord(h[jd:jd + 1, idd:idd + 1], zeta_full[jd:jd + 1, idd:idd + 1], sc_r, Cs_r)[:, 0, 0])  # bottom->surface
ZL = Z[::-1]   # k=0 surface
print('deep', jd, idd, 'Z_LEVELS k=2..17:', np.round(ZL[2:18], 2))

# --- levels used by the models, and all the levels down to 400 m ---
KS = list(range(2, 18))
KALL = [k for k in range(len(ZL)) if -ZL[k] <= 400.0]
print('levels to 400 m:', len(KALL))


def interp_col(src_z, src_v, targets):
    """Linear interpolation along axis 0 of every column onto the depths targets; NaN outside the column."""
    nz, ny, nx = src_z.shape
    out = np.full((len(targets), ny, nx), np.nan)
    for t, zt in enumerate(targets):
        # index of first level with z >= zt (z increasing with index)
        k = (src_z < zt).sum(0)
        ok = (k > 0) & (k < nz)

        # the two levels around zt
        kk = np.clip(k, 1, nz - 1)
        z0 = np.take_along_axis(src_z, (kk - 1)[None], 0)[0]
        z1 = np.take_along_axis(src_z, kk[None], 0)[0]
        v0 = np.take_along_axis(src_v, (kk - 1)[None], 0)[0]
        v1 = np.take_along_axis(src_v, kk[None], 0)[0]

        r = (zt - z0) / (z1 - z0)
        o = v0 + r * (v1 - v0)
        o[~ok] = np.nan
        out[t] = o
    return out


# --- fields on the fixed levels, region by region (lon_min, lon_max, lat_min, lat_max) ---
boxes = {'IB': (0.40, 2.00, 36.90, 38.30),       # training region
         'NA': (-3.60, -2.20, 35.70, 36.40),     # Alboran
         'AG': (-1.50, -0.20, 36.40, 37.40)}     # transition region

res = {'Z_LEVELS': ZL}
for nm, (a, b, c, d) in boxes.items():
    # index box that contains the region
    m = (lat >= c) & (lat <= d) & (lon >= a) & (lon <= b)
    jj, ii = np.where(m)
    j0, j1, i0, i1 = jj.min(), jj.max() + 1, ii.min(), ii.max() + 1
    J0, J1, I0, I1 = j0 + 1, j1 + 1, i0 + 1, i1 + 1          # same box in the file (inner index + 1)

    # u, v averaged onto the rho points; w is already there
    uf = f['u'][T, :, J0:J1, I0 - 1:I1].astype(float)        # u_file[i-1], u_file[i] around rho file i
    vf = f['v'][T, :, J0 - 1:J1, I0:I1].astype(float)
    u = 0.5 * (uf[:, :, :-1] + uf[:, :, 1:])
    v = 0.5 * (vf[:, :-1, :] + vf[:, 1:, :])
    w = f['w'][T, :, J0:J1, I0:I1].astype(float)

    # depths of the sigma levels (r: u and v, w: w)
    hh = h[j0:j1, i0:i1]
    zz = zeta_full[j0:j1, i0:i1]
    zr = zcoord(hh, zz, sc_r, Cs_r)
    zw = zcoord(hh, zz, sc_w, Cs_w)

    # interpolation onto the fixed levels
    U = interp_col(zr, u, [ZL[2]])[0]
    V = interp_col(zr, v, [ZL[2]])[0]
    W = interp_col(zw, w, ZL[KS])
    WA = interp_col(zw, w, ZL[KALL])
    WA[:, ~m[j0:j1, i0:i1]] = np.nan

    # boundary-layer depth
    hb = np.abs(f['hbl'][T, J0:J1, I0:I1].astype(float))
    res[nm + '_hbl'] = np.where(m[j0:j1, i0:i1], hb, np.nan)
    res[nm + '_WA'] = WA

    # points of the box outside the region
    mk = ~m[j0:j1, i0:i1]
    U[mk] = np.nan
    V[mk] = np.nan
    W[:, mk] = np.nan

    res[nm + '_U'] = U
    res[nm + '_V'] = V
    res[nm + '_W'] = W
    res[nm + '_lat'] = lat[j0:j1, i0:i1]
    res[nm + '_lon'] = lon[j0:j1, i0:i1]

    print(nm, U.shape, 'valid', np.isfinite(U).sum())

# --- output ---
np.savez_compressed(os.path.join(CACHE, 'prep2.npz'), **res)
print('saved')
