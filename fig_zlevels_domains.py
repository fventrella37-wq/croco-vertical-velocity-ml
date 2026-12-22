# Figure 1 of the paper: (a) fixed z-levels, (b) the three domains on the CROCO
# bathymetry (same data, boxes and colours as notebook_nuredduna.ipynb, Section 7c).
# All text 8 pt at printed size (full text width). The bathymetry field of panel (b)
# is drawn as an image at 600 dpi; text and lines are vector graphics.

import netCDF4
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import agu_style
from paths import WORKDIR, FIGDIR   # input/output folders, see paths.py

agu_style.apply()                   # common style, all text 8 pt


# --- grid: coordinates, bathymetry and land mask ---
with netCDF4.Dataset(f'{WORKDIR}/grd_alb500sm.nc') as g:
    lon_g = np.asarray(g['lon_rho'][:])
    lat_g = np.asarray(g['lat_rho'][:])
    h_g = np.asarray(g['h'][:], float)
    mask_g = np.asarray(g['mask_rho'][:])
h = h_g[1:-1, 1:-1]   # inner rho points, as in xcroco

# --- fixed z-levels: depths of the sigma levels in the deepest column ---
with netCDF4.Dataset(f'{WORKDIR}/croco_avg.0656.nc') as d:
    hc = float(d.hc)
    sc = np.asarray(d.sc_r, float)
    cs = np.asarray(d.Cs_r, float)
    j, i = np.unravel_index(np.nanargmax(h), h.shape)
    z0 = float(d['zeta'][0, j + 1, i + 1])
Hd = h[j, i]
Z = np.sort(z0 + (z0 + Hd) * (hc * sc + Hd * cs) / (hc + Hd))[::-1]
print(len(Z), round(Z[0], 2), round(Z[-1], 1))

h_ocean = np.where(mask_g > 0, h_g, np.nan)

# --- the three domains: name, longitude range, latitude range, colour ---
DOMAINS = [('South-West Mediterranean (training)', (0.40, 2.00), (36.90, 38.30), 'lime'),
           ('Alboran (validation)', (-3.60, -2.20), (35.70, 36.40), 'red'),
           ('Transition region (validation)', (-1.50, -0.20), (36.40, 37.40), 'magenta')]

# --- figure ---
W = agu_style.TEXTWIDTH_IN
H = 2.75
fig = plt.figure(figsize=(W, H))

# --- (a) fixed z-levels ---
axa = fig.add_axes([0.135, 0.30, 0.12, 0.64])
for z in Z:
    axa.axhline(z, color='tab:blue', lw=0.45)
axa.set_ylim(-3050, 60)
axa.set_xticks([])
axa.set_ylabel('Depth (m)')

# --- (b) domains on the bathymetry ---
axb = fig.add_axes([0.385, 0.30, 0.485, 0.64])
pc = axb.pcolormesh(lon_g, lat_g, h_ocean, shading='auto', cmap='Blues_r', rasterized=True)
for label, (lo0, lo1), (la0, la1), col in DOMAINS:
    axb.add_patch(Rectangle((lo0, la0), lo1 - lo0, la1 - la0, fill=False, edgecolor=col, lw=1.4, label=label))

axb.set_xlabel('Longitude')
axb.set_ylabel('Latitude')
fig.legend(*axb.get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False, handlelength=1.4,
           columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))

cax = fig.add_axes([0.885, 0.30, 0.015, 0.64])
fig.colorbar(pc, cax=cax, label='Depth (m)')

# --- panel letters ---
fig.text(0.005, 0.955, '(a)')
fig.text(0.305, 0.955, '(b)')

fig.savefig(f'{FIGDIR}/zlevels_domains.pdf', dpi=600)
fig.savefig(f'{FIGDIR}/zlevels_domains.png', dpi=300)
print('saved')
