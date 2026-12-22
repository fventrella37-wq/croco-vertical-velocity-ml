"""Predictions of the trained FiLM network on the two validation regions.

Applies the final weights of seed 261 (cnn_seeds_film/seed_261/model_final.pt) to the
(u, v) stencils of Alboran and Algerian (the transition domain of the paper) at the levels
k = 2, 7, 12, 17. Nothing is trained: it repeats the prediction step of
notebook_nuredduna_seeds.ipynb in numpy, so that PyTorch and xcroco are not needed.
The R2 printed for each level must match the value stored in result.json.

Input : CACHE/prep.npz (written by prep.py) and cnn_seeds_film/seed_261/.
Output: CACHE/pred.npz, the maps of predicted w drawn by fig_val_maps_agu.py FiLM (Figure 9).
"""

import collections
import json
import os
import pickle
import zipfile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from paths import WORKDIR, CACHE   # input/output folders, see paths.py

D = os.path.join(WORKDIR, 'cnn_seeds_film/seed_261')


# --- weights of the trained network ---
def load_pt(path):
    """Reads a PyTorch state_dict (zip archive with a pickle) without PyTorch."""
    z = zipfile.ZipFile(path)
    names = z.namelist()
    root = names[0].split('/')[0]

    class Storage:
        def __init__(s, key, dtype):
            s.key = key
            s.dtype = dtype

    def _rebuild_tensor_v2(storage, offset, size, stride, *a):
        buf = np.frombuffer(z.read(f'{root}/data/{storage.key}'), dtype=storage.dtype)
        arr = np.lib.stride_tricks.as_strided(buf[offset:], shape=tuple(size), strides=tuple(s * buf.itemsize for s in stride))
        return np.array(arr)

    DT = {'FloatStorage': np.float32, 'DoubleStorage': np.float64, 'LongStorage': np.int64}

    class U(pickle.Unpickler):
        def find_class(s, mod, name):
            if name == '_rebuild_tensor_v2':
                return _rebuild_tensor_v2
            if name == 'OrderedDict':
                return collections.OrderedDict
            if name in DT:
                return name
            return super().find_class(mod, name)

        def persistent_load(s, pid):
            _, stype, key, loc, numel = pid
            return Storage(key, DT[stype if isinstance(stype, str) else stype])

    return U(z.open(f'{root}/data.pkl')).load()


sd = load_pt(f'{D}/model_final.pt')
print({k: v.shape for k, v in sd.items()})


# --- the FiLM network in numpy (same operations as the PyTorch class, without dropout) ---
def conv2d(x, W, b, pad):
    """2D convolution with a 3x3 kernel and zero padding pad."""
    if pad:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    win = sliding_window_view(x, (3, 3), axis=(2, 3))          # B,C,H,W,3,3
    return np.einsum('bchwij,ocij->bohw', win, W, optimize=True) + b[None, :, None, None]


def relu(a):
    return np.maximum(a, 0)


def predict(P, zs):
    """Standardized w for the standardized stencils P (B, 2, 7, 7) and depths zs (B,)."""
    # conv1
    h = relu(conv2d(P, sd['conv1.weight'], sd['conv1.bias'], 1))

    # FiLM: gamma(z) * h + beta(z)
    gb = zs[:, None] * sd['film1.to_gamma_beta.weight'][:, 0][None] + sd['film1.to_gamma_beta.bias'][None]
    g, b = gb[:, :8], gb[:, 8:]
    h = g[:, :, None, None] * h + b[:, :, None, None]

    # conv2
    h = relu(conv2d(h, sd['conv2.weight'], sd['conv2.bias'], 0))

    # fully connected head
    f = h.reshape(len(h), -1)
    f = relu(f @ sd['fc.0.weight'].T + sd['fc.0.bias'])
    return (f @ sd['fc.3.weight'].T + sd['fc.3.bias'])[:, 0]


# --- stencils ---
d = np.load(os.path.join(CACHE, 'prep.npz'))
ZL = d['Z_LEVELS']
KS = list(range(2, 18))
r = 3


def patches(U, V, W):
    """Stencils of (u, v) without land points, w at their centres, and indices of the centres."""
    uw = sliding_window_view(U, (7, 7))
    vw = sliding_window_view(V, (7, 7))
    ok = ~np.isnan(uw).any((2, 3)) & ~np.isnan(vw).any((2, 3))
    jj, ii = np.where(ok)
    P = np.stack([uw[jj, ii], vw[jj, ii]], 1)
    cj, ci = jj + r, ii + r
    return P, W[:, cj, ci].T, cj, ci


# --- standardization, from the training region ---
Pib, Yib, _, _ = patches(d['IB_U'], d['IB_V'], d['IB_W'])
mu, su = Pib[:, 0].mean(), Pib[:, 0].std()
mv, sv = Pib[:, 1].mean(), Pib[:, 1].std()
zl = ZL[KS]
mz, sz = zl.mean(), zl.std()
mw = np.array([np.nanmean(Yib[:, t]) for t in range(16)])
sw = np.array([np.nanstd(Yib[:, t]) for t in range(16)]) + 1e-10
print('IB patches', len(Pib))

# --- predictions on the two validation regions ---
ref = json.load(open(f'{D}/result.json'))['r2_final']
out = {}
for nm, key in [('NA', 'Alboran'), ('AG', 'Algerian')]:
    P, Y, cj, ci = patches(d[nm + '_U'], d[nm + '_V'], d[nm + '_W'])
    Ps = P.astype(np.float32).copy()
    Ps[:, 0] = (P[:, 0] - mu) / su
    Ps[:, 1] = (P[:, 1] - mv) / sv
    print(nm, 'patches', len(P))

    for k in [2, 7, 12, 17]:
        t = k - 2
        idx = np.where(~np.isnan(Y[:, t]))[0]
        zs = np.full(len(idx), (ZL[k] - mz) / sz)

        # prediction in batches of 4096 stencils, converted back to m/s
        yp = np.concatenate([predict(Ps[idx[s:s + 4096]].astype(np.float64), zs[s:s + 4096])
                             for s in range(0, len(idx), 4096)])
        yp = yp * sw[t] + mw[t]

        # comparison with CROCO and with the value stored at training time
        yt = Y[idx, t]
        r2 = 1 - np.sum((yt - yp)**2) / np.sum((yt - yt.mean())**2)
        print(f'{key:9s} k={k:2d} R2={r2:.4f}  result.json={ref[f"{key}|{k}"]:.4f}  N={len(idx)}')

        m = np.full(d[nm + '_U'].shape, np.nan)
        m[cj[idx], ci[idx]] = yp
        out[f'{nm}_pred_{k}'] = m

np.savez_compressed(os.path.join(CACHE, 'pred.npz'), **out)
