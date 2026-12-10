"""Shared helpers: paths, score-file loading, kernel for bootstrap sweeps."""
import glob, os, json
import numpy as np, pandas as pd
from numba import njit

# folders (set by the notebook; no hard-coded absolute paths).  AB_SCORES may hold several folders separated by os.pathsep.
SCORE_DIRS = [d for d in os.environ.get('AB_SCORES', 'cache/scores').split(os.pathsep) if d]
SCORES = SCORE_DIRS[0]
CACHE = os.environ.get('METRICS_CACHE', 'cache/metrics_cache')   # local scratch, not a deliverable
OUT = os.environ.get('AB_OUT', 'results/replication')
DS = {'CSE': 'NF-CSE-CIC-IDS2018-v2', 'ToN': 'NF-ToN-IoT-v2', 'UNSW': 'NF-UNSW-NB15-v2'}
DCODE = {'CSE': 1, 'ToN': 2, 'UNSW': 3}
SRCS = ['CSE', 'ToN', 'UNSW']
SEEDS = [221, 222, 223, 224, 225]
CS = [10, 100, 1000]
BUDGETS = {'b1': 0.01, 'b01': 0.001}
COLS = ['score_rf', 'score_rf_w10', 'score_rf_w100', 'score_rf_w1000', 'score_if']

def score_file(src, seed):
    for d in SCORE_DIRS:
        for p in (f'{d}/src={src}/scores_seed{seed}.parquet', f'{d}/src={src}/seed={seed}.parquet'):
            if os.path.exists(p):
                return p
    return None

def load_cache(src, seed):
    """Local npz cache of one source file: val of src, test of all 3 datasets (sorted by row_idx)."""
    os.makedirs(CACHE, exist_ok=True)
    f = f'{CACHE}/{src}_{seed}.npz'
    if os.path.exists(f):
        return dict(np.load(f))
    p = score_file(src, seed)
    d = pd.read_parquet(p)
    d = d.rename(columns={c: c.replace('_cw', '_w') for c in d.columns})
    out = {}
    for key, name in DS.items():
        for split in ('val', 'test'):
            if split == 'val' and key != src:
                continue
            m = d[(d.dataset == name) & (d.split == split)].sort_values('row_idx')
            out[f'{split}_{key}_row'] = m.row_idx.to_numpy()
            out[f'{split}_{key}_y'] = m.label.to_numpy().astype(np.uint8)
            for c in COLS:
                out[f'{split}_{key}_{c}'] = m[c].to_numpy().astype(np.float32)
    np.savez(f, **out)
    return out

@njit(cache=True)
def sweep(w, order, lab_s, isend, qpos, bud, cfg_a, cfg_b, W0, W1):
    """One pass over rows sorted by score (ascending). Position p = #rows with score<=t (alert iff score>t).
    w: int32 bootstrap counts (original row order); order: argsort; lab_s: labels in sorted order;
    isend[p]: p is a legal threshold position (p=0,n or score[p-1]!=score[p]); qpos: ascending query positions.
    Returns cumA/cumB (weights of attacks/benign with score<=t) at queries, at the oracle threshold of each budget
    (smallest p with benign-tail <= b*W0), and min over p of a*FNR+b*FPR for each cfg."""
    n = order.shape[0]
    nq = qpos.shape[0]; nb = bud.shape[0]; nc = cfg_a.shape[0]
    qA = np.zeros(nq); qB = np.zeros(nq)
    oA = np.zeros(nb); oB = np.zeros(nb); ofound = np.zeros(nb, dtype=np.bool_)
    mn = np.full(nc, 1e300)
    cumA = 0.0; cumB = 0.0; qp = 0
    for p in range(n + 1):
        if p > 0:
            i = p - 1
            wi = w[order[i]]
            if lab_s[i] == 1:
                cumA += wi
            else:
                cumB += wi
        while qp < nq and qpos[qp] == p:
            qA[qp] = cumA; qB[qp] = cumB; qp += 1
        if isend[p]:
            for j in range(nb):
                if (not ofound[j]) and (W0 - cumB) <= bud[j] * W0 + 1e-9:
                    ofound[j] = True; oA[j] = cumA; oB[j] = cumB
            fnr = cumA / W1; fpr = 1.0 - cumB / W0
            for j in range(nc):
                v = cfg_a[j] * fnr + cfg_b[j] * fpr
                if v < mn[j]:
                    mn[j] = v
    return qA, qB, oA, oB, mn

class Sorted:
    """argsort structures for one score column."""
    def __init__(self, s, y):
        self.order = np.argsort(s, kind='stable').astype(np.int32)
        self.ss = s[self.order]
        self.lab_s = y[self.order].astype(np.uint8)
        n = len(s)
        ie = np.ones(n + 1, dtype=np.bool_)
        ie[1:n] = self.ss[1:] != self.ss[:-1]
        self.isend = ie
        self.n = n
    def pos(self, t):
        """positions for thresholds t (alert iff score>t); t may be -inf (alert all) / +inf (none)."""
        return np.searchsorted(self.ss, np.asarray(t, dtype=np.float32), side='right').astype(np.int64)
