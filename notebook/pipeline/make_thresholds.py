"""Step 1: source-side thresholds (fixed, from source VALIDATION data only). One call per (source, seed).
Writes CACHE/thr_{src}_{seed}.json and CACHE/iso_{src}_{seed}.npz"""
import sys, json
import numpy as np
from sklearn.isotonic import IsotonicRegression
from common import *

def budget_threshold(sb, b):
    """sb: sorted ascending benign val scores. Smallest observed t with #(benign>t) <= floor(b*n0) (ties -> stay inside budget)."""
    n0 = len(sb); m = int(np.floor(b * n0 + 1e-9))
    t = sb[n0 - 1 - m]
    return float(t), int(m), int((sb > t).sum()), int(n0)

def best_cost_threshold(s, y, c, pi):
    """argmin_t NEC(t) on val; returns threshold value (alert iff score>t), val NEC. first minimiser (most alerts)."""
    S = Sorted(s, y)
    n = S.n
    cumA = np.concatenate([[0], np.cumsum(S.lab_s)]).astype(np.float64)
    cumB = np.concatenate([[0], np.cumsum(1 - S.lab_s.astype(np.int64))]).astype(np.float64)
    N1, N0 = cumA[-1], cumB[-1]
    fnr = cumA / N1; fpr = 1 - cumB / N0
    den = c * pi + (1 - pi)
    nec = (c * pi * fnr + (1 - pi) * fpr) / den
    nec = np.where(S.isend, nec, np.inf)
    p = int(np.argmin(nec))
    t = -np.inf if p == 0 else (np.inf if p == n else float(S.ss[p - 1]))
    return t, float(nec[p])

def main(src, seed):
    d = load_cache(src, seed)
    y = d[f'val_{src}_y']; out = {'src': src, 'seed': seed}
    pi_val = float(y.mean()); out['pi_val'] = pi_val; out['n_val'] = int(len(y)); out['n_benign_val'] = int((y == 0).sum())
    out['n_attack_val'] = int(y.sum())
    out['pi_test_own'] = {k: float(d[f'test_{k}_y'].mean()) for k in SRCS}
    for m, col in (('rf', 'score_rf'), ('if', 'score_if')):
        s = d[f'val_{src}_{col}']
        sb = np.sort(s[y == 0])
        for bn, b in BUDGETS.items():
            t, mm, tail, n0 = budget_threshold(sb, b)
            out[f'{m}_t_{bn}'] = t; out[f'{m}_tail_{bn}'] = tail; out[f'{m}_allowed_{bn}'] = mm
            out[f'{m}_valfpr_{bn}'] = tail / n0
            out[f'{m}_valfnr_{bn}'] = float((s[y == 1] <= t).mean())
        for mode, pi in (('main', 0.01), ('own', pi_val)):
            for c in CS:
                t, v = best_cost_threshold(s, y, c, pi)
                out[f'{m}_tc_{mode}_{c}'] = t; out[f'{m}_tcnec_{mode}_{c}'] = v
    # isotonic calibration of RF vote share on source val
    s = d[f'val_{src}_score_rf']
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip').fit(s, y)
    np.savez(f'{CACHE}/iso_{src}_{seed}.npz', X=iso.X_thresholds_.astype(np.float64), y=iso.y_thresholds_.astype(np.float64))
    # held-out variant: fixed random half split of source val per (seed, source), stratified by label.
    # H1 -> isotonic calibration (RF-B-heldout); H2 -> data-tuned threshold (RF-C-half)
    rng = np.random.default_rng([77, seed, DCODE[src]])
    h1 = np.zeros(len(y), dtype=bool)
    for lab in (0, 1):
        idx = np.flatnonzero(y == lab); h1[rng.permutation(idx)[: len(idx) // 2]] = True
    iso1 = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip').fit(s[h1], y[h1])
    np.savez(f'{CACHE}/isohalf_{src}_{seed}.npz', X=iso1.X_thresholds_.astype(np.float64), y=iso1.y_thresholds_.astype(np.float64))
    out['pi_h1'] = float(y[h1].mean()); out['n_h1'] = int(h1.sum()); out['n_h2'] = int((~h1).sum())
    for mode, pi in (('main', 0.01), ('own', pi_val)):
        for c in CS:
            t, v = best_cost_threshold(s[~h1], y[~h1], c, pi)
            out[f'rf_tch_{mode}_{c}'] = t; out[f'rf_tchnec_{mode}_{c}'] = v
    json.dump(out, open(f'{CACHE}/thr_{src}_{seed}.json', 'w'), indent=1)
    print(src, seed, 'ok', flush=True)

if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]))
