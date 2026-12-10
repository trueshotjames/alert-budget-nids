"""Step 2: bootstrap one (target dataset D, seed s) unit across the 3 source models.
Replicate 0 = point estimate on the full test set; replicates 1..R = bootstrap (multinomial row counts, rng seeded by (D,seed,r)
so every source/model/column uses the SAME resample of D's test set, and the same (D,seed,r) draw is reused wherever D is source or target).
Writes OUT/raw/unit_D={D}_seed={s}.npz with arrays named '{A}|{model}|{query}' -> (R+1, 2) [fnr, fpr] and '{A}|{ref}|min_{mode}_{c}' -> (R+1,) NEC minima."""
import sys, json, time
import numpy as np
from common import *

def main(D, seed, R):
    t0 = time.time()
    y = None; res = {}
    cache = {A: load_cache(A, seed) for A in SRCS}
    y = cache['CSE'][f'test_{D}_y']
    for A in SRCS:
        assert np.array_equal(cache[A][f'test_{D}_y'], y) and np.array_equal(cache[A][f'test_{D}_row'], cache['CSE'][f'test_{D}_row'])
    n = len(y); piT = float(y.mean())
    # per-source structures
    spec = {}   # (A,col) -> (Sorted, qnames, qpos, cfg names, cfg_a, cfg_b)
    for A in SRCS:
        thr = json.load(open(f'{CACHE}/thr_{A}_{seed}.json'))
        iso = np.load(f'{CACHE}/iso_{A}_{seed}.npz'); isoh = np.load(f'{CACHE}/isohalf_{A}_{seed}.npz'); pival = thr['pi_val']
        for col, m in (('score_rf', 'rf'), ('score_if', 'if'), ('score_rf_w10', 'rfw10'), ('score_rf_w100', 'rfw100'), ('score_rf_w1000', 'rfw1000')):
            S = Sorted(cache[A][f'test_{D}_{col}'], y)
            qn, qt = [], []   # names and positions
            if m in ('rf', 'if'):
                for bn in BUDGETS:
                    qn.append(f'tb_{bn}'); qt.append(S.pos(thr[f'{m}_t_{bn}']))
                for mode in ('main', 'own'):
                    for c in CS:
                        qn.append(f'C_{mode}_{c}'); qt.append(S.pos(thr[f'{m}_tc_{mode}_{c}']))
                if m == 'rf':
                    for tag, ik, pv in (('B', iso, pival), ('Bh', isoh, thr['pi_h1'])):
                        pc = np.interp(S.ss.astype(np.float64), ik['X'], ik['y'])
                        for mode in ('main', 'own'):
                            piA = 0.01 if mode == 'main' else pival
                            # prior shift from the calibration data's attack share (pv) to piA (Elkan 2001)
                            odds = pc / np.clip(1 - pc, 1e-300, None) * (piA / (1 - piA)) / (pv / (1 - pv))
                            pp = np.where(pc >= 1, 1.0, odds / (1 + odds))
                            for c in CS:
                                alert = pp >= 1.0 / (1 + c)
                                assert np.all(np.diff(alert.astype(np.int8)) >= 0)
                                qn.append(f'{tag}_{mode}_{c}'); qt.append(int(n - alert.sum()))
                    for mode in ('main', 'own'):
                        for c in CS:
                            qn.append(f'Ch_{mode}_{c}'); qt.append(S.pos(thr[f'rf_tch_{mode}_{c}']))
            else:
                c = int(m[3:])
                qn.append(f'A_{c}'); qt.append(S.pos(0.5))
            qt = np.array(qt, dtype=np.int64); qo = np.argsort(qt, kind='stable')
            cfgs = []
            cs_here = CS if m in ('rf', 'if') else [int(m[3:])]
            for mode in ('main', 'own'):
                pe = 0.01 if mode == 'main' else piT
                for c in cs_here:
                    den = c * pe + (1 - pe); cfgs.append((f'min_{mode}_{c}', c * pe / den, (1 - pe) / den))
            spec[(A, m)] = (S, qn, qt, qo, [x[0] for x in cfgs], np.array([x[1] for x in cfgs]), np.array([x[2] for x in cfgs]))
            for q in qn: res[f'{A}|{m}|{q}'] = np.zeros((R + 1, 2))
            for bn in BUDGETS:
                if m in ('rf', 'if'): res[f'{A}|{m}|orc_{bn}'] = np.zeros((R + 1, 2))
            for cn in spec[(A, m)][4]: res[f'{A}|{m}|{cn}'] = np.zeros(R + 1)
    bud = np.array(list(BUDGETS.values()))
    rngs = lambda r: np.random.default_rng([DCODE[D], seed, r])
    for r in range(R + 1):
        if r == 0:
            w = np.ones(n, dtype=np.int32)
        else:
            w = np.bincount(rngs(r).integers(0, n, n, dtype=np.int32), minlength=n).astype(np.int32)
        W1 = float((w * y).sum()); W0 = float(w.sum() - W1)
        for (A, m), (S, qn, qt, qo, cn, ca, cb) in spec.items():
            qA, qB, oA, oB, mn = sweep(w, S.order, S.lab_s, S.isend, qt[qo], bud, ca, cb, W0, W1)
            inv = np.empty_like(qo); inv[qo] = np.arange(len(qo))
            fnr = qA[inv] / W1; fpr = 1 - qB[inv] / W0
            for i, q in enumerate(qn):
                res[f'{A}|{m}|{q}'][r] = (fnr[i], fpr[i])
            if m in ('rf', 'if'):
                for j, bn in enumerate(BUDGETS):
                    res[f'{A}|{m}|orc_{bn}'][r] = (oA[j] / W1, 1 - oB[j] / W0)
            for j, name in enumerate(cn):
                res[f'{A}|{m}|{name}'][r] = mn[j]
        if r % 100 == 0:
            print(D, seed, r, f'{time.time()-t0:.0f}s', flush=True)
    os.makedirs(f'{OUT}/raw', exist_ok=True)
    np.savez_compressed(f'{OUT}/raw/unit_D={D}_seed={seed}.npz', pi_T=piT, n_test=n, R=R, **{k.replace('|', '__'): v.astype(np.float32 if False else np.float64) for k, v in res.items()})
    print('done', D, seed, f'{time.time()-t0:.0f}s', flush=True)

if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
