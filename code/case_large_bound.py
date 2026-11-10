"""Relaxation bound for the extended case study (paper, Section 7, Table 11).

Each sector is assigned to at most one aircraft; each aircraft has one knapsack constraint in which a sector costs its
surveillance time plus half of its shortest incoming and outgoing flights (from or to any sector or base the aircraft
can use), and the route limit is reduced by half of the shortest first and last legs. Windows and visiting order are
ignored, so any feasible plan satisfies the relaxation. The bound is the Lagrangian dual of the assignment constraints
(fractional knapsacks), minimised by subgradient steps; every iterate is a valid upper bound.

    python case_large_bound.py ../results_case_large/instances/real/real_chile_large
"""
import sys
import numpy as np
from mbh_core import read_instance, schedule

def relaxation_bound(inst, iters=6000):
    V, D, R = inst.V, inst.D, inst.R
    s = inst.score.astype(float)
    reach = np.array([[any(schedule(inst, r, [i], inst.air[r].start, e)[0] for e in range(D)) for r in range(R)] for i in range(V)])
    cost = np.full((V, R), np.inf); cap = np.zeros(R)
    for r in range(R):
        tt, tau, b0 = inst.tt[r], inst.tau[r], V + inst.air[r].start
        rs = [i for i in range(V) if reach[i, r]]
        if not rs:   # the aircraft can fly no route: it stays grounded and is left out of the relaxation
            continue
        for i in rs:
            mi = min([tt[j, i] for j in rs if j != i] + [tt[b0, i]])
            mo = min([tt[i, j] for j in rs if j != i] + [tt[i, V + b] for b in range(D)])
            cost[i, r] = tau[i] + (mi + mo) / 2
        cap[r] = inst.air[r].T - min(tt[b0, i] for i in rs) / 2 - min(tt[i, V + b] for i in rs for b in range(D)) / 2

    def knap(val, c, C):
        idx = sorted((i for i in range(V) if val[i] > 0 and np.isfinite(c[i])), key=lambda i: -val[i] / c[i])
        tot, rem, y = 0.0, C, np.zeros(V)
        for i in idx:
            if c[i] <= rem:
                y[i] = 1; rem -= c[i]; tot += val[i]
            else:
                y[i] = rem / c[i]; tot += val[i] * y[i]; break
        return tot, y

    lam, best = np.zeros(V), np.inf
    for it in range(iters):
        L, Y = lam.sum(), np.zeros(V)
        for r in range(R):
            t, y = knap(s - lam, cost[:, r], cap[r]); L += t; Y += y
        best = min(best, L)
        lam = np.maximum(0.0, lam - max(0.01, 2.0 * 0.996 ** it) * (1 - Y))
    return best

if __name__ == '__main__':
    inst = read_instance(sys.argv[1], 'real_chile_large')
    print(f'relaxation bound: {relaxation_bound(inst):.2f}')
