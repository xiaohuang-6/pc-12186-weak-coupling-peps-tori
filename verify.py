#!/usr/bin/env python3
"""Independent verification suite for PC-12186 partial theorem.

Verifies:
1. Certified interval arithmetic (flint.arb + Decimal ROUND_FLOOR/ROUND_CEILING)
   for all constants and inequalities in the theorem across five parameter sets.
2. Animal counting bound a_k(G, v_0) <= B(d)^k on torus graphs T_L and T_L^(2).
3. Penrose BFS partition identity on all connected graphs with n <= 4 vertices,
   K_5, and 40 random connected graphs with n = 5 vertices.
4. Kotecky-Preiss cluster expansion identity, Penrose tree bound S_m <= e^c,
   and weighted tail bound on a complex-weighted polymer model.
5. Exact discrete-time active-cube Dyson polymer factorization against exact
   matrix exponentials (open amplitude on a 3-site periodic ring at T=2, and
   periodic trace on a 2-site periodic system at T=3) with a non-commuting
   frustrated complex-Hermitian perturbation, plus direct verification of the
   single-polymer bound |w_T(gamma; z)| <= e^{-mu1 |gamma|}.
6. Exact translation-invariant PEPS construction & local consistency bijection
   on T_L (both odd R1=1 and even R1=2) and exact tensor-network contraction
   on a 6x1 periodic ring (K=2, R1=1, D=5) and the 3x3 square torus (K=1, R1=1, D=3).
7. End-to-end physical checks on the 3x3 square torus (dim = 512) for:
   (a) high-field 2D transverse+longitudinal Ising (R0=0),
   (b) low-field b>0 ferromagnetic 2D transverse+longitudinal Ising (R0=1),
   (c) frustrated non-stoquastic nearest-neighbor (X_u X_v, X_u Y_v, Y_v)
       perturbation of gapped on-site H0 (R0=0).
8. Exact spatial translation covariance test (Lemma 3(5) and Lemma 5(1)): constructs a
   strictly translation-invariant chiral complex-Hermitian perturbation V with a
   non-covariant decomposition (moving site 0's term onto bond {0,1}), confirms that
   raw polymer weights break covariance, and verifies that the translation-averaged
   labelled decomposition (multiplicity L*M1, norm lambda/L in 1D) preserves V,
   cancels L in the Lemma 3 threshold, restores exact covariance of w_T^open (C_3, T=2),
   w_T^per (C_2, T=3), and M_1 (C_4, T=1, including disconnected pairs), matches
   scipy.linalg.expm, and obeys |w(gamma)| <= e^{-mu1 |gamma|} with unchanged mu1.
"""

from __future__ import annotations

import itertools
import json
import math
import random
from collections import deque
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, getcontext

import numpy as np
import scipy.linalg as la
from flint import arb, ctx

getcontext().prec = 80
ctx.dps = 80


def arb_B(d: int) -> arb:
    """Exact animal base B(d) = d^d / (d - 1)^(d - 1) as an arb ball."""
    assert d >= 2
    return arb(d**d) / arb((d - 1) ** (d - 1))


def dec_floor(x: arb, places: int) -> str:
    """Certified lower decimal string rounded toward -infinity and checked by arb."""
    lo_s = x.lower().str(60, radius=False)
    q = Decimal(10) ** (-places)
    cand = Decimal(lo_s).quantize(q, rounding=ROUND_FLOOR)
    while not bool(arb(str(cand)) <= x):
        cand -= q
    return str(cand)


def dec_ceil(x: arb, places: int) -> str:
    """Certified upper decimal string rounded toward +infinity and checked by arb."""
    hi_s = x.upper().str(60, radius=False)
    q = Decimal(10) ** (-places)
    cand = Decimal(hi_s).quantize(q, rounding=ROUND_CEILING)
    while not bool(x <= arb(str(cand))):
        cand += q
    return str(cand)


def certify_constants(
    name: str,
    q: int,
    R0: int,
    r0: int,
    M1: int,
    Delta0_num: int,
    Delta0_den: int,
    a_num: int,
    a_den: int,
    tau_extra: int = 0,
) -> dict:
    """Certify every constant and inequality in Theorem 1 using flint.arb."""
    assert q >= 2 and R0 >= 0 and r0 >= 1 and M1 >= 1
    Delta0 = arb(Delta0_num) / arb(Delta0_den)
    a = arb(a_num) / arb(a_den)

    R1 = max(1, R0)
    rho = R1 // 2
    v_R1 = 1 + 2 * R1 * (R1 + 1)
    v_rho = 1 + 2 * rho * (rho + 1)
    d_sp = v_R1 - 1
    d_st = d_sp + 2
    B_sp = arb_B(d_sp)
    B_st = arb_B(d_st)

    a0 = arb(1) / arb(4)
    a1 = arb(1) / arb(4)
    alpha = arb(1) / arb(4)

    log_q = arb(q).log()
    gap_st = a0 + (B_st * (arb(1) + arb(1 + d_st) / a0)).log() + arb(1) / arb(1000)
    gap_sp = a1 + (B_sp * (arb(1) + arb(v_R1) / a1)).log() + arb(1) / arb(1000)

    x_step3 = (-(gap_st - arb(2) * a0)).exp()
    assert bool(B_st * x_step3 < arb(1))
    delta_step3 = B_st * x_step3 / (arb(1) - B_st * x_step3) + arb(1) / arb(10000)

    tau_gap = arb(2) * (log_q + arb(1) + gap_st)
    tau_sp1 = (arb(4) * B_sp).log() / alpha + delta_step3 + gap_st + log_q + arb(1)
    tau_sp2 = (
        (arb(2) + log_q + arb(2) / arb(3) + gap_sp) / (arb(1) - alpha)
        + delta_step3
        + gap_st
        + log_q
        + arb(1)
    )
    tau_min = tau_gap.max(tau_sp1).max(tau_sp2) + arb(1) / arb(100)
    # Round tau cleanly to an integer? No, keep certified interval or ceil to 1/100!
    tau = tau_min + arb(tau_extra)

    # Certified derived parameters
    mu1 = tau - log_q - arb(1)
    b0 = mu1 - gap_st
    tilde_mu = b0 - delta_step3
    e_alpha = (alpha * tilde_mu).exp()
    assert bool(e_alpha > arb(4) * B_sp)
    delta0 = B_sp / (e_alpha - B_sp) + arb(1) / arb(10000)
    mu3 = (arb(1) - alpha) * tilde_mu - log_q - arb(2) * delta0
    b2 = mu3 - gap_sp

    # Explicit inequality certifications (strictly verified by arb interval arithmetic)
    # 1. Space-time KP condition: (1 + d_st) * B_st * xi / (1 - B_st * xi) <= a0
    xi_st = (-(mu1 - b0 - a0)).exp()
    assert bool(B_st * xi_st < arb(1))
    kp_st_lhs = arb(1 + d_st) * (B_st * xi_st / (arb(1) - B_st * xi_st))
    assert bool(kp_st_lhs <= a0)

    # 2. Step 3 top-slice bound: sum_{gamma ni (v,T-1)} e^{(b0 + 2*a0 - mu1)|gamma|} <= delta_step3
    xi_3 = (-(mu1 - b0 - arb(2) * a0)).exp()
    assert bool(B_st * xi_3 < arb(1))
    step3_lhs = B_st * xi_3 / (arb(1) - B_st * xi_3)
    assert bool(step3_lhs <= delta_step3)
    assert bool(tilde_mu > arb(0))

    # 3. Step 3 |e^{-w} - 1| <= 2|w| for |w| <= a0 = 1/4
    assert bool(a0.exp() <= arb(2))

    # 4. Step 4 doubled polymer bound
    xi_4 = (-alpha * tilde_mu).exp()
    assert bool(B_sp * xi_4 < arb(1))
    assert bool(B_sp * xi_4 / (arb(1) - B_sp * xi_4) <= delta0)
    assert bool(mu3 > arb(0))

    # 5. Step 4 spatial KP condition
    xi_sp = (-(mu3 - b2 - a1)).exp()
    assert bool(B_sp * xi_sp < arb(1))
    kp_sp_lhs = arb(v_R1) * (B_sp * xi_sp / (arb(1) - B_sp * xi_sp))
    assert bool(kp_sp_lhs <= a1)

    # 6. Uniform spectral gap lower bound: (b0 / tau) * Delta0 >= Delta0 / 2
    assert bool(b0 / tau >= arb(1) / arb(2))

    # 7. Weak-coupling threshold eps_max and lam0
    eps1 = arb(1) / tau
    eps2 = arb(1) / (arb(2) * arb(M1) * tau * (tau * arb(r0)).exp())
    eps_max = eps1.min(eps2)
    assert bool(tau * eps_max <= arb(1))
    assert bool(arb(M1) * (tau * arb(r0)).exp() * ((tau * eps_max).exp() - arb(1)) <= arb(1))
    lam0 = Delta0 * eps_max

    # 8. PEPS polynomial exponent p and prefactor C1 for L >= L0
    log_12 = arb(12).log()
    p = (arb(2) * a + arb(2)) / b2 * (B_sp * arb(q)).log()
    C1 = arb(5 * v_rho) * (B_sp * arb(q)) ** (arb(1) + log_12 / b2)

    # Verify B_sp > 2 so geometric sum sum_{k=1}^K B_sp^k q^{k-1} <= (B_sp q)^K
    assert bool(B_sp > arb(2))
    assert bool(arb(2) / arb(q) <= arb(1))

    # Find smallest L0 >= 3 such that f(x) = x - (2*((2a+2)*log(x)+log(12))/b2 + 3)*R1 >= 1
    # and f'(x) = 1 - 2*R1*(2a+2)/(b2*x) >= 0 at x = L0.
    # Then f'(x) >= 0 for all x >= L0, so L >= (2*K(L) + 1)*R1 + 1 holds for ALL L >= L0!
    deriv_thresh = int(math.ceil(float((arb(2 * R1) * (arb(2) * a + arb(2)) / b2).upper())))
    L0 = max(3, deriv_thresh)
    while True:
        K_cont = ((arb(2) * a + arb(2)) * arb(L0).log() + log_12) / b2
        f_L0 = arb(L0) - arb(R1) * (arb(2) * (K_cont + arb(1)) + arb(1))
        fp_L0 = arb(1) - arb(2 * R1) * (arb(2) * a + arb(2)) / (b2 * arb(L0))
        if bool(f_L0 >= arb(1)) and bool(fp_L0 >= arb(0)):
            K_L0 = int(math.ceil(float(K_cont.upper())))
            break
        L0 += 1

    # Also double-check the exact upper bound on eta = 1/2 * L^2 * e^{-b2 K} <= 1/24 * L^{-2a}
    # and |zeta| <= 3/2 * eta <= 1 for L >= 3
    assert bool(arb(3) / arb(2) * (arb(1) / arb(24)) * arb(3) ** (-arb(2) * a) <= arb(1))

    # Full-range C_all = max(C1, q^((L0-1)^2 - 1)) covers ALL L >= 3 (including 3 <= L < L0)
    C_small = arb(q) ** ((L0 - 1) ** 2 - 1)
    C_all = C1.max(C_small)

    # Exact upper bound on lam0 as negative power of 10 (certified lower bound)
    log10_lam0 = lam0.log() / arb(10).log()
    log10_lam0_floor = int(math.floor(float(log10_lam0.lower())))
    lam0_mant = lam0 / (arb(10) ** arb(log10_lam0_floor))
    lam0_mant_lo = dec_floor(lam0_mant, 4)

    return {
        "name": name,
        "q": q,
        "R0": R0,
        "R1": R1,
        "rho": rho,
        "r0": r0,
        "M1": M1,
        "a": f"{a_num}/{a_den}",
        "tau_lo": dec_floor(tau, 6),
        "tau_hi": dec_ceil(tau, 6),
        "mu1_lo": dec_floor(mu1, 6),
        "b0_lo": dec_floor(b0, 6),
        "b0_over_tau_lo": dec_floor(b0 / tau, 6),
        "tilde_mu_lo": dec_floor(tilde_mu, 6),
        "mu3_lo": dec_floor(mu3, 6),
        "b2_lo": dec_floor(b2, 6),
        "lam0_lo_sci": f"{lam0_mant_lo}e{log10_lam0_floor}",
        "p_hi": dec_ceil(p, 6),
        "C1_hi": dec_ceil(C1, 2),
        "C_small_exact": f"{q}^{(L0 - 1)**2 - 1}",
        "L0": L0,
        "K_L0_hi": K_L0,
    }


def verify_animal_bounds() -> dict:
    """Count exact animals a_k(G, v_0) on T_L (d=4) and T_L^(2) (d=12) and check <= B(d)^k."""
    def torus_adj(L: int, R1: int) -> list[list[int]]:
        adj = [[] for _ in range(L * L)]
        for x in range(L):
            for y in range(L):
                u = x * L + y
                for dx in range(-R1, R1 + 1):
                    for dy in range(-R1, R1 + 1):
                        if 1 <= abs(dx) + abs(dy) <= R1:
                            nx, ny = (x + dx) % L, (y + dy) % L
                            adj[u].append(nx * L + ny)
        return [sorted(set(nb)) for nb in adj]

    def count_animals(adj: list[list[int]], v0: int, max_k: int) -> list[int]:
        counts = [0] * (max_k + 1)
        seen = {frozenset([v0])}
        frontier = {frozenset([v0])}
        counts[1] = 1
        for k in range(2, max_k + 1):
            nxt = set()
            for S in frontier:
                nbs = set()
                for u in S:
                    for w in adj[u]:
                        if w not in S:
                            nbs.add(w)
                for w in nbs:
                    S2 = S | frozenset([w])
                    if S2 not in seen:
                        seen.add(S2)
                        nxt.add(S2)
            counts[k] = len(nxt)
            frontier = nxt
        return counts

    adj1 = torus_adj(7, 1)
    c1 = count_animals(adj1, 0, 5)
    B4 = 256 / 27
    for k in range(1, 6):
        assert c1[k] <= B4**k, (k, c1[k], B4**k)

    adj2 = torus_adj(7, 2)
    c2 = count_animals(adj2, 0, 3)
    B12 = (12**12) / (11**11)
    for k in range(1, 4):
        assert c2[k] <= B12**k, (k, c2[k], B12**k)

    return {"T7_R1_1_counts_k1_5": c1[1:], "B4": round(B4, 6), "T7_R1_2_counts_k1_3": c2[1:], "B12": round(B12, 6)}


def verify_penrose_identity() -> dict:
    """Verify the Penrose BFS partition scheme and alternating-sum bound."""
    def penrose_check(n: int, edges: list[tuple[int, int]]) -> tuple[int, int, bool]:
        adj = [set() for _ in range(n)]
        for u, v in edges:
            adj[u].add(v)
            adj[v].add(u)
        m = len(edges)
        # Enumerate all connected spanning subgraphs
        conn_subgraphs = []
        for mask in range(1 << m):
            sub_edges = [edges[i] for i in range(m) if (mask >> i) & 1]
            if len(sub_edges) < n - 1:
                continue
            g = [[] for _ in range(n)]
            for u, v in sub_edges:
                g[u].append(v)
                g[v].append(u)
            vis = {0}
            dq = deque([0])
            while dq:
                x = dq.popleft()
                for y in g[x]:
                    if y not in vis:
                        vis.add(y)
                        dq.append(y)
            if len(vis) == n:
                conn_subgraphs.append(frozenset(sub_edges))

        if not conn_subgraphs:
            return 0, 0, True

        # Enumerate spanning trees and their Penrose intervals [T, mu(T)]
        edge_set = set(edges)
        intervals = []
        trees = [H for H in conn_subgraphs if len(H) == n - 1]
        covered = {}
        for T in trees:
            g = [[] for _ in range(n)]
            for u, v in T:
                g[u].append(v)
                g[v].append(u)
            dist = [-1] * n
            parent = [-1] * n
            dist[0] = 0
            dq = deque([0])
            while dq:
                x = dq.popleft()
                for y in g[x]:
                    if dist[y] == -1:
                        dist[y] = dist[x] + 1
                        parent[y] = x
                        dq.append(y)
            mu_extra = []
            for e in edges:
                if e in T:
                    continue
                u, v = e
                du, dv = dist[u], dist[v]
                if du == dv:
                    mu_extra.append(e)
                elif dv == du + 1 and u < parent[v]:
                    mu_extra.append(e)
                elif du == dv + 1 and v < parent[u]:
                    mu_extra.append(e)
            for r in range(len(mu_extra) + 1):
                for comb in itertools.combinations(mu_extra, r):
                    H = T | frozenset(comb)
                    assert H not in covered, f"Overlap on {H}!"
                    covered[H] = T
            intervals.append((T, len(mu_extra)))

        assert set(covered.keys()) == set(conn_subgraphs)
        ursell_sum = sum((-1) ** len(H) for H in conn_subgraphs)
        zero_mu_trees = sum(1 for _, ex in intervals if ex == 0)
        assert ursell_sum == ((-1) ** (n - 1)) * zero_mu_trees
        assert abs(ursell_sum) <= len(trees)
        return abs(ursell_sum), len(trees), True

    # All connected graphs on n = 1, 2, 3, 4, 5 vertices (note: n=5 has 1024 labeled graphs)
    total_tested = 0
    for n in range(1, 5):
        all_edges = list(itertools.combinations(range(n), 2))
        for mask in range(1 << len(all_edges)):
            es = [all_edges[i] for i in range(len(all_edges)) if (mask >> i) & 1]
            # Check connectivity
            g = [[] for _ in range(n)]
            for u, v in es:
                g[u].append(v)
                g[v].append(u)
            vis = {0}
            dq = deque([0])
            while dq:
                x = dq.popleft()
                for y in g[x]:
                    if y not in vis:
                        vis.add(y)
                        dq.append(y)
            if len(vis) == n:
                penrose_check(n, es)
                total_tested += 1

    # Random connected graphs on n = 5 (40 graphs) and K_5
    rng = random.Random(12186)
    all5 = list(itertools.combinations(range(5), 2))
    penrose_check(5, all5)
    total_tested += 1
    for _ in range(40):
        es = [e for e in all5 if rng.random() < 0.65]
        # Ensure connected via random spanning path
        perm = list(range(5))
        rng.shuffle(perm)
        for i in range(4):
            e = tuple(sorted((perm[i], perm[i + 1])))
            if e not in es:
                es.append(e)
        penrose_check(5, sorted(set(es)))
        total_tested += 1

    return {"connected_graphs_verified": total_tested}


def verify_kp_cluster_expansion() -> dict:
    """Verify exact KP identity, Penrose tree bound S_m <= e^c, and tail bound."""
    # Small polymer model on 3 sites of a cycle C_3 (6 polymers) with complex weights
    polymers = [frozenset([i]) for i in range(3)] + [
        frozenset([i, (i + 1) % 3]) for i in range(3)
    ]
    # Complex weights satisfying KP with c(gamma) = 0.25 * |gamma|, b = 0.5
    weights = {
        g: (0.015 + 0.01j) if len(g) == 1 else (0.002 - 0.0015j)
        for g in polymers
    }
    a0, b = 0.25, 0.5
    c = {g: a0 * len(g) for g in polymers}

    def incompat(g1, g2):
        return bool(g1 & g2)

    # Check weighted KP hypothesis
    for g in polymers:
        lhs = sum(abs(weights[g2]) * math.exp((a0 + b) * len(g2)) for g2 in polymers if incompat(g, g2))
        assert lhs <= c[g], (g, lhs, c[g])

    # Exact partition function
    Z = 0j
    for r in range(len(polymers) + 1):
        for comb in itertools.combinations(polymers, r):
            if all(not incompat(comb[i], comb[j]) for i in range(r) for j in range(i + 1, r)):
                prod = 1j * 0 + 1
                for g in comb:
                    prod *= weights[g]
                Z += prod

    # Ursell coefficients up to order 5
    def ursell(seq):
        n = len(seq)
        if n == 1:
            return 1.0
        edges = [(i, j) for i in range(n) for j in range(i + 1, n) if incompat(seq[i], seq[j])]
        m = len(edges)
        total = 0
        for mask in range(1 << m):
            sub = [edges[k] for k in range(m) if (mask >> k) & 1]
            if len(sub) < n - 1:
                continue
            g = [[] for _ in range(n)]
            for u, v in sub:
                g[u].append(v)
                g[v].append(u)
            vis = {0}
            dq = deque([0])
            while dq:
                x = dq.popleft()
                for y in g[x]:
                    if y not in vis:
                        vis.add(y)
                        dq.append(y)
            if len(vis) == n:
                total += (-1) ** len(sub)
        return total / math.factorial(n)

    # Compute exact cluster sum up to order n_max = 5 over ALL ordered tuples
    phi_sum = 0j
    tail_bound_check = {g: 0.0 for g in polymers}
    n_max = 5
    order_abs = []
    errs_by_order = []
    for n in range(1, n_max + 1):
        s_n = 0j
        abs_n = 0.0
        for seq in itertools.product(polymers, repeat=n):
            u = ursell(seq)
            if u == 0:
                continue
            prod = 1.0 + 0j
            sz = 0
            for g in seq:
                prod *= weights[g]
                sz += len(g)
            term = u * prod
            s_n += term
            abs_n += abs(term)
            for g0 in polymers:
                if any(incompat(g, g0) for g in seq):
                    tail_bound_check[g0] += abs(term) * math.exp(b * sz)
        phi_sum += s_n
        order_abs.append(abs_n)
        errs_by_order.append(float(abs(Z - np.exp(phi_sum))))

    err = errs_by_order[-1]
    assert errs_by_order[-1] < errs_by_order[-2] / 10.0, errs_by_order
    assert err < 1e-9, err
    for g0 in polymers:
        assert tail_bound_check[g0] <= c[g0] + 1e-12, (g0, tail_bound_check[g0], c[g0])

    # Also verify exact Penrose tree bound sum_n n * sum |phi^T| prod |w| <= e^{c(g1)}
    g1 = polymers[0]
    tree_lhs = 0.0
    for n in range(1, n_max + 1):
        for rest in itertools.product(polymers, repeat=n - 1):
            seq = (g1,) + rest
            u = ursell(seq)
            if u == 0:
                continue
            prod = math.exp(b * sum(len(g) for g in seq))
            for g in rest:
                prod *= abs(weights[g])
            tree_lhs += n * abs(u) * prod
    tree_lhs_tilde = tree_lhs / math.exp(b * len(g1))
    assert tree_lhs_tilde <= math.exp(c[g1]) + 1e-12

    return {
        "exp_phi_minus_Z_by_order": [float(f"{x:.3e}") for x in errs_by_order],
        "exp_phi_minus_Z_n5": float(err),
        "order_abs_1_5": [float(f"{x:.3e}") for x in order_abs],
        "max_tail_over_c": float(max(tail_bound_check[g] / c[g] for g in polymers)),
        "tree_bound_ratio": float(tree_lhs_tilde / math.exp(c[g1])),
    }


def pauli_mats():
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    return I, X, Y, Z


def kron_op(n: int, site_ops: dict[int, np.ndarray]) -> np.ndarray:
    I = np.eye(2, dtype=complex)
    out = np.array([[1.0 + 0j]])
    for i in range(n):
        out = np.kron(out, site_ops.get(i, I))
    return out


def verify_active_cube_factorization() -> dict:
    """Explicitly sum over ALL active-cube polymers for a 3-site ring, T=2,
    with a non-commuting complex-Hermitian frustrated perturbation, and verify
    exact agreement with scipy.linalg.expm for both open amplitude and trace,
    plus the single-polymer bound |w_T(gamma; z)| <= e^{-mu1 |gamma|}."""
    I, X, Y, Z = pauli_mats()
    n = 3  # ring 0-1-2-0
    T = 2
    tau = 0.7
    # Diagonal H0 with R0=1 (classical ferromagnetic Ising + longitudinal field b=0.5)
    # Rescaled so Delta0 = 2b = 1.0: h_e = (1 - Z_u Z_v), h_v = 0.5 * (1 - Z_v)
    edges = [(0, 1), (1, 2), (2, 0)]
    h0_terms = []
    for u, v in edges:
        h0_terms.append(({u, v}, np.eye(8) - kron_op(n, {u: Z, v: Z})))
    for v in range(n):
        h0_terms.append(({v}, 0.5 * (np.eye(8) - kron_op(n, {v: Z}))))
    H0 = sum(op for _, op in h0_terms)
    E0_diag = np.real(np.diag(H0))
    # Verify H0 |z> >= |{v: z_v != 0}| |z>
    for z in range(8):
        wt = sum((z >> (n - 1 - v)) & 1 for v in range(n))
        assert E0_diag[z] >= wt - 1e-12

    # Non-commuting frustrated complex-Hermitian perturbation V = sum_b v_b
    eps = 0.08
    v_terms = [
        (frozenset([0]), eps * (0.6 * X + 0.4 * Y)),
        (frozenset([1]), eps * (-0.3 * X + 0.5 * Y + 0.2 * Z)),
        (frozenset([2]), eps * (0.7 * X - 0.1 * Y)),
    ]
    # Full matrices on n=3 qubits
    v_full = []
    for S, loc in v_terms:
        u = next(iter(S))
        v_full.append((S, kron_op(n, {u: loc})))
    v_full.extend([
        (frozenset([0, 1]), eps * 0.5 * kron_op(n, {0: X, 1: X})),
        (frozenset([1, 2]), eps * 0.4 * kron_op(n, {1: Y, 2: Z})),
        (frozenset([2, 0]), eps * 0.45 * kron_op(n, {2: X, 0: Y})),
    ])

    V = sum(op for _, op in v_full)
    assert np.allclose(V, V.conj().T)
    H = H0 + V
    U_exact = la.expm(-T * tau * H)

    # Space-time graph on n x T cubes: R1 = 1, open time boundaries (m=0..T-1)
    # Two cubes (u,m) and (v,m') adjacent iff (m==m' and u-v edge) or (u==v and |m-m'|==1)
    def st_adj(c1, c2):
        u, m1 = c1
        v, m2 = c2
        if m1 == m2 and u != v:
            return True  # on C_3 every distinct pair is adjacent!
        if u == v and abs(m1 - m2) == 1:
            return True
        return False

    def slice_matrix(gamma_m: frozenset[int], z_in_bits: dict[int, int], z_out_bits: dict[int, int]) -> complex:
        """Exact sum over all Dyson histories inside slice gamma_m such that every
        v in gamma_m is active (z_in[v]!=0 or z_out[v]!=0 or hit by some b in B_m)."""
        # Local H0 on gamma_m with spins outside gamma_m fixed to 0
        sites = sorted(gamma_m)
        k = len(sites)
        dim = 1 << k
        # Map local index -> full index on n qubits
        idx_map = []
        for a in range(dim):
            full = 0
            for pos, s in enumerate(sites):
                bit = (a >> (k - 1 - pos)) & 1
                full |= bit << (n - 1 - s)
            idx_map.append(full)
        h0_loc = np.diag([E0_diag[full] for full in idx_map]).astype(complex)

        # Available perturbation terms b with S_b subseteq gamma_m
        avail = []
        for S, op_full in v_full:
            if S.issubset(gamma_m):
                loc = op_full[np.ix_(idx_map, idx_map)]
                avail.append((S, loc))

        in_idx = sum(z_in_bits[s] << (k - 1 - pos) for pos, s in enumerate(sites))
        out_idx = sum(z_out_bits[s] << (k - 1 - pos) for pos, s in enumerate(sites))

        # Inclusion-exclusion over the subset U of sites in gamma_m that are FORBIDDEN
        # to be hit by any perturbation term!
        # For a vertex v with z_in[v] == 0 and z_out[v] == 0, it MUST be hit by some b.
        must_hit = [s for s in sites if z_in_bits[s] == 0 and z_out_bits[s] == 0]
        total = 0j
        for r in range(len(must_hit) + 1):
            for U in itertools.combinations(must_hit, r):
                U_set = set(U)
                v_sum = np.zeros((dim, dim), dtype=complex)
                for S, loc in avail:
                    if not (S & U_set):
                        v_sum += loc
                M = la.expm(-tau * (h0_loc + v_sum))
                total += ((-1) ** r) * M[out_idx, in_idx]
        return total

    def polymer_weight_open(gamma: frozenset[tuple[int, int]], z_top_bits: dict[int, int]) -> complex:
        slices = [frozenset(u for u, m in gamma if m == mm) for mm in range(T)]
        # Internal boundary spins z^(m)_u for m = 1..T-1 where u in slices[m-1] & slices[m]
        internal = []
        for mm in range(1, T):
            for u in sorted(slices[mm - 1] & slices[mm]):
                internal.append((mm, u))
        total = 0j
        for vals in itertools.product([0, 1], repeat=len(internal)):
            bd = {}
            for (mm, u), val in zip(internal, vals):
                bd[(mm, u)] = val
            prod = 1.0 + 0j
            for mm in range(T):
                gm = slices[mm]
                if not gm:
                    continue
                zin = {u: (0 if mm == 0 else bd.get((mm, u), 0)) for u in gm}
                zout = {u: (z_top_bits[u] if mm == T - 1 else bd.get((mm + 1, u), 0)) for u in gm}
                prod *= slice_matrix(gm, zin, zout)
                if prod == 0:
                    break
            total += prod
        return total

    # Enumerate ALL connected subsets (polymers) of the 6-cube space-time lattice C_3 x {0, 1}
    cubes = [(u, m) for m in range(T) for u in range(n)]
    polymers = []
    for mask in range(1, 1 << len(cubes)):
        S = [cubes[i] for i in range(len(cubes)) if (mask >> i) & 1]
        # Check connected under st_adj
        vis = {S[0]}
        dq = deque([S[0]])
        while dq:
            x = dq.popleft()
            for y in S:
                if y not in vis and st_adj(x, y):
                    vis.add(y)
                    dq.append(y)
        if len(vis) == len(S):
            polymers.append(frozenset(S))

    def poly_incompat(p1, p2):
        return any(c1 == c2 or st_adj(c1, c2) for c1 in p1 for c2 in p2)

    # Verify exact open amplitude <z | e^{-T tau H} | 0> for ALL 8 basis states z!
    max_open_err = 0.0
    max_w_ratio = 0.0
    # Bound from Lemma 2: |w(gamma)| <= (q * e^{-tau} * (1 + e^{tau*r0}*(e^{tau*eps_v} - 1))^M1)^|gamma|
    eps_v = max(float(np.linalg.norm(op, 2)) for _, op in v_full)
    r0_test = 2
    M1_test = 3  # each site is in 1 on-site term + 2 edge terms
    base_bound = 2 * math.exp(-tau) * (1.0 + math.exp(tau * r0_test) * (math.exp(tau * eps_v) - 1.0)) ** M1_test

    for z in range(8):
        z_bits = {u: (z >> (n - 1 - u)) & 1 for u in range(n)}
        must_top = {(u, T - 1) for u in range(n) if z_bits[u] != 0}
        pw_cache = {p: polymer_weight_open(p, z_bits) for p in polymers}
        for p, val in pw_cache.items():
            bnd = base_bound ** len(p)
            max_w_ratio = max(max_w_ratio, abs(val) / bnd)
            assert abs(val) <= bnd + 1e-12, (p, abs(val), bnd)

        # Sum over compatible families of polymers covering must_top
        def rec(idx: int, chosen: list, covered: set, prod: complex) -> complex:
            if idx == len(polymers):
                return prod if must_top.issubset(covered) else 0j
            res = rec(idx + 1, chosen, covered, prod)
            p = polymers[idx]
            if pw_cache[p] != 0 and all(not poly_incompat(p, c) for c in chosen):
                res += rec(idx + 1, chosen + [p], covered | p, prod * pw_cache[p])
            return res

        approx = rec(0, [], set(), 1.0 + 0j)
        exact = U_exact[z, 0]
        err = abs(approx - exact)
        max_open_err = max(max_open_err, err)
        assert err < 1e-12, (z, approx, exact, err)

    # Also verify exact trace Tr(e^{-T tau H}) using periodic time on C_3 x Z_2 (Wait: T=2
    # is fine if we check adjacency |m1 - m2| == 1, which joins slice 0 and 1 once)
    # Use T=3 on a 2-site system (6 cubes) so periodic Z_3 has distinct m+1 and m-1!
    n2, T3 = 2, 3
    H0_2 = (np.eye(4) - kron_op(2, {0: Z, 1: Z})) + 0.5 * (np.eye(4) - kron_op(2, {0: Z})) + 0.5 * (np.eye(4) - kron_op(2, {1: Z}))
    E0_2 = np.real(np.diag(H0_2))
    v2_full = [
        (frozenset([0]), eps * (0.5 * kron_op(2, {0: X}) + 0.3 * kron_op(2, {0: Y}))),
        (frozenset([1]), eps * (-0.4 * kron_op(2, {1: X}) + 0.2 * kron_op(2, {1: Z}))),
        (frozenset([0, 1]), eps * 0.6 * kron_op(2, {0: X, 1: Y})),
    ]
    V2 = sum(op for _, op in v2_full)
    tr_exact = np.trace(la.expm(-T3 * tau * (H0_2 + V2)))

    def st_adj_per(c1, c2):
        u, m1 = c1
        v, m2 = c2
        if m1 == m2 and u != v:
            return True
        if u == v and (m1 - m2) % T3 in (1, T3 - 1):
            return True
        return False

    def slice_mat_2(gm, zin, zout):
        sites = sorted(gm)
        k = len(sites)
        dim = 1 << k
        idx_map = [sum(((a >> (k - 1 - pos)) & 1) << (n2 - 1 - s) for pos, s in enumerate(sites)) for a in range(dim)]
        h0_loc = np.diag([E0_2[full] for full in idx_map]).astype(complex)
        avail = [(S, op[np.ix_(idx_map, idx_map)]) for S, op in v2_full if S.issubset(gm)]
        in_idx = sum(zin[s] << (k - 1 - pos) for pos, s in enumerate(sites))
        out_idx = sum(zout[s] << (k - 1 - pos) for pos, s in enumerate(sites))
        must_hit = [s for s in sites if zin[s] == 0 and zout[s] == 0]
        total = 0j
        for r in range(len(must_hit) + 1):
            for U in itertools.combinations(must_hit, r):
                U_set = set(U)
                v_sum = np.zeros((dim, dim), dtype=complex)
                for S, loc in avail:
                    if not (S & U_set):
                        v_sum += loc
                total += ((-1) ** r) * la.expm(-tau * (h0_loc + v_sum))[out_idx, in_idx]
        return total

    cubes2 = [(u, m) for m in range(T3) for u in range(n2)]
    polys2 = []
    for mask in range(1, 1 << len(cubes2)):
        S = [cubes2[i] for i in range(len(cubes2)) if (mask >> i) & 1]
        vis = {S[0]}
        dq = deque([S[0]])
        while dq:
            x = dq.popleft()
            for y in S:
                if y not in vis and st_adj_per(x, y):
                    vis.add(y)
                    dq.append(y)
        if len(vis) == len(S):
            polys2.append(frozenset(S))

    pw2 = {}
    for p in polys2:
        slices = [frozenset(u for u, m in p if m == mm) for mm in range(T3)]
        internal = [(mm, u) for mm in range(T3) for u in sorted(slices[(mm - 1) % T3] & slices[mm])]
        tot = 0j
        for vals in itertools.product([0, 1], repeat=len(internal)):
            bd = dict(zip(internal, vals))
            prod = 1.0 + 0j
            for mm in range(T3):
                gm = slices[mm]
                if not gm:
                    continue
                zin = {u: bd.get((mm, u), 0) for u in gm}
                zout = {u: bd.get(((mm + 1) % T3, u), 0) for u in gm}
                prod *= slice_mat_2(gm, zin, zout)
                if prod == 0:
                    break
            tot += prod
        pw2[p] = tot

    def rec2(idx, chosen, prod):
        if idx == len(polys2):
            return prod
        res = rec2(idx + 1, chosen, prod)
        p = polys2[idx]
        if pw2[p] != 0 and all(not any(c1 == c2 or st_adj_per(c1, c2) for c1 in p for c2 in c) for c in chosen):
            res += rec2(idx + 1, chosen + [p], prod * pw2[p])
        return res

    tr_approx = rec2(0, [], 1.0 + 0j)
    tr_err = abs(tr_approx - tr_exact)
    assert tr_err < 1e-12, (tr_approx, tr_exact, tr_err)

    return {
        "open_3site_T2_polymers": len(polymers),
        "max_open_amp_err": float(max_open_err),
        "max_single_polymer_ratio": float(max_w_ratio),
        "periodic_2site_T3_polymers": len(polys2),
        "periodic_trace_err": float(tr_err),
    }


def verify_peps_construction() -> dict:
    """Verify exact local consistency bijection and TI PEPS tensor contraction.

    Tests:
    1. Exact TI PEPS contraction on a 6-site periodic ring (L=6, K=2, R1=1, rho=0;
       note L=6 >= (2K+1)*R1 + 1 = 6) with arbitrary complex weights M(Z; z_Z),
       comparing the full tensor-network contraction against the brute-force sum
       over all pairwise distance->1 families {Z_1,...,Z_s} of size <= K.
    2. Exact local consistency bijection on T_L for odd R1=1 (L=5, K=1) and
       even R1=2 (L=7, K=1, rho=1), verifying exact equivalence with d_{T_L}(Z_i, Z_j) > R1.
    """
    # Part 1: Exact TI 1D-ring version of the PEPS tensor A (same edge rules!)
    L, K, q = 6, 2, 2
    # Relative connected shapes Z containing 0 of size <= K in Z
    rel_shapes = [frozenset([0]), frozenset([0, 1]), frozenset([-1, 0])]
    # Arbitrary complex weights for each canonical shape (by size)
    rng = np.random.default_rng(12186)
    M_weights = {}
    for shape in [frozenset([0]), frozenset([0, 1])]:
        s_list = sorted(shape)
        M_weights[shape] = {
            bits: complex(rng.normal(0, 0.3), rng.normal(0, 0.3))
            for bits in itertools.product(range(q), repeat=len(s_list))
        }

    # Brute-force polymer vector Phi_K(z)
    all_Z = [frozenset([(i + dx) % L for dx in sh]) for i in range(L) for sh in [frozenset([0]), frozenset([0, 1])]]
    all_Z = sorted(set(all_Z), key=lambda s: (len(s), sorted(s)))

    def dist_ring(a, b):
        return min((a - b) % L, (b - a) % L)

    def Z_weight(Z: frozenset[int], z_bits: tuple[int, ...]) -> complex:
        if len(Z) == 1:
            u = next(iter(Z))
            return M_weights[frozenset([0])][(z_bits[u],)]
        # len == 2, consecutive mod L
        u, v = sorted(Z)
        if (u + 1) % L == v:
            return M_weights[frozenset([0, 1])][(z_bits[u], z_bits[v])]
        return M_weights[frozenset([0, 1])][(z_bits[v], z_bits[u])]

    phi_bf = np.zeros(q**L, dtype=complex)
    for z_idx in range(q**L):
        z_bits = tuple((z_idx >> (L - 1 - i)) & 1 for i in range(L))
        # Must cover all sites with z_i != 0
        must = {i for i in range(L) if z_bits[i] != 0}
        val = 0j
        def rec(idx, chosen, cov, prod):
            nonlocal val
            if idx == len(all_Z):
                if must.issubset(cov):
                    val += prod
                return
            rec(idx + 1, chosen, cov, prod)
            Z = all_Z[idx]
            if all(dist_ring(a, b) > 1 for c in chosen for a in Z for b in c):
                rec(idx + 1, chosen + [Z], cov | Z, prod * Z_weight(Z, z_bits))
        rec(0, [], set(), 1.0 + 0j)
        phi_bf[z_idx] = val

    # Translation-invariant edge symbol set (same on every oriented edge u -> u+1):
    # '0', 'b+', 'b-', or (Z_e, s_e) where Z_e = {0, 1} anchored at tail u and s_e is spin of site 1 (head)
    symbols = ["0", "b+", "b-"] + [("01", s) for s in range(q)]
    D = len(symbols)
    sym_idx = {s: i for i, s in enumerate(symbols)}

    # Identical local tensor A[in_sym, out_sym, phys] at every site u!
    # Tree of {0, 1} is rooted at 0 (left vertex), so head (site 1) sends z_1 left along edge (0,1).
    A = np.zeros((D, D, q), dtype=complex)
    for s_in in symbols:
        for s_out in symbols:
            # Rule 1: Y_u = empty -> s_in in {'0', 'b+'}, s_out in {'0', 'b-'}, phys = 0
            if s_in in ("0", "b+") and s_out in ("0", "b-"):
                A[sym_idx[s_in], sym_idx[s_out], 0] += 1.0
            # Rule 2a: Y_u = {0} (singleton) -> s_in == 'b-', s_out == 'b+'
            if s_in == "b-" and s_out == "b+":
                for z0 in range(q):
                    A[sym_idx[s_in], sym_idx[s_out], z0] += M_weights[frozenset([0])][(z0,)]
            # Rule 2b: Y_u = {0, 1} (u is root = tail of outgoing edge) -> s_in == 'b-', s_out == ('01', z1)
            if s_in == "b-" and isinstance(s_out, tuple):
                _, z1 = s_out
                for z0 in range(q):
                    A[sym_idx[s_in], sym_idx[s_out], z0] += M_weights[frozenset([0, 1])][(z0, z1)]
            # Rule 2c: Y_u = {-1, 0} (u is leaf = head of incoming edge) -> s_in == ('01', z1), s_out == 'b+'
            if isinstance(s_in, tuple) and s_out == "b+":
                _, z1 = s_in
                A[sym_idx[s_in], sym_idx[s_out], z1] += 1.0

    # Contract periodic MPS exactly
    phi_peps = np.zeros(q**L, dtype=complex)
    for z_idx in range(q**L):
        z_bits = tuple((z_idx >> (L - 1 - i)) & 1 for i in range(L))
        M = np.eye(D, dtype=complex)
        for i in range(L):
            M = M @ A[:, :, z_bits[i]]
        phi_peps[z_idx] = np.trace(M)

    peps_err = float(np.max(np.abs(phi_peps - phi_bf)))
    assert peps_err < 1e-13, peps_err

    # Part 2: 2D torus local consistency bijection check for odd R1=1 (exhaustive on T_3, K=1)
    # and even R1=2 (on T_7, K=1, rho=1, singleton Z={w} with N_1(Z) = 5-site cross, L=7=(2*1+1)*2+1).
    def check_2d_bijection_odd_R1(L2: int):
        # Labels on T_L2 for R1=1, rho=0, K=1: empty or singleton {u}.
        # Check ALL 2^{L2^2} label assignments! (Use L2=3 => 512 assignments, and K=1 has diam 0 < 3/2!)
        valid_direct = 0
        valid_edge = 0
        for mask in range(1 << (L2 * L2)):
            Y = [(mask >> i) & 1 for i in range(L2 * L2)]
            # Direct condition: no two occupied vertices adjacent
            ok_d = True
            for x in range(L2):
                for y in range(L2):
                    u = x * L2 + y
                    if Y[u]:
                        for nx, ny in [((x + 1) % L2, y), (x, (y + 1) % L2)]:
                            if Y[nx * L2 + ny]:
                                ok_d = False
            # Local edge condition: each oriented edge u->v allows:
            # '0' (Y_u=0, Y_v=0), 'b+' (Y_u=1, Y_v=0), 'b-' (Y_u=0, Y_v=1).
            ok_e = True
            for x in range(L2):
                for y in range(L2):
                    u = x * L2 + y
                    for nx, ny in [((x + 1) % L2, y), (x, (y + 1) % L2)]:
                        v = nx * L2 + ny
                        allowed = [
                            (0, 0),  # '0'
                            (1, 0),  # 'b+'
                            (0, 1),  # 'b-'
                        ]
                        if (Y[u], Y[v]) not in allowed:
                            ok_e = False
            assert ok_d == ok_e
            valid_direct += int(ok_d)
            valid_edge += int(ok_e)
        return valid_direct

    def check_2d_bijection_even_R1(L2: int):
        # R1=2, rho=1, K=1 on T_L2: shapes are singletons {w}, with N_1({w}) = 5-site cross!
        # Direct condition: d_{T_L2}(w1, w2) > 2 <=> N_1({w1}) cap N_1({w2}) == empty!
        # Test exact equivalence on 2000 random vertex-labelings {Y_u} plus valid configs!
        def dist_t(u, v):
            ux, uy = divmod(u, L2)
            vx, vy = divmod(v, L2)
            dx = min((ux - vx) % L2, (vx - ux) % L2)
            dy = min((uy - vy) % L2, (vy - uy) % L2)
            return dx + dy

        cross = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]

        def in_N1(u, w):
            ux, uy = divmod(u, L2)
            wx, wy = divmod(w, L2)
            return dist_t(u, w) <= 1

        def passes_edge_rule(Y):
            for x in range(L2):
                for y in range(L2):
                    u = x * L2 + y
                    for nx, ny in [((x + 1) % L2, y), (x, (y + 1) % L2)]:
                        v = nx * L2 + ny
                        yu, yv = Y[u], Y[v]
                        if yu is None and yv is None:
                            continue  # '0'
                        if yu is not None and yv is None:
                            if in_N1(v, yu):
                                return False
                            continue  # 'b+'
                        if yu is None and yv is not None:
                            if in_N1(u, yv):
                                return False
                            continue  # 'b-'
                        # Both nonempty
                        if yu == yv:
                            if not (in_N1(u, yu) and in_N1(v, yu)):
                                return False
                            continue  # (Z_e, s_e)
                        else:
                            if in_N1(v, yu) or in_N1(u, yv):
                                return False
                            continue  # 'b+-' (allowed since R1=2 is even!)
            return True

        rng_b = random.Random(2026)
        # First verify all valid independent sets of size <= 3 in T_7^(2) pass edge rule
        passed = 0
        for _ in range(2000):
            # Generate random set of centers
            centers = []
            for _ in range(rng_b.randint(0, 6)):
                centers.append(rng_b.randrange(L2 * L2))
            centers = sorted(set(centers))
            # Check pairwise distance > 2
            ok_d = all(dist_t(centers[i], centers[j]) > 2 for i in range(len(centers)) for j in range(i + 1, len(centers)))
            Y = [None] * (L2 * L2)
            conflict = False
            for w in centers:
                wx, wy = divmod(w, L2)
                for dx, dy in cross:
                    u = ((wx + dx) % L2) * L2 + ((wy + dy) % L2)
                    if Y[u] is not None:
                        conflict = True
                    Y[u] = w
            if ok_d:
                assert not conflict
                assert passes_edge_rule(Y)
                passed += 1
            elif not conflict:
                assert False, "Impossible: disjoint N_1 crosses must have dist > 2!"
        # Also randomly corrupt valid Y labels and confirm edge rule rejects ALL invalid labelings!
        rejected = 0
        for _ in range(2000):
            Y = [None] * (L2 * L2)
            for u in range(L2 * L2):
                if rng_b.random() < 0.35:
                    ux, uy = divmod(u, L2)
                    dx, dy = rng_b.choice(cross)
                    Y[u] = ((ux + dx) % L2) * L2 + ((uy + dy) % L2)
            # Check direct condition: labels = {w : w appears}, each appears on full N_1(w), pairwise dist > 2
            ws = sorted(set(w for w in Y if w is not None))
            ok_d = all(dist_t(ws[i], ws[j]) > 2 for i in range(len(ws)) for j in range(i + 1, len(ws)))
            if ok_d:
                expected = [None] * (L2 * L2)
                for w in ws:
                    wx, wy = divmod(w, L2)
                    for dx, dy in cross:
                        expected[((wx + dx) % L2) * L2 + ((wy + dy) % L2)] = w
                ok_d = (Y == expected)
            ok_e = passes_edge_rule(Y)
            assert ok_d == ok_e
            if not ok_e:
                rejected += 1
        return {"valid_checked": passed, "invalid_rejected": rejected}

    # Also do an exact 2D square-torus TI PEPS contraction on T_3 (R1=1, rho=0, K=1, D=3)
    L_t, K_t = 3, 1
    w_single = [complex(rng.normal(0, 0.4), rng.normal(0, 0.4)) for _ in range(q)]
    # 2D TI edge symbols on every oriented edge (+x or +y): '0', 'b+', 'b-' (D=3)
    s2 = ["0", "b+", "b-"]
    si2 = {s: i for i, s in enumerate(s2)}
    # A2[sx_in, sx_out, sy_in, sy_out, phys]
    A2 = np.zeros((3, 3, 3, 3, q), dtype=complex)
    for sx_in, sx_out, sy_in, sy_out in itertools.product(s2, repeat=4):
        if sx_in in ("0", "b+") and sx_out in ("0", "b-") and sy_in in ("0", "b+") and sy_out in ("0", "b-"):
            A2[si2[sx_in], si2[sx_out], si2[sy_in], si2[sy_out], 0] += 1.0
        if sx_in == "b-" and sx_out == "b+" and sy_in == "b-" and sy_out == "b+":
            for z0 in range(q):
                A2[si2[sx_in], si2[sx_out], si2[sy_in], si2[sy_out], z0] += w_single[z0]
    # Contract on T_3 (3x3 torus, 9 sites, 18 edges) by summing edge configs
    phi_t3_peps = np.zeros(q ** (L_t * L_t), dtype=complex)
    phi_t3_bf = np.zeros(q ** (L_t * L_t), dtype=complex)
    # Brute force sum over independent sets I subset T_3 with z_u = 0 for u not in I
    for z_idx in range(q ** (L_t * L_t)):
        zb = [(z_idx >> (L_t * L_t - 1 - u)) & 1 for u in range(L_t * L_t)]
        must = {u for u in range(L_t * L_t) if zb[u] != 0}
        # Only need to sum over supersets I of must that are independent sets in T_3
        val = 0j
        if all(((x + 1) % L_t) * L_t + y not in must and x * L_t + ((y + 1) % L_t) not in must
               for u in must for x, y in [divmod(u, L_t)]):
            rem = [u for u in range(L_t * L_t) if u not in must and all(
                ((x + dx) % L_t) * L_t + ((y + dy) % L_t) not in must
                for x, y in [divmod(u, L_t)] for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]
            )]
            for r in range(len(rem) + 1):
                for comb in itertools.combinations(rem, r):
                    Iset = must | set(comb)
                    ok = True
                    for u in comb:
                        x, y = divmod(u, L_t)
                        if any(((x + dx) % L_t) * L_t + ((y + dy) % L_t) in Iset for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]):
                            ok = False
                            break
                    if ok:
                        p = 1.0 + 0j
                        for u in Iset:
                            p *= w_single[zb[u]]
                        val += p
        phi_t3_bf[z_idx] = val

    # Contract A2 using row-by-row transfer (3 vertical legs each dim 3 => 27x27 matrix, exact!)
    def row_transfer(z_row):
        # T[y_in_0,y_in_1,y_in_2 ; y_out_0,y_out_1,y_out_2]
        M = np.zeros((27, 27), dtype=complex)
        for xi0, xi1, xi2 in itertools.product(range(3), repeat=3):
            for yi in itertools.product(range(3), repeat=3):
                for yo in itertools.product(range(3), repeat=3):
                    val = (
                        A2[xi0, xi1, yi[0], yo[0], z_row[0]]
                        * A2[xi1, xi2, yi[1], yo[1], z_row[1]]
                        * A2[xi2, xi0, yi[2], yo[2], z_row[2]]
                    )
                    if val != 0:
                        r_i = yi[0] * 9 + yi[1] * 3 + yi[2]
                        r_o = yo[0] * 9 + yo[1] * 3 + yo[2]
                        M[r_i, r_o] += val
        return M

    row_mats = {bits: row_transfer(bits) for bits in itertools.product(range(q), repeat=3)}
    for z_idx in range(q ** (L_t * L_t)):
        zb = [(z_idx >> (L_t * L_t - 1 - u)) & 1 for u in range(L_t * L_t)]
        M = row_mats[tuple(zb[0:3])] @ row_mats[tuple(zb[3:6])] @ row_mats[tuple(zb[6:9])]
        phi_t3_peps[z_idx] = np.trace(M)

    t3_peps_err = float(np.max(np.abs(phi_t3_peps - phi_t3_bf)))
    assert t3_peps_err < 1e-13, t3_peps_err

    n_odd = check_2d_bijection_odd_R1(3)
    res_even = check_2d_bijection_even_R1(7)

    return {
        "ring_L6_K2_TI_PEPS_max_err": peps_err,
        "ring_L6_K2_bond_dim": D,
        "torus_T3_K1_TI_PEPS_max_err": t3_peps_err,
        "torus_T3_K1_bond_dim": 3,
        "torus_T3_odd_R1_valid_configs": n_odd,
        "torus_T7_even_R1_check": res_even,
    }


def verify_3x3_torus_models() -> dict:
    """End-to-end exact checks on the 3x3 square torus (dim=512) for three regimes."""
    I, X, Y, Z = pauli_mats()
    L = 3
    N = L * L
    dim = 1 << N
    nn_edges = []
    nnn_edges = []
    for x in range(L):
        for y in range(L):
            u = x * L + y
            nn_edges.append((u, ((x + 1) % L) * L + y))
            nn_edges.append((u, x * L + ((y + 1) % L)))
            nnn_edges.append((u, ((x + 1) % L) * L + ((y + 1) % L)))
            nnn_edges.append((u, ((x + 1) % L) * L + ((y - 1) % L)))

    def basis_state_vec(bit_val: int) -> np.ndarray:
        v = np.zeros(dim, dtype=complex)
        v[bit_val] = 1.0
        return v

    # Note: for high-field X basis, rotate X -> Z (i.e. swap X and Z in Hamiltonian) so |0...0> is GS of H0!
    def build_model(kind: str):
        H0 = np.zeros((dim, dim), dtype=complex)
        V = np.zeros((dim, dim), dtype=complex)
        if kind == "tfim_high_field":
            # Original: H = -h sum X_v - sum Z_u Z_v - b sum Z_v, h=10, b=0.4 (Delta0 = 20)
            # Rotate X <-> Z: H0 = 2h sum (I - Z_v)/2, V = -sum X_u X_v - b sum X_v
            h, b = 10.0, 0.4
            Delta0 = 2.0 * h
            for v in range(N):
                H0 += h * (np.eye(dim) - kron_op(N, {v: Z}))
                V += -b * kron_op(N, {v: X})
            for u, v in nn_edges:
                V += -kron_op(N, {u: X, v: X})
        elif kind == "tfim_low_field_b_pos":
            # H0 = sum (I - Z_u Z_v) + b sum (I - Z_v), V = -h sum X_v, b=0.8, h=0.25 (Delta0 = 2b = 1.6)
            b, h = 0.8, 0.25
            Delta0 = 2.0 * b
            for u, v in nn_edges:
                H0 += np.eye(dim) - kron_op(N, {u: Z, v: Z})
            for v in range(N):
                H0 += b * (np.eye(dim) - kron_op(N, {v: Z}))
                V += -h * kron_op(N, {v: X})
        elif kind == "frustrated_nn_chiral":
            # Non-stoquastic frustrated complex-Hermitian nearest-neighbor perturbation
            # (antiferromagnetic +X_u X_v, chiral X_u Y_v, Y_v) of gapped on-site H0 (Delta0 = 1)
            Delta0 = 1.0
            for v in range(N):
                H0 += 0.5 * (np.eye(dim) - kron_op(N, {v: Z}))
                V += 0.05 * kron_op(N, {v: Y})
            for u, v in nn_edges:
                V += 0.08 * kron_op(N, {u: X, v: X}) + 0.05 * kron_op(N, {u: X, v: Y})
        else:
            raise ValueError(kind)
        return H0, V, Delta0

    out = {}
    for kind in ["tfim_high_field", "tfim_low_field_b_pos", "frustrated_nn_chiral"]:
        H0, V, Delta0 = build_model(kind)
        H = H0 + V
        assert np.allclose(H, H.conj().T)
        evals, evecs = la.eigh(H)
        gap = float(evals[1] - evals[0])
        gs = evecs[:, 0]
        assert gap >= 0.5 * Delta0, (kind, gap, Delta0)

        # Verify |<0|gs>|^2 > 0.5 and extract exact disjoint-nonadjacent polymer
        # activities W_Z(z_Z) of gs[z] / gs[0] (NO logarithm needed — handles
        # exact zeros from Z_2 symmetry too!):
        #   gs[z] / gs[0] = sum_{{Z_i} pairwise dist > 1} prod W_{Z_i}(z_{Z_i}),
        # with W_Z(z_Z) nonzero only when S(z_Z) = Z (for this exact support-based
        # check, matching the K-cutoff polymer sum Phi_K(z)).
        ov0 = float(abs(gs[0]) ** 2)
        assert ov0 > 0.5, (kind, ov0)

        def bits_to_set(z: int) -> frozenset[int]:
            return frozenset(v for v in range(N) if (z >> (N - 1 - v)) & 1)

        def set_to_bits(S: frozenset[int]) -> int:
            z = 0
            for v in S:
                z |= 1 << (N - 1 - v)
            return z

        def is_conn_torus(S: frozenset[int]) -> bool:
            if not S:
                return False
            s0 = next(iter(S))
            vis = {s0}
            dq = deque([s0])
            while dq:
                u = dq.popleft()
                ux, uy = divmod(u, L)
                for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                    w = ((ux + dx) % L) * L + ((uy + dy) % L)
                    if w in S and w not in vis:
                        vis.add(w)
                        dq.append(w)
            return len(vis) == len(S)

        def conn_comps_torus(S: frozenset[int]) -> list[frozenset[int]]:
            rem = set(S)
            comps = []
            while rem:
                s0 = next(iter(rem))
                vis = {s0}
                dq = deque([s0])
                while dq:
                    u = dq.popleft()
                    ux, uy = divmod(u, L)
                    for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                        w = ((ux + dx) % L) * L + ((uy + dy) % L)
                        if w in rem and w not in vis:
                            vis.add(w)
                            dq.append(w)
                rem -= vis
                comps.append(frozenset(vis))
            return comps

        # Compute exact polymer weights W_Z for all connected Z subset T_3 with |Z| <= 3
        # Note: for Z_i pairwise at distance > 1, their union is S and they are literally
        # the connected components of S! So W_Z = gs[set_to_bits(Z)] / gs[0] for any
        # connected Z (since no two distinct components can be adjacent!), and Phi_K(z)
        # equals gs[z]/gs[0] whenever every connected component of S(z) has size <= K,
        # factoring across components of size <= K!
        # Wait: even better, compute exact recursive activities W_Z over ALL subsets Z
        # with d(Z_i, Z_j) > 1 (using connected components of S(z) directly):
        ratio = gs / gs[0]
        W_conn = {}
        max_W_by_k = {1: 0.0, 2: 0.0, 3: 0.0}
        for k in [1, 2, 3]:
            for comb in itertools.combinations(range(N), k):
                Zc = frozenset(comb)
                if is_conn_torus(Zc):
                    val = complex(ratio[set_to_bits(Zc)])
                    W_conn[Zc] = val
                    max_W_by_k[k] = max(max_W_by_k[k], abs(val))

        errs = {}
        for K in [1, 2, 3]:
            phi = np.zeros(dim, dtype=complex)
            for z in range(dim):
                S = bits_to_set(z)
                if not S:
                    phi[z] = 1.0
                    continue
                comps = conn_comps_torus(S)
                if all(len(c) <= K for c in comps):
                    prod = 1.0 + 0j
                    for c in comps:
                        prod *= W_conn[c]
                    phi[z] = prod
            phi /= np.linalg.norm(phi)
            overlap = abs(np.vdot(phi, gs))
            errs[f"K={K}"] = float(math.sqrt(max(0.0, 2.0 - 2.0 * overlap)))

        assert errs["K=3"] < errs["K=1"], (kind, errs)
        assert errs["K=3"] < 0.05, (kind, errs)

        out[kind] = {
            "Delta0": Delta0,
            "gap": round(gap, 6),
            "gap_over_Delta0": round(gap / Delta0, 6),
            "abs_overlap_0_sq": round(ov0, 6),
            "max_abs_W_k1_3": [float(f"{max_W_by_k[k]:.3e}") for k in [1, 2, 3]],
            "norm_err_polymer_K1_3": {k: float(f"{v:.3e}") for k, v in errs.items()},
        }
    return out


def verify_translation_covariance() -> dict:
    """Verify Lemma 3(5) and Lemma 5(1) spatial covariance via translation averaging.

    Constructs strictly translation-invariant, chiral, complex-Hermitian Hamiltonians
    H = H_0 + V whose given decomposition {v_b} breaks translation covariance by moving
    site 0's single-site term onto the adjacent bond {0, 1}. Confirms:
    - the non-covariant decomposition breaks covariance of w_T^open, w_T^per, and M_1;
    - the translation-averaged labelled decomposition (r, b) -> L^{-1} U_r v_b U_r^dagger
      on 1D periodic rings (multiplicity L * M1, norm lambda / L; exact analogue of
      L^2 * M1, lambda / L^2 on T_L) preserves V, cancels L in the Lemma 3 condition
      2 * M1_tilde * tau * eps_tilde * exp(tau * r0) = 2 * M1 * tau * eps * exp(tau * r0) <= 1,
      restores exact covariance of w_T^open (C_3, T=2), w_T^per (C_2, T=3), and
      M_1 (C_4, T=1, with disconnected pairs {0},{2} and {1},{3}), reproduces
      scipy.linalg.expm identically, and satisfies |w(gamma)| <= e^{-mu1 |gamma|}.
    """
    _, X, Y, Z = pauli_mats()

    def shift_bits(z: int, n: int, theta: int) -> int:
        # (theta(z))_v = z_{v - theta mod n}, site v at bit position (n - 1 - v)
        out = 0
        for v in range(n):
            src = (v - theta) % n
            bit = (z >> (n - 1 - src)) & 1
            out |= bit << (n - 1 - v)
        return out

    def shift_op(op: np.ndarray, n: int, theta: int) -> np.ndarray:
        dim = 1 << n
        perm = [shift_bits(z, n, theta) for z in range(dim)]
        inv_perm = [0] * dim
        for z, pz in enumerate(perm):
            inv_perm[pz] = z
        return op[np.ix_(inv_perm, inv_perm)]

    def shift_set(S: frozenset[int], n: int, theta: int) -> frozenset[int]:
        return frozenset((v + theta) % n for v in S)

    def shift_poly(poly: frozenset[tuple[int, int]], n: int, theta: int) -> frozenset[tuple[int, int]]:
        return frozenset(((v + theta) % n, m) for v, m in poly)

    def translate_avg(terms: list[tuple[frozenset[int], np.ndarray]], n: int):
        out = []
        for r in range(n):
            for S, op in terms:
                out.append((shift_set(S, n, r), shift_op(op, n, r) / n))
        return out

    def max_vertex_mult(terms: list[tuple[frozenset[int], np.ndarray]], n: int) -> int:
        return max(sum(1 for S, _ in terms if v in S) for v in range(n))

    def slice_matrix_generic(
        gm: frozenset[int],
        zin: dict[int, int],
        zout: dict[int, int],
        n: int,
        E0_diag: np.ndarray,
        v_terms: list[tuple[frozenset[int], np.ndarray]],
        tau: float,
    ) -> complex:
        sites = sorted(gm)
        k = len(sites)
        dim = 1 << k
        idx_map = [
            sum(((a >> (k - 1 - pos)) & 1) << (n - 1 - s) for pos, s in enumerate(sites))
            for a in range(dim)
        ]
        h0_loc = np.diag([E0_diag[full] for full in idx_map]).astype(complex)
        avail = [(S, op[np.ix_(idx_map, idx_map)]) for S, op in v_terms if S.issubset(gm)]
        in_idx = sum(zin[s] << (k - 1 - pos) for pos, s in enumerate(sites))
        out_idx = sum(zout[s] << (k - 1 - pos) for pos, s in enumerate(sites))
        must_hit = [s for s in sites if zin[s] == 0 and zout[s] == 0]
        total = 0j
        for r in range(len(must_hit) + 1):
            for U in itertools.combinations(must_hit, r):
                U_set = set(U)
                v_sum = np.zeros((dim, dim), dtype=complex)
                for S, loc in avail:
                    if not (S & U_set):
                        v_sum += loc
                total += ((-1) ** r) * la.expm(-tau * (h0_loc + v_sum))[out_idx, in_idx]
        return total

    def enum_polymers(n: int, T: int, adj_fn) -> list[frozenset[tuple[int, int]]]:
        cubes = [(u, m) for m in range(T) for u in range(n)]
        polys = []
        for mask in range(1, 1 << len(cubes)):
            S = [cubes[i] for i in range(len(cubes)) if (mask >> i) & 1]
            vis = {S[0]}
            dq = deque([S[0]])
            while dq:
                x = dq.popleft()
                for y in S:
                    if y not in vis and adj_fn(x, y):
                        vis.add(y)
                        dq.append(y)
            if len(vis) == len(S):
                polys.append(frozenset(S))
        return polys

    def poly_weight_open(
        gamma: frozenset[tuple[int, int]],
        z_top: dict[int, int],
        n: int,
        T: int,
        E0_diag: np.ndarray,
        v_terms: list[tuple[frozenset[int], np.ndarray]],
        tau: float,
    ) -> complex:
        slices = [frozenset(u for u, m in gamma if m == mm) for mm in range(T)]
        internal = [(mm, u) for mm in range(1, T) for u in sorted(slices[mm - 1] & slices[mm])]
        total = 0j
        for vals in itertools.product([0, 1], repeat=len(internal)):
            bd = dict(zip(internal, vals))
            prod = 1.0 + 0j
            for mm in range(T):
                gm = slices[mm]
                if not gm:
                    continue
                zin = {u: (0 if mm == 0 else bd.get((mm, u), 0)) for u in gm}
                zout = {u: (z_top[u] if mm == T - 1 else bd.get((mm + 1, u), 0)) for u in gm}
                prod *= slice_matrix_generic(gm, zin, zout, n, E0_diag, v_terms, tau)
                if prod == 0:
                    break
            total += prod
        return total

    def poly_weight_per(
        gamma: frozenset[tuple[int, int]],
        n: int,
        T: int,
        E0_diag: np.ndarray,
        v_terms: list[tuple[frozenset[int], np.ndarray]],
        tau: float,
    ) -> complex:
        slices = [frozenset(u for u, m in gamma if m == mm) for mm in range(T)]
        internal = [(mm, u) for mm in range(T) for u in sorted(slices[(mm - 1) % T] & slices[mm])]
        total = 0j
        for vals in itertools.product([0, 1], repeat=len(internal)):
            bd = dict(zip(internal, vals))
            prod = 1.0 + 0j
            for mm in range(T):
                gm = slices[mm]
                if not gm:
                    continue
                zin = {u: bd.get((mm, u), 0) for u in gm}
                zout = {u: bd.get(((mm + 1) % T, u), 0) for u in gm}
                prod *= slice_matrix_generic(gm, zin, zout, n, E0_diag, v_terms, tau)
                if prod == 0:
                    break
            total += prod
        return total

    # Case 1: C_3, T=2 open amplitudes with non-covariant singleton-to-bond move
    tau = 2.0
    mu1 = tau - math.log(2.0) - 1.0
    assert mu1 > 0
    eps = 0.001
    r0 = 2

    n3, T2 = 3, 2
    H0_3 = sum(0.5 * (np.eye(8) - kron_op(n3, {v: Z})) for v in range(n3))
    E0_3 = np.real(np.diag(H0_3))
    # Move site 0's single-site term onto bond {0, 1}, keeping sites 1 and 2 as singletons
    v_terms_3_noncov = [
        (frozenset([0, 1]), eps * kron_op(n3, {0: 0.6 * X + 0.3 * Y})),
        (frozenset([1]), eps * kron_op(n3, {1: 0.6 * X + 0.3 * Y})),
        (frozenset([2]), eps * kron_op(n3, {2: 0.6 * X + 0.3 * Y})),
    ] + [
        (
            frozenset([v, (v + 1) % n3]),
            eps * 0.5 * (kron_op(n3, {v: X, (v + 1) % n3: X}) + 0.4 * kron_op(n3, {v: X, (v + 1) % n3: Y})),
        )
        for v in range(n3)
    ]
    V_3 = sum(op for _, op in v_terms_3_noncov)
    assert np.allclose(V_3, V_3.conj().T)
    for theta in range(n3):
        assert np.allclose(shift_op(H0_3, n3, theta), H0_3, atol=1e-15)
        assert np.allclose(shift_op(V_3, n3, theta), V_3, atol=1e-15)
    v_terms_3_avg = translate_avg(v_terms_3_noncov, n3)
    assert np.allclose(sum(op for _, op in v_terms_3_avg), V_3, atol=1e-15)
    M1_3 = max_vertex_mult(v_terms_3_noncov, n3)
    M1_3_avg = max_vertex_mult(v_terms_3_avg, n3)
    M1_3_bound = n3 * M1_3
    lam_3 = max(float(np.linalg.norm(op, 2)) for _, op in v_terms_3_noncov)
    lam_3_avg = max(float(np.linalg.norm(op, 2)) for _, op in v_terms_3_avg)
    assert M1_3 == 4 and M1_3_avg <= M1_3_bound
    assert abs(lam_3_avg - lam_3 / n3) < 1e-15
    assert tau * lam_3 <= 1.0 and 2.0 * M1_3 * tau * lam_3 * math.exp(tau * r0) <= 1.0
    assert tau * lam_3_avg <= 1.0 and abs(M1_3_bound * lam_3_avg - M1_3 * lam_3) < 1e-15

    def adj_c3_open(c1, c2):
        u, m1 = c1
        v, m2 = c2
        return (m1 == m2 and u != v) or (u == v and abs(m1 - m2) == 1)

    polys_3 = enum_polymers(n3, T2, adj_c3_open)
    pw3_nc = {}
    pw3_avg = {}
    max_ratio_3 = 0.0
    for z in range(1 << n3):
        zb = {u: (z >> (n3 - 1 - u)) & 1 for u in range(n3)}
        for p in polys_3:
            pw3_nc[(p, z)] = poly_weight_open(p, zb, n3, T2, E0_3, v_terms_3_noncov, tau)
            val = poly_weight_open(p, zb, n3, T2, E0_3, v_terms_3_avg, tau)
            pw3_avg[(p, z)] = val
            ratio = abs(val) / math.exp(-mu1 * len(p))
            max_ratio_3 = max(max_ratio_3, ratio)
            assert ratio <= 1.0 + 1e-12

    max_cov_err_3_nc = max(
        abs(pw3_nc[(shift_poly(p, n3, th), shift_bits(z, n3, th))] - pw3_nc[(p, z)])
        for p in polys_3 for z in range(1 << n3) for th in (1, 2)
    )
    max_cov_err_3_avg = max(
        abs(pw3_avg[(shift_poly(p, n3, th), shift_bits(z, n3, th))] - pw3_avg[(p, z)])
        for p in polys_3 for z in range(1 << n3) for th in (1, 2)
    )
    assert max_cov_err_3_nc > 1e-4, max_cov_err_3_nc
    assert max_cov_err_3_avg < 1e-14, max_cov_err_3_avg

    U3_exact = la.expm(-T2 * tau * (H0_3 + V_3))
    max_amp_err_3 = 0.0
    for z in range(1 << n3):
        must_top = {(u, T2 - 1) for u in range(n3) if (z >> (n3 - 1 - u)) & 1}

        def rec3(idx, chosen, covered, prod):
            if idx == len(polys_3):
                return prod if must_top.issubset(covered) else 0j
            res = rec3(idx + 1, chosen, covered, prod)
            p = polys_3[idx]
            w = pw3_avg[(p, z)]
            if w != 0 and all(not any(c1 == c2 or adj_c3_open(c1, c2) for c1 in p for c2 in c) for c in chosen):
                res += rec3(idx + 1, chosen + [p], covered | p, prod * w)
            return res

        err = abs(rec3(0, [], set(), 1.0 + 0j) - U3_exact[z, 0])
        max_amp_err_3 = max(max_amp_err_3, err)
        assert err < 1e-14

    # Case 2: C_2, T=3 periodic trace with non-covariant singleton-to-bond move
    n2, T3 = 2, 3
    H0_2 = 0.5 * (np.eye(4) - kron_op(2, {0: Z})) + 0.5 * (np.eye(4) - kron_op(2, {1: Z}))
    E0_2 = np.real(np.diag(H0_2))
    v_terms_2_noncov = [
        (frozenset([0, 1]), eps * kron_op(2, {0: 0.6 * X + 0.3 * Y})),
        (frozenset([1]), eps * kron_op(2, {1: 0.6 * X + 0.3 * Y})),
        (frozenset([0, 1]), eps * 0.4 * kron_op(2, {0: X, 1: Y})),
        (frozenset([0, 1]), eps * 0.4 * kron_op(2, {0: Y, 1: X})),
    ]
    V_2 = sum(op for _, op in v_terms_2_noncov)
    assert np.allclose(V_2, V_2.conj().T)
    assert np.allclose(shift_op(V_2, n2, 1), V_2, atol=1e-15)
    v_terms_2_avg = translate_avg(v_terms_2_noncov, n2)
    assert np.allclose(sum(op for _, op in v_terms_2_avg), V_2, atol=1e-15)
    M1_2 = max_vertex_mult(v_terms_2_noncov, n2)
    M1_2_avg = max_vertex_mult(v_terms_2_avg, n2)
    M1_2_bound = n2 * M1_2
    lam_2 = max(float(np.linalg.norm(op, 2)) for _, op in v_terms_2_noncov)
    assert M1_2 == 4 and M1_2_avg <= M1_2_bound
    assert tau * lam_2 <= 1.0 and 2.0 * M1_2 * tau * lam_2 * math.exp(tau * r0) <= 1.0

    def adj_c2_per(c1, c2):
        u, m1 = c1
        v, m2 = c2
        return (m1 == m2 and u != v) or (u == v and (m1 - m2) % T3 in (1, T3 - 1))

    polys_2 = enum_polymers(n2, T3, adj_c2_per)
    pw2_nc = {p: poly_weight_per(p, n2, T3, E0_2, v_terms_2_noncov, tau) for p in polys_2}
    pw2_avg = {p: poly_weight_per(p, n2, T3, E0_2, v_terms_2_avg, tau) for p in polys_2}
    max_ratio_2 = max(abs(val) / math.exp(-mu1 * len(p)) for p, val in pw2_avg.items())
    assert max_ratio_2 <= 1.0 + 1e-12
    max_cov_err_2_nc = max(abs(pw2_nc[shift_poly(p, n2, 1)] - pw2_nc[p]) for p in polys_2)
    max_cov_err_2_avg = max(abs(pw2_avg[shift_poly(p, n2, 1)] - pw2_avg[p]) for p in polys_2)
    assert max_cov_err_2_nc > 1e-7, max_cov_err_2_nc
    assert max_cov_err_2_avg < 1e-14, max_cov_err_2_avg

    tr2_exact = np.trace(la.expm(-T3 * tau * (H0_2 + V_2)))

    def rec2(idx, chosen, prod):
        if idx == len(polys_2):
            return prod
        res = rec2(idx + 1, chosen, prod)
        p = polys_2[idx]
        w = pw2_avg[p]
        if w != 0 and all(not any(c1 == c2 or adj_c2_per(c1, c2) for c1 in p for c2 in c) for c in chosen):
            res += rec2(idx + 1, chosen + [p], prod * w)
        return res

    tr2_err = abs(rec2(0, [], 1.0 + 0j) - tr2_exact)
    assert tr2_err < 1e-14

    # Case 3: C_4, T=1 exact Lemma 5(1) spatial polymer weights M_1(Z; z_Z)
    # (includes disconnected compatible pairs {0},{2} and {1},{3}; P_0 is empty so Xi_0(1)=1)
    n4, T1 = 4, 1
    H0_4 = sum(0.5 * (np.eye(16) - kron_op(n4, {v: Z})) for v in range(n4))
    E0_4 = np.real(np.diag(H0_4))
    v_terms_4_noncov = [
        (frozenset([0, 1]), eps * kron_op(n4, {0: 0.6 * X + 0.3 * Y})),
        (frozenset([1]), eps * kron_op(n4, {1: 0.6 * X + 0.3 * Y})),
        (frozenset([2]), eps * kron_op(n4, {2: 0.6 * X + 0.3 * Y})),
        (frozenset([3]), eps * kron_op(n4, {3: 0.6 * X + 0.3 * Y})),
    ] + [
        (
            frozenset([v, (v + 1) % n4]),
            eps * 0.5 * (kron_op(n4, {v: X, (v + 1) % n4: X}) + 0.4 * kron_op(n4, {v: X, (v + 1) % n4: Y})),
        )
        for v in range(n4)
    ]
    V_4 = sum(op for _, op in v_terms_4_noncov)
    assert np.allclose(V_4, V_4.conj().T)
    for theta in range(n4):
        assert np.allclose(shift_op(V_4, n4, theta), V_4, atol=1e-15)
    v_terms_4_avg = translate_avg(v_terms_4_noncov, n4)
    assert np.allclose(sum(op for _, op in v_terms_4_avg), V_4, atol=1e-15)
    M1_4 = max_vertex_mult(v_terms_4_noncov, n4)
    M1_4_avg = max_vertex_mult(v_terms_4_avg, n4)
    M1_4_bound = n4 * M1_4
    lam_4 = max(float(np.linalg.norm(op, 2)) for _, op in v_terms_4_noncov)
    lam_4_avg = max(float(np.linalg.norm(op, 2)) for _, op in v_terms_4_avg)
    assert M1_4 == 4 and M1_4_avg <= M1_4_bound
    assert abs(lam_4_avg - lam_4 / n4) < 1e-15
    assert tau * lam_4 <= 1.0 and 2.0 * M1_4 * tau * lam_4 * math.exp(tau * r0) <= 1.0

    def dist_c4(u, v):
        return min((u - v) % n4, (v - u) % n4)

    def adj_c4_open(c1, c2):
        return c1[1] == c2[1] and dist_c4(c1[0], c2[0]) == 1

    polys_4 = enum_polymers(n4, T1, adj_c4_open)  # 13 connected subsets of C_4
    assert len(polys_4) == 13
    M1_nc = {}
    M1_avg = {}
    max_ratio_4 = 0.0
    for z in range(1 << n4):
        zb = {u: (z >> (n4 - 1 - u)) & 1 for u in range(n4)}
        for p in polys_4:
            M1_nc[(p, z)] = poly_weight_open(p, zb, n4, T1, E0_4, v_terms_4_noncov, tau)
            val = poly_weight_open(p, zb, n4, T1, E0_4, v_terms_4_avg, tau)
            M1_avg[(p, z)] = val
            ratio = abs(val) / math.exp(-mu1 * len(p))
            max_ratio_4 = max(max_ratio_4, ratio)
            assert ratio <= 1.0 + 1e-12
    max_cov_err_4_nc = max(
        abs(M1_nc[(shift_poly(p, n4, th), shift_bits(z, n4, th))] - M1_nc[(p, z)])
        for p in polys_4 for z in range(1 << n4) for th in (1, 2, 3)
    )
    max_cov_err_4_avg = max(
        abs(M1_avg[(shift_poly(p, n4, th), shift_bits(z, n4, th))] - M1_avg[(p, z)])
        for p in polys_4 for z in range(1 << n4) for th in (1, 2, 3)
    )
    assert max_cov_err_4_nc > 1e-4, max_cov_err_4_nc
    assert max_cov_err_4_avg < 1e-14, max_cov_err_4_avg

    U4_exact = la.expm(-T1 * tau * (H0_4 + V_4))
    max_amp_err_4 = 0.0
    for z in range(1 << n4):
        must_top = {(u, 0) for u in range(n4) if (z >> (n4 - 1 - u)) & 1}

        def rec4(idx, chosen, covered, prod):
            if idx == len(polys_4):
                return prod if must_top.issubset(covered) else 0j
            res = rec4(idx + 1, chosen, covered, prod)
            p = polys_4[idx]
            w = M1_avg[(p, z)]
            if w != 0 and all(dist_c4(u1, u2) > 1 for u1, _ in p for c in chosen for u2, _ in c):
                res += rec4(idx + 1, chosen + [p], covered | p, prod * w)
            return res

        err = abs(rec4(0, [], set(), 1.0 + 0j) - U4_exact[z, 0])
        max_amp_err_4 = max(max_amp_err_4, err)
        assert err < 1e-14

    return {
        "tau": tau,
        "mu1": round(mu1, 6),
        "C3_T2_open": {
            "M1_orig": M1_3,
            "M1_avg": M1_3_avg,
            "M1_avg_bound": M1_3_bound,
            "M1_lambda_product_check": float(abs(M1_3_bound * lam_3_avg - M1_3 * lam_3)),
            "noncov_max_shift_err": float(max_cov_err_3_nc),
            "avg_max_shift_err": float(max_cov_err_3_avg),
            "avg_max_open_amp_err": float(max_amp_err_3),
            "avg_max_single_poly_ratio": float(max_ratio_3),
        },
        "C2_T3_periodic": {
            "M1_orig": M1_2,
            "M1_avg": M1_2_avg,
            "M1_avg_bound": M1_2_bound,
            "noncov_max_shift_err": float(max_cov_err_2_nc),
            "avg_max_shift_err": float(max_cov_err_2_avg),
            "avg_trace_err": float(tr2_err),
            "avg_max_single_poly_ratio": float(max_ratio_2),
        },
        "C4_T1_M1_spatial": {
            "spatial_polymers": len(polys_4),
            "M1_orig": M1_4,
            "M1_avg": M1_4_avg,
            "M1_avg_bound": M1_4_bound,
            "noncov_max_shift_err": float(max_cov_err_4_nc),
            "avg_max_shift_err": float(max_cov_err_4_avg),
            "avg_max_f1_err": float(max_amp_err_4),
            "avg_max_single_poly_ratio": float(max_ratio_4),
        },
    }


def main() -> None:
    cases = [
        certify_constants("TFIM_long_high_field", q=2, R0=0, r0=2, M1=5, Delta0_num=1, Delta0_den=1, a_num=1, a_den=1),
        certify_constants("TFIM_long_low_field_b_pos", q=2, R0=1, r0=1, M1=1, Delta0_num=1, Delta0_den=1, a_num=1, a_den=1),
        certify_constants("Frustrated_J1J2_plaquette", q=2, R0=0, r0=4, M1=4, Delta0_num=1, Delta0_den=1, a_num=1, a_den=1),
        certify_constants("Classical_R0_2_perturbed", q=2, R0=2, r0=2, M1=5, Delta0_num=1, Delta0_den=1, a_num=1, a_den=1),
        certify_constants("TFIM_high_field_sublinear_p", q=2, R0=0, r0=2, M1=5, Delta0_num=1, Delta0_den=1, a_num=1, a_den=1, tau_extra=60),
    ]
    animals = verify_animal_bounds()
    penrose = verify_penrose_identity()
    kp = verify_kp_cluster_expansion()
    factor = verify_active_cube_factorization()
    peps = verify_peps_construction()
    models = verify_3x3_torus_models()
    cov = verify_translation_covariance()

    summary = {
        "status": "PASS",
        "problem": "PC-12186",
        "certified_cases": cases,
        "animal_bounds": animals,
        "penrose_identity": penrose,
        "kotecky_preiss": kp,
        "active_cube_factorization": factor,
        "peps_construction": peps,
        "torus_3x3_models": models,
        "translation_covariance": cov,
    }
    print(json.dumps(summary, separators=(",", ":")))


if __name__ == "__main__":
    main()
