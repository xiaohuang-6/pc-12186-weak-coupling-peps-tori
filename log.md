# Research Log — PC-12186

## 1. Duplicate and Prior-Literature Check
- GitHub search (`gh issue list --state all`) for `PC-12186` and `012186`: 0 matches. Broader searches for `PEPS` (12 issues) and `torus` (234 issues) checked; no duplicate solution to PC-12186.
- Local `accepted.json` and online `commons_contributions.json`: `12186` absent from both.
- Primary sources opened and read directly:
  - Cirac, Garre-Rubio, Pérez-García (2019), `https://arxiv.org/abs/1903.09439` (TeX source, Sec. 2.2 global/local PEPS questions on tori).
  - OpenAI Math Release (Sept 24, 2026), *Polynomial PEPS approximation of gapped square-grid ground states* (`00-introduction.tex`, `00-history.tex`, `01-preliminaries.tex`, `07-assembly.tex`, `08-companion-interface.tex`) and companion *A two-dimensional area law from a global spectral gap* (`00-introduction.tex`, `00-history.tex`, `01-preliminaries.tex`). Confirmed the Sept 2026 theorem applies to nearest-neighbor Hamiltonians on open squares $\Lambda_L$, leaving periodic boundary conditions (tori) and general finite ranges outside its statement.
  - Yarotsky (2006), `https://arxiv.org/abs/math-ph/0412040` (abstract).
  - Molnár, Schuch, Verstraete, Cirac (2015), `https://arxiv.org/abs/1406.2973` (abstract).
  - Cirac, Trivedi (2026), `https://arxiv.org/abs/2611.17936` (abstract).
  - Ueltschi (2004), `https://arxiv.org/abs/math-ph/0304003` (abstract).
  - Fernández, Procacci (2007), `https://arxiv.org/abs/math-ph/0605041` (abstract).
- No prior theorem was found giving a self-contained polynomial-bond (and translation-invariant for $L\ge L_0$) PEPS approximation on $L\times L$ square tori with global Hilbert-space error $\le L^{-a}$ in the weak-coupling interacting regime around arbitrary finite-range diagonal gapped Hamiltonians.

## 2. Proof Development and Obstacles Caught
1. **Naive torus-to-open-square folding rejected:** Folding $T_L$ into a 4-layer open square $\Lambda_{\lceil L/2\rceil}$ produces a gapped open-square Hamiltonian, but unfolding a generic folded PEPS couples antipodal sites and does not yield polynomial bond dimension (a Bell-pair gas between $x$ and $L-1-x$ is a product state when folded yet has volume-law entanglement on $T_L$).
2. **Naive recursive Schrieffer–Wolff majorant rejected:** A naive $\ell^1$ power-series majorant for recursive $W^{[n]}=\mathcal{O}([S^{[1]},O^{[n-1]}])$ picks up combinatorial factors of $n$ from hitting interior sites of a size-$n$ cluster; switching to a discrete-time active-cube Dyson polymer expansion avoids this entirely.
3. **Multiplicative pointwise amplitude error bug caught:** Initially attempting $|\Phi_K(z)/f_T(z)-1|\le L^{-a}$ uniformly over all $z\in\{0,\dots,q-1\}^{T_L}$ fails on exponentially rare configurations such as $z=(1,\dots,1)$ when $V$ flips pairs rather than single spins. Fixed cleanly by expressing all three inner products $\|f_T\|_2^2$, $\langle\Phi_{K,T}|f_T\rangle$, and $\|\Phi_{K,T}\|_2^2$ as spatial polymer partition functions and applying Kotecký–Preiss to their logarithms directly, yielding global $L^2$-norm error $\le\frac{1}{2}L^{-a}$ without dividing by $f_T(z)$ or $f_T(\mathbf{0})$ (and without any positivity or $\mathbb{Z}_2$-breaking assumption).
4. **Even vs. odd $R_1$ and torus wrap-around checks caught:** For general range $R_0$, setting $R_1=\max(1,R_0)$ and $\rho=\lfloor R_1/2\rfloor$ requires distinguishing even $R_1$ (allowing `b+-` between disjoint $\widehat{Z}_i,\widehat{Z}_j$) from odd $R_1$ (forbidding `b+-`), and requires $L\ge (2K+1)R_1+1$ (not just $L>2K$) so that the covering map $\mathbb{Z}^2\to T_L$ preserves all distances $\le R_1$ on $B_{\ell^1}(\tilde{u},R_1 K)$.
5. **Monotonicity check on $L_0$ tightened:** In `verify.py`, replaced `K_upper=ceil(K_cont)` with `f(x)=x-R_1(2(K_cont+1)+1)>=1` and `f'(x)>=0` at $L_0$, verified in `flint.arb`, certifying $L\ge (2K(L)+1)R_1+1$ for all $L\ge L_0$.
6. **Exact decimal rounding check:** Every lower/upper bound string produced by `verify.py` is rounded with `Decimal` `ROUND_FLOOR`/`ROUND_CEILING` and verified directly back against the 80-digit `flint.arb` ball (`arb(cand) <= x` / `x <= arb(cand)`).

## 3. Verification Debugging Notes
- First run failed at exact-equality `arb` assertions (`e_alpha > 4*B_sp`, `kp_st_lhs <= a0`, `step3_lhs <= delta_step3`); added tiny strict margins (`1/100`, `1/1000`, `1/10000`) to `tau_min`, `gap_st`/`gap_sp`, and `delta_step3`/`delta0`.
- `verify_kp_cluster_expansion`: initial `gen_connected` DFS missed disconnected-from-root orderings like `1-3-2`; replaced with exact `itertools.product` on $C_3$ through order $n=5$, yielding clean geometric error decay down to $1.370\times 10^{-10}$.
- `verify_3x3_torus_models`: fixed missing `Delta0 = 1.0` and shadowed loop variable `Z`; switched from `log`-Möbius (which blows up under $\mathbb{Z}_2$ parity where single-spin amplitudes vanish/are tiny) to direct support-polymer truncation matching the theorem's no-logarithm construction, and replaced diagonal $J_2$ with pure nearest-neighbor frustrated non-stoquastic complex-Hermitian terms so connectivity matches $T_3$.
- Added an exact 2D square-torus TI PEPS row-transfer contraction test on $T_3$ ($K=1, R_1=1, D=3$), matching brute force to $5.551\times 10^{-16}$.
- Final `python3 -B verify.py` run exited `0` with `"status":"PASS"` in ~6.6 s; output saved to `check_output.txt`.

## 4. Audit-Fix Pass (Addressing Referee Findings #159)
1. **Complex-Hermitian reality & `log Z = Psi`:** Added Lemma 3(4) (time-reversal involutions `theta_per`, `theta_open,T`, `theta_inf`), proved `Psi_T^{per}, Psi_T^{open}, E_0^{KP} in R` (via `tilde_theta` for `E_0^{KP}`), noted `Xi_0(T) = <0|e^{-(T-1)tau H}|0> > 0` by Lemma 3(1) for `T-1 >= 2`, and invoked injectivity of `exp: R -> (0, inf)` to conclude `log Z = Psi` identically even for complex-Hermitian `v_b`. Also noted `N_T^{(K_1,K_1)}(W) in R` by swapping `{Z_i} <-> {Z'_j}`, justifying `zeta_2 in R` in Lemma 5(3).
2. **Finite exhaustion of `P_inf`:** Explicitly exhausted `P_inf` by finite `P_M = {gamma in P_inf : gamma subseteq T_L x [-M, M]}` with monotone convergence to obtain eq. (5a), and noted taking a fresh disjoint copy of `gamma_0` if `gamma_0 in P` in Lemma 2(2).
3. **Exponential bound radius:** Fixed Lemma 5(3) from `|zeta| <= 1` to `|zeta| <= log 2` (since `e^{log 2} = 2` and `|zeta| <= 1/16 < log 2`).
4. **Disconnected support Remark:** Replaced `(R+1)^2` connected superset on `T_L` with the 1-line proved graph ball `S_b = B_{T_L}(x_0, R)` of size `<= v_R = 1 + 2R(R+1)`, and specified `S_b` nonempty in Theorem 1(2) and Lemma 3.
5. **Minor polish & citations:** Added verified citations for Kotecký–Preiss (*Commun. Math. Phys.* 103, 491–498, 1986) and Penrose (1967); stated TI normalization divides each site tensor by `||Phi||_2^{1/L^2}`; clarified Lemma 3 holds for `T>=1` in (1),(3) and `T>=3` in (2); updated stale `verify.py` docstrings/comments (lines 8–22 and 922–924). Re-ran `python3 -B verify.py > check_output.txt` (exit 0, PASS).
