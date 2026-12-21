# PC-12186 Partial Result: Polynomial-Bond TI PEPS on Square Tori (Weak-Coupling Regime)

This directory contains a self-contained partial result for Physics Commons problem **PC-012186** (*Polynomial-bond PEPS approximation of gapped ground states on square tori*), together with an independent numerical and interval-arithmetic verification script.

## Result Summary

For any $L \times L$ square torus $T_L = (\mathbb{Z}/L\mathbb{Z})^2$ ($L \ge 3$), any gapped finite-range diagonal (classical) Hamiltonian $H_0$ satisfying $H_0 |z\rangle \ge \Delta_0 |\{v:z_v\neq 0\}|\,|z\rangle$ (range $R_0 \ge 0$, local dimension $q \ge 2$), and any weak finite-range Hermitian perturbation $V = \sum_b v_b$ (possibly frustrated, non-stoquastic, complex-Hermitian, $|S_b|\le r_0$, vertex multiplicity $\le M_1$, $\|v_b\|\le\lambda\le\lambda_0$):

1. $H = H_0 + V$ has a unique normalized ground state $\Omega$ and uniform spectral gap $\Delta \ge \Delta_0/2$ (in fact $\ge (b_0/\tau)\Delta_0$).
2. For any prescribed $a > 0$, there exists a normalized PEPS $\Phi$ on $T_L$ with maximum bond dimension $\le C L^p$ and global Hilbert-space norm error $\min_\theta \|\Phi/\|\Phi\|_2 - e^{i\theta}\Omega\|_2 \le L^{-a}$, with $C, p, \lambda_0, L_0$ explicit and independent of $L$.
3. When $H_0$ and $V$ are translation-invariant operators on $T_L$ (no covariance assumed for the given decompositions $\{h_u\}$ or $\{v_b\}$), $\Phi$ is strictly translation-invariant for all $L \ge L_0$, and $p$ can be made arbitrarily small by shrinking $\lambda_0$ (e.g., $p \le 0.236934$ for $\tau_{\mathrm{extra}}=60$).

This covers both the high-field and low-field ($b>0$) regimes of the 2D transverse-and-longitudinal-field Ising model, arbitrary weak frustrated perturbations of gapped on-site or classical Hamiltonians, and fixed-depth local-unitary conjugates (such as perturbed 2D cluster states). It does **not** resolve PC-12186 in the arbitrary strongly interacting (non-perturbative) regime.

## Files

- `proof.md` — full self-contained proof (animal bound, Penrose/Kotecký–Preiss expansion, active-cube Dyson polymer factorization, uniqueness/uniform gap/vacuum overlap, doubled-polymer $L^2$-norm truncation, exact translation-invariant PEPS construction), certified constants table, and scope/literature notes.
- `verify.py` — standalone verification script (uses `flint`, `numpy`, `scipy`, and Python stdlib).
- `check_output.txt` — exact stdout of `python3 -B verify.py`.
- `candidate.json` — structured result summary and metadata.
- `log.md` — concise research log.

## Reproducing Verification

```bash
python3 -B verify.py
```

Expected exit code: `0`, outputting a single-line JSON report with `"status":"PASS"`.

## Reproduction and provenance

Run `sh verify.sh` in this directory. The recorded output is in [check_output.txt](check_output.txt). The derivation is in [proof.md](proof.md) and the research summary in [log.md](log.md).

[Timestamped research trajectory](trace/events.jsonl) includes the recoverable research tool calls, their outputs and final verification. [Revision 1 trajectory](trace/revision_1_events.jsonl) records the recoverable tool calls, outputs, and fresh verification for Revision 1 (spatial translation covariance fix in Lemma 3(5), Lemma 5(1), Lemma 6, and Theorem 1(iii)). Each row is one pair. Timestamps are in UTC. Earlier screening results need not be part of the proof. Event names beginning with A refer to Antigravity and C to Codex. The last row records a fresh run of the packaged check. Failed attempts are retained where logged. The source harness may have truncated output. External works may be represented by their locators. Private conversation, internal reasoning, unrelated operations, local identifiers and access details are excluded or redacted. Historical commands depend on session state and should not be executed.

Original text and data are offered under CC BY 4.0 and original code under Apache-2.0. External sources remain subject to their own terms.
