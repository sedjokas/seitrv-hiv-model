"""Compact figures for the paper: fig_sim_main (2x2) and fig_est_main (3 panels). Run from the folder containing core.py."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from core import *
plt.rcParams.update({'font.size': 8.5, 'axes.grid': True, 'grid.alpha': 0.25, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'legend.fontsize': 7.5, 'lines.linewidth': 1.3, 'font.family': 'serif', 'mathtext.fontset': 'cm',
    'savefig.bbox': 'tight', 'figure.dpi': 150})
import os; os.makedirs('figures_paper', exist_ok=True)
P = base(); P['k'] = 3e-4; P['beta'] = beta_for_R0(P, 1.5); N0 = P['lam'] / P['mu']
x0 = np.array([N0 - 100, 0, 100, 0, 0, 100.])
V_COL, I_COL = '#7b3fa0', '#c0392b'
prev = lambda e: 100 * e[1:5].sum() / e[:5].sum()

fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.9))
# (a) bifurcation
r_hi = np.linspace(1.0, 3.0, 120); Vb = []
for r in r_hi:
    Q = dict(P); Q['beta'] = beta_for_R0(P, r); Vb.append(Vstar(Q))
ax[0, 0].plot(np.linspace(0.2, 1.0, 10), np.zeros(10), 'k-', label=r'$\mathcal{E}_0$ (stable)')
ax[0, 0].plot(r_hi, np.zeros_like(r_hi), 'k--', label=r'$\mathcal{E}_0$ (unstable)')
ax[0, 0].plot(r_hi, Vb, color=V_COL, label=r'$V^*$ (formula)')
mk = []
for r in [0.5, 0.8, 1.1, 1.3, 1.6, 2.0, 2.5, 3.0]:
    Q = dict(P); Q['beta'] = beta_for_R0(P, r); s = sim(Q, x0, 1500, n=300); mk.append((r, s.y[5, -1]))
ax[0, 0].plot(*zip(*mk), 'o', mfc='none', color=I_COL, ms=5, label='simulation')
ax[0, 0].set_xlabel(r'$\mathcal{R}_0$ (varying $\beta$)'); ax[0, 0].set_ylabel('Viral load at equilibrium'); ax[0, 0].legend(loc='upper left'); ax[0, 0].set_title('(a) Forward bifurcation')
# (b) V* vs k
kg = np.logspace(-6, -2.3, 60); Vk = [EE(dict(P, k=kk))[5] for kk in kg]; e0 = EE(dict(P, k=0.0))
ax[0, 1].semilogx(kg, Vk, color=V_COL); ax[0, 1].axhline(e0[5], color=V_COL, lw=0.6, ls=':'); ax[0, 1].set_ylim(0, None)
ax[0, 1].set_xlabel(r'Behavioural saturation $k$'); ax[0, 1].set_ylabel(r'$V^*$'); ax[0, 1].set_title(r'(b) Effect of $k$ at fixed $\mathcal{R}_0=1.5$ (dotted: $k=0$)')
# (c) R0 vs tau
def R0_tau(tau, ratio=None):
    Q = dict(P); Q['tau'] = tau
    if ratio is not None: Q['pT'] = ratio * Q['p']
    return R0(Q)
taus = np.linspace(0, 3, 300)
for ratio, ls in [(0.0, '-'), (0.02, '--'), (1.0, ':')]:
    ax[1, 0].plot(taus, [R0_tau(t, ratio) for t in taus], 'k', ls=ls, label=rf'$p_T/p={ratio:g}$')
ax[1, 0].axhline(1, color='gray', lw=0.7); ax[1, 0].set_ylim(0, 7); ax[1, 0].axvline(P['tau'], color=I_COL, lw=0.6, ls=':')
ax[1, 0].set_xlabel(r'ART initiation rate $\tau$ (year$^{-1}$)'); ax[1, 0].set_ylabel(r'$\mathcal{R}_0$'); ax[1, 0].legend(); ax[1, 0].set_title(r'(c) $\mathcal{R}_0$ vs. $\tau$')
# (d) V*, prevalence vs tau
tc = brentq(lambda t: R0_tau(t) - 1, 0.4, 20); tg = np.linspace(0, tc, 200, endpoint=False)
EEt = [EE(dict(P, tau=float(t))) for t in tg]
ax[1, 1].plot(tg, [e[5] for e in EEt], color=V_COL); ax[1, 1].set_xlabel(r'ART initiation rate $\tau$ (year$^{-1}$)'); ax[1, 1].set_ylabel(r'$V^*$', color=V_COL)
a2 = ax[1, 1].twinx(); a2.plot(tg, [prev(e) for e in EEt], color=I_COL, ls='--'); a2.set_ylabel('Prevalence at $\\mathcal{E}^*$ (%)', color=I_COL); a2.spines['right'].set_visible(True); a2.grid(False)
ax[1, 1].set_title(r'(d) Endemic level vs. $\tau$'); fig.tight_layout(); fig.savefig('figures_paper/fig_sim_main.pdf'); fig.savefig('figures_paper/fig_sim_main.png', dpi=160); plt.close(fig)
print('tau_c', tc, 'R0(0)', R0_tau(0.0))

# ---- estimation figure
D = json.load(open('estimation_results.json')); R = D['results']; NOBS, NFULL = D['nobs'], D['nfull']
M = ['nls', 'de', 'mcmc', 'nn']; ML = dict(nls='NLS', de='DE', mcmc='MCMC', nn='Neural')
col = dict(nls='#1f77b4', de='#e69f00', mcmc='#7b3fa0', nn='#c0392b'); tr = np.array([r['true'] for r in R])
fig = plt.figure(figsize=(7.0, 5.3)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05])
axA = fig.add_subplot(gs[0, :]); w = 0.2
for j, m in enumerate(M):
    est = np.array([r[m]['est'] for r in R]); rel = np.abs(np.exp(est - tr) - 1)
    bp = axA.boxplot([np.maximum(rel[:, p], 1e-4) for p in range(5)], positions=np.arange(5) + (j - 1.5) * w, widths=w * 0.85, patch_artist=True,
                     flierprops=dict(marker='.', ms=3, mfc=col[m], mec=col[m]), medianprops=dict(color='k', lw=1))
    for b in bp['boxes']: b.set_facecolor(col[m]); b.set_alpha(0.75)
    axA.plot([], [], 's', color=col[m], label=ML[m])
axA.set_yscale('log'); axA.set_xticks(range(5)); axA.set_xticklabels([r'$\beta$', r'$k$', r'$\tau$', r'$\alpha$', r'$\delta$']); axA.set_ylabel('Relative error')
axA.legend(ncol=4, loc='upper left'); axA.set_title('(a) Relative error of the estimates (20 synthetic datasets)')
ex = R[0]['example']; z = np.array(ex['z']); clean = np.array(ex['clean']); yrs = np.arange(1, NFULL + 1)
axB = fig.add_subplot(gs[1, 0])
for idx, ls in [(0, '-'), (3, '--')]:
    axB.semilogy(yrs, 1 + clean[idx], color='k', lw=0.8, ls=ls, alpha=0.5); axB.semilogy(yrs[:NOBS], np.expm1(z[idx]) + 1, '.', ms=3, color='gray')
for m in M:
    F = np.array(ex['fits'][m]); axB.semilogy(yrs, 1 + F[0], color=col[m], lw=1.1, label=ML[m]); axB.semilogy(yrs, 1 + F[3], color=col[m], lw=1.1, ls='--')
axB.axvline(NOBS + 0.5, color='gray', lw=0.7, ls=':'); axB.set_xlabel('Year'); axB.set_ylabel('People (solid: on ART; dashed: with HIV)')
axB.legend(ncol=2, loc='upper left'); axB.set_title('(b) Fits and forecast (right of dotted line)')
axC = fig.add_subplot(gs[1, 1]); Sm = np.array(ex['mcmc_samples'])
axC.plot(Sm[:, 2], Sm[:, 3], '.', ms=2, color=col['mcmc'], alpha=0.4, label='posterior sample'); axC.plot(R[0]['true'][2], R[0]['true'][3], '*', ms=11, color='k', label='true value')
axC.set_xlabel(r'$\ln\tau$'); axC.set_ylabel(r'$\ln\alpha$'); axC.xaxis.set_major_locator(plt.MaxNLocator(5)); axC.legend(); axC.set_title(r'(c) MCMC posterior of $(\tau,\alpha)$')
fig.tight_layout(); fig.savefig('figures_paper/fig_est_main.pdf'); fig.savefig('figures_paper/fig_est_main.png', dpi=160); plt.close(fig)
