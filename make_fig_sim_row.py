import sys; sys.path.insert(0, sys.argv[1]); OUTPDF=sys.argv[2]
"""Compact figures for the paper: fig_sim_main (2x2) and fig_est_main (3 panels). Run from the folder containing core.py."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from core import *
plt.rcParams.update({'font.size': 7, 'axes.grid': True, 'grid.alpha': 0.25, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'legend.fontsize': 6, 'lines.linewidth': 1.3, 'font.family': 'serif', 'mathtext.fontset': 'cm',
    'savefig.bbox': 'tight', 'figure.dpi': 150})

P = base(); P['k'] = 3e-4; P['beta'] = beta_for_R0(P, 1.5); N0 = P['lam'] / P['mu']
x0 = np.array([N0 - 100, 0, 100, 0, 0, 100.])
V_COL, I_COL = '#7b3fa0', '#c0392b'
prev = lambda e: 100 * e[1:5].sum() / e[:5].sum()

fig, axr = plt.subplots(1, 4, figsize=(7.6, 2.05)); ax = {(0,0):axr[0],(0,1):axr[1],(1,0):axr[2],(1,1):axr[3]}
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
ax[0, 1].set_xlabel(r'Behavioral saturation $k$'); ax[0, 1].set_ylabel(r'$V^*$'); ax[0, 1].set_title(r'(b) Effect of $k$ at $\mathcal{R}_0=1.5$' + '\n' + r'(dotted: $k=0$)')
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
ax[1, 1].set_title(r'(d) Endemic level vs. $\tau$'); fig.tight_layout(); fig.savefig(OUTPDF); plt.close(fig)
print('tau_c', tc, 'R0(0)', R0_tau(0.0))
