"""Literature-based parameter set (L) versus the earlier illustrative baseline (B): equilibrium, trajectories and annual flows.
Extended model with attrition nu from T and R (nu = 0 gives model (1) of the paper).  Run from this folder: python literature_comparison.py"""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

YR = 365.0
def mk(**kw):
    P = dict(mu=1/60, N0=1e6, sig=4.0, dlt=0.1, tau=0.4, alpha=1.0, phi=0.05, c=1095.0, pT_ratio=0.02, eta=0.002, k=3e-4, nu=0.0, beta=None)
    P.update(kw); P['lam'] = P['mu'] * P['N0']; P['p'] = P['c']; P['pT'] = P['pT_ratio'] * P['p']; return P
def cons(P):
    k1 = P['mu'] + P['sig']; k2 = P['mu'] + P['dlt'] + P['tau']; k3 = P['mu'] + P['alpha'] + P['phi'] + P['nu']
    D0 = k2 * k3 - P['phi'] * P['tau']; Pi = P['p'] * k3 + P['pT'] * P['tau']; return k1, k2, k3, D0, Pi
def R0(P):
    k1, k2, k3, D0, Pi = cons(P); return P['beta'] * P['lam'] * P['sig'] * Pi / (P['c'] * P['mu'] * k1 * D0)
def Vstar(P):
    k1, k2, k3, D0, Pi = cons(P)
    return P['c'] * P['mu'] * k1 * D0 * (R0(P) - 1) / (P['c'] * k1 * D0 * (P['mu'] * P['k'] + P['beta']) + P['sig'] * P['lam'] * P['beta'] * P['eta'] * P['tau'])
def f_inc(P, V): return P['beta'] * V / (1 + P['k'] * V)
def comp_given_f(P, f):
    """equilibrium composition (S,E,I,T,R,V) for a given per-capita force of infection f"""
    k1, k2, k3, D0, Pi = cons(P)
    S = P['lam'] / (P['mu'] + f); E = f * S / k1; I = P['sig'] * k3 * E / D0; T = P['sig'] * P['tau'] * E / D0; R = P['alpha'] * T / (P['mu'] + P['nu'])
    V = (P['p'] * I + P['pT'] * T) / (P['c'] + P['eta'] * T); return np.array([S, E, I, T, R, V])
def EE(P):
    V = Vstar(P); return comp_given_f(P, f_inc(P, V)) if V > 0 else None
def rhs(t, x, P):
    S, E, I, T, R, V = x; f = f_inc(P, V)
    return [P['lam'] - f * S - P['mu'] * S, f * S - (P['mu'] + P['sig']) * E, P['sig'] * E + P['phi'] * T - (P['mu'] + P['dlt'] + P['tau']) * I,
            P['tau'] * I - (P['mu'] + P['alpha'] + P['phi'] + P['nu']) * T, P['alpha'] * T - (P['mu'] + P['nu']) * R,
            P['p'] * I + P['pT'] * T - P['c'] * V - P['eta'] * T * V]
def simulate(P, tmax=250, n=1500):
    x0 = [P['N0'] - 100, 0, 100, 0, 0, 100.]
    return solve_ivp(rhs, (0, tmax), x0, args=(P,), method='LSODA', t_eval=np.linspace(0, tmax, n), rtol=1e-9, atol=1e-9)
def flows(P, s):
    S, E, I, T, R, V = s.y; f = f_inc(P, V)
    return dict(infections=f * S, initiations=P['tau'] * I, deaths=P['dlt'] * I, attrition=P['nu'] * (T + R), suppression=P['alpha'] * T, failures=P['phi'] * T)
def outputs(P, e):
    N = e[:5].sum(); f = f_inc(P, e[5])
    return dict(R0=R0(P), V=e[5], prevalence=100 * e[1:5].sum() / N, incidence_per_1000=1000 * f, ART_coverage=100 * (e[3] + e[4]) / e[1:5].sum(),
                suppressed_on_ART=100 * e[4] / (e[3] + e[4]), init_over_stock=P['tau'] * e[2] / (e[3] + e[4]), infections=f * e[0], initiations=P['tau'] * e[2],
                deaths=P['dlt'] * e[2], attrition=P['nu'] * (e[3] + e[4]))

# ---------------- baseline B (as in the manuscript)
B = mk(); Q = dict(B); Q['beta'] = 1.0
k1, k2, k3, D0, Pi = cons(Q); B['beta'] = 1.5 / R0(Q)
eB = EE(B); outB = outputs(B, eB)
# ---------------- literature-based set L
L = mk(sig=365/10, dlt=1/11, alpha=3.0, phi=1.0, c=20*YR, pT_ratio=0.07, nu=0.08)
F_STAR = 0.0010            # CODPHIA 2024: adult incidence 0.10 %/year (Haut-Katanga + Lualaba)
COV = 0.77 * 0.71          # UNAIDS 2024 (DRC): 77 % know their status, 71 % of them on ART
def cov_of_tau(t):
    Qd = dict(L, tau=t); e = comp_given_f(Qd, F_STAR); return (e[3] + e[4]) / e[1:5].sum()
L['tau'] = brentq(lambda t: cov_of_tau(t) - COV, 1e-3, 100)
e = comp_given_f(L, F_STAR); L['beta'] = F_STAR * (1 + L['k'] * e[5]) / e[5]
eL = EE(L); chk = np.max(np.abs(eL - e) / e)
outL = outputs(L, eL)
# elimination threshold in tau
def R0_tau(P, t): return R0(dict(P, tau=t))
def tau_c(P):
    try: return brentq(lambda t: R0_tau(P, t) - 1, P['tau'], 1e4)
    except ValueError: return None
outB['tau_c'] = tau_c(B); outL['tau_c'] = tau_c(L)
outB['R0_tau_inf'] = R0_tau(B, 1e6); outL['R0_tau_inf'] = R0_tau(L, 1e6)
# R0 with k = 0 compatible with the same incidence (lower bound)
L0 = dict(L, k=0.0); L0['beta'] = F_STAR / e[5]; outL['R0_k0'] = R0(L0)
# sensitivity of the prediction to attrition range and to c
sens = {}
def upd(P, **kw):
    Q = dict(P, **kw); Q['lam'] = Q['mu'] * Q['N0']; Q['p'] = Q['c']; Q['pT'] = Q['pT_ratio'] * Q['p']; return Q
for nm, kw in [('nu0.05', dict(nu=0.05)), ('nu0.11', dict(nu=0.11)), ('c3perday', dict(c=3 * YR)), ('c36perday', dict(c=36 * YR)), ('pT0.04', dict(pT_ratio=0.04))]:
    Ls = upd(L, **kw); Ls['tau'] = brentq(lambda t: (lambda ee: (ee[3] + ee[4]) / ee[1:5].sum())(comp_given_f(dict(Ls, tau=t), F_STAR)) - COV, 1e-3, 100)
    es = comp_given_f(Ls, F_STAR); Ls['beta'] = F_STAR * (1 + Ls['k'] * es[5]) / es[5]; ee = EE(Ls); sens[nm] = outputs(Ls, ee)
    sens[nm]['tau'] = Ls['tau']; sens[nm]['beta'] = Ls['beta']; sens[nm]['conv'] = 0.0

sB, sL = simulate(B), simulate(L)
res = dict(B={k: B[k] for k in ['mu', 'sig', 'dlt', 'tau', 'alpha', 'phi', 'c', 'pT_ratio', 'eta', 'k', 'nu', 'beta']}, L={k: L[k] for k in ['mu', 'sig', 'dlt', 'tau', 'alpha', 'phi', 'c', 'pT_ratio', 'eta', 'k', 'nu', 'beta']},
           outB=outB, outL=outL, EEB=eB.tolist(), EEL=eL.tolist(), chk_EE=float(chk), sens=sens,
           conv_B=float(np.max(np.abs(sB.y[:, -1] - eB) / eB)), conv_L=float(np.max(np.abs(sL.y[:, -1] - eL) / eL)))
json.dump(res, open('literature_results.json', 'w'), indent=1)

# ---------------- figure
plt.rcParams.update({'font.size': 8.5, 'axes.grid': True, 'grid.alpha': 0.25, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'legend.fontsize': 7.5, 'lines.linewidth': 1.3, 'font.family': 'serif', 'mathtext.fontset': 'cm', 'savefig.bbox': 'tight', 'figure.dpi': 150})
cB, cL = '#1f77b4', '#c0392b'
fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.0)); t = sB.t
prev = lambda s: 100 * s.y[1:5].sum(0) / s.y[:5].sum(0)
ax[0, 0].plot(t, prev(sB), color=cB, label='baseline'); ax[0, 0].plot(t, prev(sL), color=cL, ls='--', label='literature-based')
ax[0, 0].axhline(1.7, color='k', lw=0.8, ls=':'); ax[0, 0].text(t[-1], 1.75, 'CODPHIA 2024: 1.7%', ha='right', va='bottom', fontsize=7)
ax[0, 0].set_xlabel('Time (years)'); ax[0, 0].set_ylabel('Prevalence (%)'); ax[0, 0].set_title('(a) Prevalence'); ax[0, 0].legend(loc='upper left')
inc = lambda P, s: 1000 * f_inc(P, s.y[5])
ax[0, 1].plot(t, inc(B, sB), color=cB); ax[0, 1].plot(t, inc(L, sL), color=cL, ls='--'); ax[0, 1].axhline(1.0, color='k', lw=0.8, ls=':')
ax[0, 1].text(t[-1], 1.03, 'CODPHIA 2024: 0.10%/yr', ha='right', va='bottom', fontsize=7); ax[0, 1].set_xlabel('Time (years)'); ax[0, 1].set_ylabel('Incidence (per 1000 susceptibles per year)'); ax[0, 1].set_title('(b) Incidence')
lab = dict(infections='new infections', initiations='ART initiations', deaths='HIV deaths', attrition='ART attrition')
sty = dict(infections='-', initiations='--', deaths='-.', attrition=':')
for j, (P, s, ttl) in enumerate([(B, sB, '(c) Annual flows, baseline'), (L, sL, '(d) Annual flows, literature-based')]):
    a = ax[1, j]; fl = flows(P, s)
    for key in ['infections', 'initiations', 'deaths', 'attrition']:
        if P['nu'] == 0 and key == 'attrition': continue
        a.semilogy(t, np.maximum(fl[key], 1e-1), color='k', ls=sty[key], label=lab[key])
    a.set_ylim(1, 3e3); a.set_xlabel('Time (years)'); a.set_ylabel('Individuals per year (per $10^6$)'); a.set_title(ttl); a.legend(loc='lower right', ncol=2)
fig.tight_layout(); fig.savefig('fig_lit_compare.pdf'); fig.savefig('fig_lit_compare.png', dpi=160); plt.close(fig)
print(json.dumps({k: res[k] for k in ['B', 'L', 'outB', 'outL', 'chk_EE', 'conv_B', 'conv_L']}, indent=1, default=float))
print({k: {kk: float('%.4g' % float(vv)) for kk, vv in v.items() if kk in ('R0', 'prevalence', 'incidence_per_1000', 'ART_coverage', 'init_over_stock', 'tau', 'beta')} for k, v in sens.items()})
