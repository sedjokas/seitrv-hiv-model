"""Summaries and figures for the parameter-estimation benchmark.
Usage:  python make_estimation_figures.py [en|fr]   (reads estimation_results.json)"""
import sys, json
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LANG = sys.argv[1] if len(sys.argv) > 1 else 'en'
OUT = 'figures' if LANG == 'en' else 'figures_fr'
import os; os.makedirs(OUT, exist_ok=True)
T = {'en': dict(rel='Relative error', par='Parameter', year='Year', art='People on ART', plh='People living with HIV',
                data='data (noisy)', truth='truth', fcast='forecast', a='(a) Fits and forecast', ylab='People (solid: on ART; dashed: living with HIV)', b=r'(b) MCMC posterior of $(\tau,\alpha)$',
                post='posterior samples', tr='true value', est='estimated $\mathcal{R}_0$', tru='true $\mathcal{R}_0$',
                tit_err='Relative error of the estimates', tit_R0=r'Estimated vs. true $\mathcal{R}_0$'),
     'fr': dict(rel='Erreur relative', par='Paramètre', year='Année', art='Personnes sous TARV', plh='Personnes vivant avec le VIH',
                data='données (bruitées)', truth='vérité', fcast='prévision', a='(a) Ajustements et prévision', ylab='Personnes (trait plein : sous TARV ; tirets : vivant avec le VIH)', b=r'(b) Loi a posteriori MCMC de $(\tau,\alpha)$',
                post='échantillons a posteriori', tr='valeur vraie', est=r'$\mathcal{R}_0$ estimé', tru=r'$\mathcal{R}_0$ vrai',
                tit_err='Erreur relative des estimations', tit_R0=r'$\mathcal{R}_0$ estimé en fonction du $\mathcal{R}_0$ vrai')}[LANG]
plt.rcParams.update({'font.size': 8.5, 'axes.grid': True, 'grid.alpha': 0.25, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'legend.fontsize': 7.5, 'lines.linewidth': 1.3, 'font.family': 'serif',
                     'mathtext.fontset': 'cm', 'savefig.bbox': 'tight', 'figure.dpi': 150})
D = json.load(open('estimation_results.json')); R = D['results']; names = D['names']; NOBS = D['nobs']; NFULL = D['nfull']
M = ['nls', 'de', 'mcmc', 'nn']
ML = {'en': dict(nls='NLS', de='DE', mcmc='MCMC', nn='Neural'), 'fr': dict(nls='MCNL', de='ED', mcmc='MCMC', nn='Neuronal')}[LANG]
col = dict(nls='#1f77b4', de='#e69f00', mcmc='#7b3fa0', nn='#c0392b')
PL = [r'$\beta$', r'$k$', r'$\tau$', r'$\alpha$', r'$\delta$']

tr = np.array([r['true'] for r in R])
S = {}
for m in M:
    est = np.array([r[m]['est'] for r in R]); rel = np.abs(np.exp(est - tr) - 1)
    d = dict(relerr_med=np.median(rel, 0).tolist(), relerr_q25=np.quantile(rel, .25, 0).tolist(), relerr_q75=np.quantile(rel, .75, 0).tolist(),
             R0err_med=float(np.median([abs(r[m]['R0'] / r['R0'] - 1) for r in R])),
             fe_med=float(np.nanmedian([r[m]['fe'] for r in R])), time_med=float(np.median([r[m]['time'] for r in R])))
    if 'lo' in R[0][m]:
        lo = np.array([r[m]['lo'] for r in R]); hi = np.array([r[m]['hi'] for r in R])
        d['coverage'] = ((lo <= tr) & (tr <= hi)).mean(0).tolist()
        d['width_med'] = np.median(np.exp(hi - lo), 0).tolist()      # ratio upper/lower bound
    S[m] = d
S['t_train'] = D['t_train']; S['n'] = len(R)
S['rhat_max'] = float(np.max([max(r['mcmc']['rhat']) for r in R])); S['rhat_med'] = float(np.median([max(r['mcmc']['rhat']) for r in R]))
S['acc_med'] = float(np.median([r['mcmc']['acc'] for r in R]))
json.dump(S, open('estimation_summary.json', 'w'), indent=1)

# Fig 1: relative errors
fig, ax = plt.subplots(figsize=(7.0, 2.8)); w = 0.2
for j, m in enumerate(M):
    est = np.array([r[m]['est'] for r in R]); rel = np.abs(np.exp(est - tr) - 1)
    bp = ax.boxplot([np.maximum(rel[:, p], 1e-4) for p in range(5)], positions=np.arange(5) + (j - 1.5) * w, widths=w * 0.85, patch_artist=True,
                    showfliers=True, flierprops=dict(marker='.', ms=3, mfc=col[m], mec=col[m]), medianprops=dict(color='k', lw=1))
    for b in bp['boxes']: b.set_facecolor(col[m]); b.set_alpha(0.75)
    ax.plot([], [], 's', color=col[m], label=ML[m])
ax.set_yscale('log'); ax.set_xticks(range(5)); ax.set_xticklabels(PL); ax.set_ylabel(T['rel']); ax.legend(ncol=4, loc='upper left'); ax.set_title(T['tit_err'])
fig.tight_layout(); fig.savefig(f'{OUT}/fig_est_errors.pdf'); fig.savefig(f'{OUT}/fig_est_errors.png', dpi=160); plt.close(fig)

# Fig 2: example fit and posterior
ex = R[0]['example']; z = np.array(ex['z']); clean = np.array(ex['clean']); yrs = np.arange(1, NFULL + 1)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
for idx, ls, lab in [(0, '-', T['art']), (3, '--', T['plh'])]:
    ax[0].semilogy(yrs, 1 + clean[idx], color='k', lw=0.8, ls=ls, alpha=0.5)
    ax[0].semilogy(yrs[:NOBS], np.expm1(z[idx]) + 1, '.', ms=3, color='gray')
for m in M:
    F = np.array(ex['fits'][m]); ax[0].semilogy(yrs, 1 + F[0], color=col[m], lw=1.1, label=ML[m]); ax[0].semilogy(yrs, 1 + F[3], color=col[m], lw=1.1, ls='--')
ax[0].axvline(NOBS + 0.5, color='gray', lw=0.7, ls=':'); ax[0].text(NOBS + 1, ax[0].get_ylim()[0] * 1.5, T['fcast'], fontsize=7, rotation=90, va='bottom')
ax[0].set_xlabel(T['year']); ax[0].set_ylabel(T['ylab']); ax[0].set_title(T['a']); ax[0].legend(ncol=2, loc='upper left')
Sm = np.array(ex['mcmc_samples']); ax[1].plot(Sm[:, 2], Sm[:, 3], '.', ms=2, color=col['mcmc'], alpha=0.4, label=T['post'])
ax[1].plot(R[0]['true'][2], R[0]['true'][3], '*', ms=11, color='k', label=T['tr'])
ax[1].set_xlabel(r'$\ln\tau$'); ax[1].set_ylabel(r'$\ln\alpha$'); ax[1].set_title(T['b']); ax[1].legend(loc='best'); ax[1].xaxis.set_major_locator(plt.MaxNLocator(5))
fig.tight_layout(); fig.savefig(f'{OUT}/fig_est_example.pdf'); fig.savefig(f'{OUT}/fig_est_example.png', dpi=160); plt.close(fig)

# Fig 3: R0 scatter
fig, ax = plt.subplots(figsize=(3.6, 3.2)); r0 = np.array([r['R0'] for r in R])
for m in M: ax.loglog(r0, [r[m]['R0'] for r in R], 'o', ms=4, mfc='none', color=col[m], label=ML[m])
lim = [0.9 * r0.min(), 1.1 * r0.max()]; ax.plot(lim, lim, 'k-', lw=0.6); ax.set_xlabel(T['tru']); ax.set_ylabel(T['est']); ax.legend(); ax.set_title(T['tit_R0'], fontsize=8)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_est_R0.pdf'); fig.savefig(f'{OUT}/fig_est_R0.png', dpi=160); plt.close(fig)
print(json.dumps(S, indent=1))
