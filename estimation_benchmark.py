"""Synthetic benchmark of parameter-estimation methods for the SEITRV model.

Methods: (1) nonlinear least squares (multi-start), (2) differential evolution
(evolutionary metaheuristic), (3) Bayesian MCMC (adaptive Metropolis),
(4) neural amortised estimator (MLP trained on simulated data, conformal intervals).
Usage:  python estimation_benchmark.py [n_datasets]
"""
import sys, time, json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, differential_evolution
from scipy.stats import qmc
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from core import *

NOBS, NFULL, SIG = 40, 50, 0.10           # observed years, forecast horizon, log-scale noise s.d.
NAMES = ['beta', 'k', 'tau', 'alpha', 'dlt']
P0 = base(); P0['k'] = 3e-4; P0['beta'] = beta_for_R0(P0, 1.5)
N0 = P0['lam'] / P0['mu']
TRUE0 = np.array([P0[n] for n in NAMES])
LO, HI = np.log(TRUE0 / 3.0), np.log(TRUE0 * 3.0)     # log-uniform box (the common prior)

def params(logth):
    P = dict(P0)
    for n, v in zip(NAMES, np.exp(logth)): P[n] = float(v)
    return P

def rhs_aug(t, x, P):
    return rhs(t, x[:6], P) + [P['tau'] * x[2], P['dlt'] * x[2]]

def simulate(logth, nyears=NFULL):
    """Annual outputs, years 1..nyears: ART stock (T+R), ART initiations, HIV deaths, people living with HIV."""
    P = params(logth)
    x0 = [N0 - 100, 0, 100, 0, 0, 100., 0, 0]
    s = solve_ivp(rhs_aug, (0, nyears), x0, args=(P,), method='LSODA',
                  t_eval=np.arange(0, nyears + 1), rtol=1e-6, atol=1e-6)
    if (not s.success) or s.y.shape[1] != nyears + 1: return None
    Y = np.maximum(s.y, 0)
    return np.vstack([Y[3, 1:] + Y[4, 1:], np.diff(Y[6]), np.diff(Y[7]), Y[1, 1:] + Y[2, 1:] + Y[3, 1:] + Y[4, 1:]])

def draw_theta(rng, n):
    out = []
    while len(out) < n:
        lt = LO + (HI - LO) * rng.random(len(NAMES))
        if R0(params(lt)) > 1.05: out.append(lt)
    return np.array(out)

def noisy(clean, rng):
    return np.log1p(clean[:, :NOBS]) + SIG * rng.standard_normal((4, NOBS))

def resid(lt, z):
    y = simulate(lt, NOBS)
    if y is None: return np.full(z.size, 1e3)
    return ((np.log1p(y) - z) / SIG).ravel()

def fit_nls(z, rng, nstart=6):
    best = None; ncall = [0]
    def f(lt): ncall[0] += 1; return resid(lt, z)
    for x0 in LO + (HI - LO) * qmc.LatinHypercube(d=5, seed=int(rng.integers(1e9))).random(nstart):
        r = least_squares(f, x0, bounds=(LO, HI), method='trf', max_nfev=60)
        if best is None or r.cost < best.cost: best = r
    J = best.jac; cov = np.linalg.pinv(J.T @ J); se = np.sqrt(np.maximum(np.diag(cov), 0))
    return best.x, best.x - 1.96 * se, best.x + 1.96 * se, ncall[0], cov

def fit_de(z, rng):
    cost = lambda lt: float(np.sum(resid(lt, z) ** 2))
    r = differential_evolution(cost, list(zip(LO, HI)), popsize=10, maxiter=50, tol=1e-8, polish=False,
                               seed=int(rng.integers(1e9)), init='sobol')
    return r.x, r.nfev

def amh(logpost, x0, n, rng, cov0):
    d = len(x0); x = np.array(x0, float); lp = logpost(x); ch = np.empty((n, d)); acc = 0
    cov = cov0.copy()
    for i in range(n):
        if i >= 300 and i % 50 == 0: cov = 2.38 ** 2 / d * (np.cov(ch[:i].T) + 1e-8 * np.eye(d))
        prop = rng.multivariate_normal(x, cov)
        lpp = logpost(prop) if np.all((prop >= LO) & (prop <= HI)) else -np.inf
        if np.log(rng.random()) < lpp - lp: x, lp = prop, lpp; acc += 1
        ch[i] = x
    return ch, acc / n

def fit_mcmc(z, rng, x_nls, cov_nls, n=8000, burn=4000):
    """Two adaptive-Metropolis chains started around the least-squares solution (over-dispersed), split R-hat."""
    logpost = lambda lt: -0.5 * float(np.sum(resid(lt, z) ** 2))
    se = np.minimum(np.sqrt(np.maximum(np.diag(cov_nls), 1e-12)), 0.5)
    cov0 = 2.38 ** 2 / 5 * np.diag(se ** 2) * 0.25
    chains, accs = [], []
    for j in range(2):
        s0 = np.clip(x_nls + (0.0 if j == 0 else 1.0) * 0.7 * se * rng.standard_normal(5), LO, HI)
        c, a = amh(logpost, s0, n, rng, cov0); chains.append(c[burn:]); accs.append(a)
    h = (n - burn) // 2
    A = np.stack([c[k * h:(k + 1) * h] for c in chains for k in (0, 1)])      # split chains
    W = A.var(axis=1, ddof=1).mean(0); B = h * A.mean(1).var(0, ddof=1)
    rhat = np.sqrt(((h - 1) / h * W + B / h) / W)
    S = np.concatenate(chains)
    return np.median(S, 0), np.quantile(S, 0.025, 0), np.quantile(S, 0.975, 0), rhat, float(np.mean(accs)), S

def train_nn(rng, ntrain=8000, ncal=1000):
    t0 = time.time(); TH = draw_theta(rng, ntrain + ncal); X, Yt = [], []
    for lt in TH:
        y = simulate(lt, NOBS)
        X.append(np.log1p(y).ravel() + SIG * rng.standard_normal(4 * NOBS)); Yt.append(lt)
    X, Yt = np.array(X), np.array(Yt)
    sx, sy = StandardScaler().fit(X[:ntrain]), StandardScaler().fit(Yt[:ntrain])
    nn = MLPRegressor(hidden_layer_sizes=(256, 128), activation='relu', alpha=1e-4, learning_rate_init=1e-3,
                      max_iter=300, early_stopping=True, n_iter_no_change=15, random_state=int(rng.integers(1e6)))
    nn.fit(sx.transform(X[:ntrain]), sy.transform(Yt[:ntrain]))
    pred = lambda Z: sy.inverse_transform(nn.predict(sx.transform(Z)))
    q = np.quantile(np.abs(pred(X[ntrain:]) - Yt[ntrain:]), 0.95, axis=0)       # conformal half-widths (log scale)
    return pred, q, time.time() - t0

def forecast_err(lt_hat, clean_true):
    y = simulate(lt_hat, NFULL)
    if y is None: return np.nan
    a = np.log10(1 + y[[0, 3], NOBS:]); b = np.log10(1 + clean_true[[0, 3], NOBS:])
    return float(np.sqrt(np.mean((a - b) ** 2)))

if __name__ == '__main__':
    ndat = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    rng = np.random.default_rng(2026)
    print('training neural estimator ...', flush=True)
    pred, qhw, t_train = train_nn(rng)
    print(f'  done in {t_train:.0f} s', flush=True)
    TH = draw_theta(np.random.default_rng(7), ndat); out = []
    for i, lt in enumerate(TH):
        clean = simulate(lt, NFULL); z = noisy(clean, np.random.default_rng(100 + i)); rec = dict(id=i, true=lt.tolist(), R0=R0(params(lt)))
        t0 = time.time(); xn, lo, hi, nc, covn = fit_nls(z, rng); tn = time.time() - t0
        rec['nls'] = dict(est=xn.tolist(), lo=lo.tolist(), hi=hi.tolist(), time=tn, fe=forecast_err(xn, clean), R0=R0(params(xn)))
        t0 = time.time(); xd, nf = fit_de(z, rng); td = time.time() - t0
        rec['de'] = dict(est=xd.tolist(), time=td, fe=forecast_err(xd, clean), R0=R0(params(xd)))
        t0 = time.time(); xm, lm, hm, rh, ac, S = fit_mcmc(z, rng, xn, covn); tm = time.time() - t0
        rec['mcmc'] = dict(est=xm.tolist(), lo=lm.tolist(), hi=hm.tolist(), rhat=rh.tolist(), acc=ac, time=tm, fe=forecast_err(xm, clean), R0=R0(params(xm)))
        t0 = time.time(); xa = pred(z.ravel()[None])[0]; ta = time.time() - t0
        rec['nn'] = dict(est=xa.tolist(), lo=(xa - qhw).tolist(), hi=(xa + qhw).tolist(), time=ta, fe=forecast_err(xa, clean), R0=R0(params(xa)))
        if i == 0:
            rec['example'] = dict(z=z.tolist(), clean=clean.tolist(), mcmc_samples=S[::max(1, len(S) // 600)].tolist(),
                                  fits={k: simulate(np.array(rec[k]['est']), NFULL).tolist() for k in ['nls', 'de', 'mcmc', 'nn']})
        out.append(rec)
        json.dump(dict(results=out, t_train=t_train, qhw=qhw.tolist(), names=NAMES, nobs=NOBS, nfull=NFULL, sig=SIG,
                       true0=TRUE0.tolist(), lo=LO.tolist(), hi=HI.tolist()), open('estimation_results.json', 'w'))
        print(f'dataset {i+1}/{ndat}: nls {tn:.0f}s de {td:.0f}s mcmc {tm:.0f}s | rel.err beta (nls,de,mcmc,nn) = ' +
              ', '.join(f'{abs(np.exp(np.array(rec[k]["est"])[0]-lt[0])-1):.2f}' for k in ['nls', 'de', 'mcmc', 'nn']), flush=True)
