import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import qmc, rankdata
from scipy.optimize import brentq
from core import *
import sys
LANG = sys.argv[1] if len(sys.argv) > 1 else 'en'      # 'en' or 'fr' (language of figure labels)
def num(x, fmt):
    t = f"{x:{fmt}}"
    return t.replace('.', '{,}') if LANG == 'fr' else t
TXT = {
 'en': dict(time='Time (years)', ind='Individuals / viral units', t1a=r'(a) $\mathcal{R}_0=0.80$',
   t1b=r'(b) $\mathcal{R}_0=1.50$ (infected classes)', t1c=r'(c) $\mathcal{R}_0=1.50$ ($S$, $R$)',
   t2=r'Convergence to $\mathcal{E}^*$ ($\mathcal{R}_0=1.50$)', unst=r'$\mathcal{E}_0$ (unstable)',
   vform=r'$V^*$ (formula)', simlab='simulation ($t=1500$ y)', r0x=r'$\mathcal{R}_0$ (varying $\beta$)',
   vlab='Viral load at equilibrium', t3=r'Forward bifurcation at $\mathcal{R}_0=1$',
   infy=r'Infectious individuals $I(t)$', t4a=r'(a) Time course ($\mathcal{R}_0=1.50$ for all $k$)',
   ksat=r'Behavioural saturation $k$', t4b=r'(b) Endemic viral load vs. $k$ (dotted: $k=0$)', crit='(critical)',
   taux=r'ART initiation rate $\tau$ (year$^{-1}$)', t5a=r'(a) $\mathcal{R}_0$ vs. $\tau$',
   prev=r'Prevalence at $\mathcal{E}^*$ (%)', t5b=r'(b) Endemic level vs. $\tau$ (elimination for $\tau\geq\tau_c$)',
   sens=r'Normalised forward sensitivity index of $\mathcal{R}_0$', prcc=r'PRCC with $V^*$',
   t6b=r'(b) Endemic viral load $V^*$'),
 'fr': dict(time='Temps (années)', ind='Individus / unités virales', t1a=r'(a) $\mathcal{R}_0=0{,}80$',
   t1b=r'(b) $\mathcal{R}_0=1{,}50$ (classes infectées)', t1c=r'(c) $\mathcal{R}_0=1{,}50$ ($S$, $R$)',
   t2=r'Convergence vers $\mathcal{E}^*$ ($\mathcal{R}_0=1{,}50$)', unst=r'$\mathcal{E}_0$ (instable)',
   vform=r'$V^*$ (formule)', simlab='simulation ($t=1500$ ans)', r0x=r'$\mathcal{R}_0$ (en faisant varier $\beta$)',
   vlab="Charge virale à l'équilibre", t3=r'Bifurcation directe en $\mathcal{R}_0=1$',
   infy=r'Individus infectieux $I(t)$', t4a=r'(a) Évolution temporelle ($\mathcal{R}_0=1{,}50$ pour tout $k$)',
   ksat=r'Saturation comportementale $k$', t4b=r'(b) Charge virale endémique en fonction de $k$ (pointillé : $k=0$)', crit='(critique)',
   taux=r"Taux d'initiation du TARV $\tau$ (an$^{-1}$)", t5a=r'(a) $\mathcal{R}_0$ en fonction de $\tau$',
   prev=r'Prévalence en $\mathcal{E}^*$ (%)', t5b=r'(b) Niveau endémique en fonction de $\tau$ (élimination si $\tau\geq\tau_c$)',
   sens=r'Indice de sensibilité normalisé de $\mathcal{R}_0$', prcc=r'PRCC avec $V^*$',
   t6b=r'(b) Charge virale endémique $V^*$'),
}[LANG]

plt.rcParams.update({'font.size':8.5,'axes.grid':True,'grid.alpha':0.25,'grid.linewidth':0.5,
    'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'legend.fontsize':7.5,
    'lines.linewidth':1.4,'axes.titlesize':9,'figure.dpi':150,'savefig.bbox':'tight',
    'font.family':'serif','mathtext.fontset':'cm'})
OUT='figures' if LANG == 'en' else 'figures_fr'; import os; os.makedirs(OUT,exist_ok=True)
def save(fig,name):
    fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png',dpi=160); plt.close(fig)

C=dict(I='#c0392b',T='#1f77b4',E='#e69f00',V='#7b3fa0',S='#2a9d8f',R='#2e7d32')
res={}
P=base(); P['k']=3e-4; P['beta']=beta_for_R0(P,1.5)
N0=P['lam']/P['mu']
res['base']={k:float(v) for k,v in P.items()}; res['N0']=N0
res['R0_base']=float(R0(P))
x0=np.array([N0-100,0,100,0,0,100.])
ee=EE(P); res['EE_base']=ee.tolist()
res['prev_base']=float(ee[1:5].sum()/ee[:5].sum()); res['kVstar_base']=float(P['k']*ee[5])
res['ART_share_base']=float((ee[3]+ee[4])/ee[:5].sum())

# ---------- Fig 1 time series
Pa=dict(P); Pa['beta']=beta_for_R0(P,0.8)
sa=sim(Pa,x0,30,n=1500); sb=sim(P,x0,250,n=3000)
fig,ax=plt.subplots(1,3,figsize=(7.2,2.45))
for lab,i in [('E',1),('I',2),('T',3),('V',5)]:
    m=sa.t>0.03
    ax[0].semilogy(sa.t[m],sa.y[i][m],color=C[lab],ls={'E':'-','I':'--','T':'-.','V':':'}[lab],label=lab)
ax[0].set_ylim(1e-1,3e2); ax[0].set_xlabel(TXT['time']); ax[0].set_ylabel(TXT['ind'])
ax[0].set_title(TXT['t1a']); ax[0].legend(ncol=2,loc='upper right')
for lab,i in [('E',1),('I',2),('T',3),('V',5)]:
    ax[1].plot(sb.t,sb.y[i],color=C[lab],ls={'E':'-','I':'--','T':'-.','V':':'}[lab],label=lab)
    ax[1].axhline(ee[i],color=C[lab],lw=0.6,alpha=0.5)
ax[1].set_xlabel(TXT['time']); ax[1].set_title(TXT['t1b']); ax[1].legend(ncol=2,loc='center right',bbox_to_anchor=(1.0,0.55))
ax[2].plot(sb.t,sb.y[0]/1e5,color=C['S'],label=r'$S$ ($\times10^{5}$)'); ax[2].plot(sb.t,sb.y[4]/1e4,color=C['R'],ls='--',label=r'$R$ ($\times10^{4}$)')
ax[2].axhline(ee[0]/1e5,color=C['S'],lw=0.6,alpha=0.5); ax[2].axhline(ee[4]/1e4,color=C['R'],lw=0.6,alpha=0.5)
ax[2].set_xlabel(TXT['time']); ax[2].set_title(TXT['t1c']); ax[2].legend(loc='center right')
fig.tight_layout(); save(fig,'fig_timeseries')
t95=float(sb.t[np.argmax(sb.y[5]>=0.95*ee[5])]); res['t95_V']=t95
res['relerr_end_250']=float(np.max(np.abs(sb.y[:,-1]-ee)/ee))

# ---------- Fig 2 phase portrait
fig,ax=plt.subplots(figsize=(3.6,3.0))
ics=[(50,0,100),(3000,0,3000),(6000,2000,12000),(500,4000,200),(8000,3000,500),(100,100,15000),(2000,0,20)]
for (I0,T0,V0) in ics:
    y0=np.array([N0-I0-T0,0,I0,T0,0,V0]); s=sim(P,y0,400,n=4000)
    ax.plot(s.y[2],s.y[5],lw=0.9,color='#555555'); ax.plot(s.y[2][0],s.y[5][0],'o',ms=3,color='#555555')
ax.plot(ee[2],ee[5],'*',ms=11,color=C['I'],label=r'$\mathcal{E}^*$',zorder=5); ax.legend(loc='upper left')
ax.set_xlabel(r'$I$'); ax.set_ylabel(r'$V$'); ax.set_title(TXT['t2'])
fig.tight_layout(); save(fig,'fig_phase')
# check all converge
mx=0
for (I0,T0,V0) in ics:
    y0=np.array([N0-I0-T0,0,I0,T0,0,V0]); s=sim(P,y0,800,n=200); mx=max(mx,np.max(np.abs(s.y[:,-1]-ee)/ee))
res['phase_maxrelerr_800']=float(mx)

# ---------- Fig 3 bifurcation
fig,ax=plt.subplots(figsize=(3.8,3.0))
r_lo=np.linspace(0.2,1.0,20); r_hi=np.linspace(1.0,3.0,200); Vb=[]
for r in r_hi:
    Q=dict(P); Q['beta']=beta_for_R0(P,r); Vb.append(Vstar(Q))
ax.plot(r_lo,np.zeros_like(r_lo),color='k',label=r'$\mathcal{E}_0$ (stable)')
ax.plot(r_hi,np.zeros_like(r_hi),color='k',ls='--',label=TXT['unst'])
ax.plot(r_hi,Vb,color=C['V'],label=TXT['vform'])
mk=[]
for r in [0.5,0.8,1.1,1.3,1.6,2.0,2.5,3.0]:
    Q=dict(P); Q['beta']=beta_for_R0(P,r); s=sim(Q,x0,1500,n=300); mk.append((r,float(s.y[5,-1])))
ax.plot([a for a,b in mk],[b for a,b in mk],'o',mfc='none',color=C['I'],ms=5,label=TXT['simlab'])
ax.set_xlabel(TXT['r0x']); ax.set_ylabel(TXT['vlab']); ax.legend(loc='upper left'); ax.set_title(TXT['t3'])
fig.tight_layout(); save(fig,'fig_bifurcation'); res['bif_points']=mk

# ---------- Fig 4 effect of k
fig,ax=plt.subplots(1,2,figsize=(7.0,2.6))
ks=[0,1e-5,1e-4,3e-4,1e-3]; res['k_effect']=[]
for kk,ls in zip(ks,['-','--','-.',':',(0,(5,1,1,1))]):
    Q=dict(P); Q['k']=kk; s=sim(Q,x0,250,n=1500); e=EE(Q)
    ax[0].plot(s.t,s.y[2],ls=ls,color='k',label=None)
    res['k_effect'].append(dict(k=kk,Vstar=float(e[5]),Istar=float(e[2]),prev=float(e[1:5].sum()/e[:5].sum()),Imax=float(s.y[2].max())))
labs=['$k=0$',r'$k=10^{-5}$',r'$k=10^{-4}$',r'$k=3\times10^{-4}$',r'$k=10^{-3}$']
for ln,l in zip(ax[0].lines,labs): ln.set_label(l)
ax[0].set_xlabel(TXT['time']); ax[0].set_ylabel(TXT['infy']); ax[0].legend(loc='upper right'); ax[0].set_title(TXT['t4a'])
kg=np.logspace(-6,-2.3,60); Vk=[];pk=[]
for kk in kg:
    Q=dict(P); Q['k']=kk; e=EE(Q); Vk.append(e[5]); pk.append(100*e[1:5].sum()/e[:5].sum())
e0=EE(dict(P,k=0.0)); 
ax[1].semilogx(kg,Vk,color=C['V'],label=r'$V^*$'); ax[1].set_xlabel(TXT['ksat']); ax[1].set_ylabel(r'$V^*$',color=C['V'])
ax[1].axhline(e0[5],color=C['V'],lw=0.6,ls=':'); 
ax[1].set_ylabel(r'$V^*$'); ax[1].set_ylim(0,None)
ax[1].set_title(TXT['t4b'])
fig.tight_layout(); save(fig,'fig_k_effect')
res['k0_Vstar']=float(e0[5]); res['k0_prev']=float(100*e0[1:5].sum()/e0[:5].sum())

# ---------- Fig 5 treatment
Pt=dict(P)
def R0_tau(tau,pT_ratio=None):
    Q=dict(P); Q['tau']=tau
    if pT_ratio is not None: Q['pT']=pT_ratio*Q['p']
    return R0(Q)
taus=np.linspace(0,4,400)
fig,ax=plt.subplots(1,2,figsize=(7.0,2.7))
thr=(P['mu']+P['alpha'])/(P['mu']+P['dlt']); res['pT_ratio_threshold']=float(thr)
for ratio,ls,col in [(0.0,'-','k'),(0.02,'--','k'),(0.2,'-.','k'),(1.0,':','k'),(thr,'--','#c0392b'),(1.5*thr,'-','#c0392b')]:
    ax[0].plot(taus,[R0_tau(t,ratio) for t in taus],ls=ls,color=col,
        label=('$p_T/p='+num(ratio,'.2f')+'$' if ratio<thr*0.99 else ('$p_T/p='+num(ratio,'.1f')+'$ '+TXT['crit'] if abs(ratio-thr)<1e-9 else '$p_T/p='+num(ratio,'.1f')+'$')))
ax[0].axhline(1,color='gray',lw=0.7); ax[0].set_ylim(0,10); ax[0].set_xlabel(TXT['taux']); ax[0].set_ylabel(r'$\mathcal{R}_0$'); ax[0].legend(fontsize=6.5,loc='center right',bbox_to_anchor=(1.0,0.40)); ax[0].set_title(TXT['t5a'])
ax[0].axvline(P['tau'],color=C['I'],lw=0.6,ls=':')
tcrit=brentq(lambda t:R0_tau(t)-1,0.4,20); res['tau_crit']=float(tcrit); res['R0_tau0']=float(R0_tau(0.0)); 
tg=np.linspace(0,tcrit,200,endpoint=False); Vt=[];pt=[];artsh=[]
for t in tg:
    Q=dict(P); Q['tau']=float(t); e=EE(Q); Vt.append(e[5]); pt.append(100*e[1:5].sum()/e[:5].sum())
ax[1].plot(tg,Vt,color=C['V']); ax[1].set_xlabel(TXT['taux']); ax[1].set_ylabel(r'$V^*$',color=C['V'])
a2=ax[1].twinx(); a2.plot(tg,pt,color=C['I'],ls='--'); a2.set_ylabel(TXT['prev'],color=C['I']); a2.spines['right'].set_visible(True); a2.grid(False)
ax[1].axvline(tcrit,color='gray',lw=0.7,ls=':'); ax[1].set_title(TXT['t5b'])
fig.tight_layout(); save(fig,'fig_treatment')
Q=dict(P); Q['tau']=0.0; e=EE(Q); res['tau0_prev']=float(100*e[1:5].sum()/e[:5].sum()); res['tau0_Vstar']=float(e[5])

# ---------- Fig 6 sensitivity
names=['beta','lam','mu','sig','dlt','tau','alpha','phi','p','pT','c','eta','k']
lab={'beta':r'$\beta$','lam':r'$\lambda$','mu':r'$\mu$','sig':r'$\sigma$','dlt':r'$\delta$','tau':r'$\tau$','alpha':r'$\alpha$','phi':r'$\phi$','p':r'$p$','pT':r'$p_T$','c':r'$c$','eta':r'$\eta$','k':r'$k$'}
idx={}
for nme in names:
    h=1e-6*P[nme] if P[nme]!=0 else 1e-9
    Qp=dict(P); Qm=dict(P); Qp[nme]+=h; Qm[nme]-=h
    idx[nme]=float((R0(Qp)-R0(Qm))/(2*h)*P[nme]/R0(P))
res['R0_indices']=idx
rng=np.random.default_rng(1); sam=qmc.LatinHypercube(d=len(names),seed=1).random(6000)
lo=0.75; hi=1.25; Xs=np.zeros_like(sam); Vs=[]; keep=[]
for j,nme in enumerate(names): Xs[:,j]=P[nme]*(lo+(hi-lo)*sam[:,j])
for r in range(Xs.shape[0]):
    Q=dict(P); 
    for j,nme in enumerate(names): Q[nme]=Xs[r,j]
    v=Vstar(Q)
    if R0(Q)>1 and v>0: keep.append(r); Vs.append(v)
Xk=Xs[keep]; Vs=np.array(Vs); res['prcc_kept_frac']=float(len(keep)/Xs.shape[0])
Z=np.column_stack([rankdata(Xk[:,j]) for j in range(Xk.shape[1])]+[rankdata(Vs)])
Cm=np.corrcoef(Z.T); Ci=np.linalg.pinv(Cm); n=Ci.shape[0]
prcc={names[i]:float(-Ci[i,-1]/np.sqrt(Ci[i,i]*Ci[-1,-1])) for i in range(n-1)}
res['prcc']=prcc
fig,ax=plt.subplots(1,2,figsize=(7.0,2.7),sharey=False)
order=sorted(names,key=lambda m:-abs(idx[m]))
ax[0].barh([lab[m] for m in order][::-1],[idx[m] for m in order][::-1],color=['#1f77b4' if idx[m]>=0 else '#c0392b' for m in order][::-1])
ax[0].axvline(0,color='k',lw=0.6); ax[0].set_xlabel(TXT['sens']); ax[0].set_title(r'(a) $\mathcal{R}_0$')
order2=sorted(names,key=lambda m:-abs(prcc[m]))
ax[1].barh([lab[m] for m in order2][::-1],[prcc[m] for m in order2][::-1],color=['#1f77b4' if prcc[m]>=0 else '#c0392b' for m in order2][::-1])
ax[1].axvline(0,color='k',lw=0.6); ax[1].set_xlabel(TXT['prcc']); ax[1].set_xlim(-1,1); ax[1].set_title(TXT['t6b'])
fig.tight_layout(); save(fig,'fig_sensitivity')

# ---------- verification table
rows=[]
for r in [0.5,0.8,1.2,1.5,2.5,4.0]:
    Q=dict(P); Q['beta']=beta_for_R0(P,r)
    E0=np.array([N0,0,0,0,0,0.]); 
    ev0=np.linalg.eigvals(jac(Q,E0)).real.max()
    row=dict(R0=r,ev0=float(ev0),beta=float(Q['beta']))
    e=EE(Q)
    if e is not None:
        s=sim(Q,x0,3000,n=50)
        row.update(Vf=float(e[5]),Vs=float(s.y[5,-1]),rel=float(abs(s.y[5,-1]-e[5])/e[5]),evE=float(np.linalg.eigvals(jac(Q,e)).real.max()))
    else:
        s=sim(Q,x0,3000,n=50); row.update(Vs=float(s.y[5,-1]))
    rows.append(row)
res['verif']=rows
json.dump(res,open('results.json','w'),indent=1)
print(json.dumps({k:res[k] for k in ['R0_base','prev_base','kVstar_base','ART_share_base','t95_V','relerr_end_250','phase_maxrelerr_800','pT_ratio_threshold','tau_crit','R0_tau0','tau0_prev','prcc_kept_frac','k0_Vstar','k0_prev']},indent=1))
print(res['R0_indices']); print(res['prcc']); print(res['verif']); print(res['k_effect'])
