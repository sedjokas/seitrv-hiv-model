import numpy as np
from scipy.integrate import solve_ivp

def base():
    mu=1/60; N0=1e6
    P=dict(mu=mu, lam=mu*N0, sig=4.0, dlt=0.1, tau=0.4, alpha=1.0, phi=0.05,
           c=1095.0, p=1095.0, pT=0.02*1095.0, eta=0.002, k=1e-5, beta=None)
    return P

def consts(P):
    k1=P['mu']+P['sig']; k2=P['mu']+P['dlt']+P['tau']; k3=P['mu']+P['alpha']+P['phi']
    D0=k2*k3-P['phi']*P['tau']; Pi=P['p']*k3+P['pT']*P['tau']
    return k1,k2,k3,D0,Pi

def R0(P):
    k1,k2,k3,D0,Pi=consts(P)
    return P['beta']*P['lam']*P['sig']*Pi/(P['c']*P['mu']*k1*D0)

def beta_for_R0(P,target):
    Q=dict(P); Q['beta']=1.0
    return target/R0(Q)

def rhs(t,x,P):
    S,E,I,T,R,V=x
    f=P['beta']*V/(1+P['k']*V)
    return [P['lam']-f*S-P['mu']*S,
            f*S-(P['mu']+P['sig'])*E,
            P['sig']*E+P['phi']*T-(P['mu']+P['dlt']+P['tau'])*I,
            P['tau']*I-(P['mu']+P['alpha']+P['phi'])*T,
            P['alpha']*T-P['mu']*R,
            P['p']*I+P['pT']*T-P['c']*V-P['eta']*T*V]

def Vstar(P):
    k1,k2,k3,D0,Pi=consts(P)
    r=R0(P)
    return P['c']*P['mu']*k1*D0*(r-1)/(P['c']*k1*D0*(P['mu']*P['k']+P['beta'])+P['sig']*P['lam']*P['beta']*P['eta']*P['tau'])

def EE(P):
    k1,k2,k3,D0,Pi=consts(P)
    V=Vstar(P)
    if V<=0: return None
    f=P['beta']*V/(1+P['k']*V)
    S=P['lam']/(P['mu']+f); E=f*S/k1
    I=P['sig']*k3*E/D0; T=P['sig']*P['tau']*E/D0; R=P['alpha']*T/P['mu']
    return np.array([S,E,I,T,R,V])

def jac(P,x):
    S,E,I,T,R,V=x
    k1,k2,k3,D0,Pi=consts(P)
    f=P['beta']*V/(1+P['k']*V); fp=P['beta']/(1+P['k']*V)**2
    J=np.zeros((6,6))
    J[0]=[-f-P['mu'],0,0,0,0,-fp*S]
    J[1]=[f,-k1,0,0,0,fp*S]
    J[2]=[0,P['sig'],-k2,P['phi'],0,0]
    J[3]=[0,0,P['tau'],-k3,0,0]
    J[4]=[0,0,0,P['alpha'],-P['mu'],0]
    J[5]=[0,0,P['p'],P['pT']-P['eta']*V,0,-P['c']-P['eta']*T]
    return J

def sim(P,x0,tmax,n=2000,t_eval=None):
    if t_eval is None: t_eval=np.linspace(0,tmax,n)
    return solve_ivp(rhs,(0,tmax),x0,args=(P,),method='LSODA',t_eval=t_eval,rtol=1e-9,atol=1e-9)
