import numpy as np, math
from scipy.linalg import solve_discrete_lyapunov
K=8; g=1.0; rho=0.8; sxi=0.5; sn=0.5/math.sqrt(K)
def closed(kappa,sd,T=800000,seed=0):
    r=np.random.default_rng(seed)
    xi=sxi*r.normal(size=T); nb=sn*r.normal(size=T); d=sd*r.normal(size=T)
    w=0.0; xprev=0.0; A=np.empty(T); X=np.empty(T)
    for t in range(T):
        a=-kappa*xprev+d[t]; w=rho*w+xi[t]; x=-g*a+w+nb[t]
        A[t]=a; X[t]=x; xprev=x
    A=A[2000:]; X=X[2000:]; D=d[2000:]
    ols=-(np.cov(X,A)[0,1]/A.var()); iv=-(np.cov(X,D)[0,1]/np.cov(A,D)[0,1])
    return ols,iv
def analytic(kappa,sd):
    # state s=(x_{t-1}, w_{t-1}); x_t = g*kappa*x_{t-1} + rho*w_{t-1} + (-g d_t + xi_t + n_t); w_t = rho*w_{t-1}+xi_t
    M=np.array([[g*kappa,rho],[0,rho]])
    Se=np.array([[g**2*sd**2+sxi**2+sn**2, sxi**2],[sxi**2, sxi**2]])
    P=solve_discrete_lyapunov(M,Se)
    varA=kappa**2*P[0,0]+sd**2
    cov=-g*kappa**2*P[0,0]-rho*kappa*P[0,1]-g*sd**2
    return -cov/varA, P
print("B2 (stable loop g*kappa<1). u_OLS simulated vs analytic (discrete Lyapunov), u_IV simulated (truth 1.000)")
print("   kappa  dither_sd   OLS_sim   OLS_analytic   IV_sim")
for kappa in (0.0,0.25,0.5,0.75):
    for sd in (0.3,1.0):
        o,i=closed(kappa,sd); an,_=analytic(kappa,sd)
        print(f"   {kappa:5.2f}  {sd:9.1f}   {o:7.3f}   {an:12.3f}   {i:6.3f}")
print("\nclosed-form check, kappa=1.0 (g*kappa=1, unit root): stationary Lyapunov solution does not exist ->", end=" ")
try:
    an,P=analytic(1.0,1.0); print("returned",an,"(spurious)")
except Exception as e: print("error",e)
