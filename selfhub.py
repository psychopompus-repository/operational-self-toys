import numpy as np, math, time
t0=time.time()
rng=np.random.default_rng(7)
K=8

print("A. Identifiability: can covariance alone tell the SELF common factor from an EXOGENOUS common factor?")
T=400000
def gen(sig_a,g,sig_w,sig_n=0.5):
    a=sig_a*rng.normal(size=T); w=sig_w*rng.normal(size=T); n=sig_n*rng.normal(size=(T,K))
    return a, -g*a[:,None]+w[:,None]+n
res={}
for name,(g,sw) in {"S (self: g=1, wind=0)":(1.0,0.0),"W (wind: g=0, wind sd=1)":(0.0,1.0)}.items():
    a,do=gen(1.0,g,sw); C=np.cov(do.T)
    off=C[~np.eye(K,dtype=bool)].mean()
    ev=np.sort(np.linalg.eigvalsh(C))[::-1]
    beta=np.array([np.cov(do[:,k],a)[0,1]/a.var() for k in range(K)])
    res[name]=C
    print(f"   {name:28s}: mean off-diag cov = {off:.3f}; top eigenvalues {ev[0]:.2f}, {ev[1]:.2f}; reafference loading u = -slope on a = {-beta.mean():+.3f}")
names=list(res)
print(f"   max |Cov_S - Cov_W| over all entries = {np.abs(res[names[0]]-res[names[1]]).max():.3f}  (sampling error scale ~ {2/math.sqrt(T):.3f}): covariance cannot separate the two")

print("\nB1. Attractor of online reafference learning u <- u - eta*a*(dO + u*a), fixed point u*=g=1; time for mean(u) to reach 0.95 from 0")
eta=0.01
print("   sigma_a   measured steps (mean of 5 seeds)   predicted ln(20)/(eta*sigma_a^2)   measured*sigma_a^2*eta")
for sa in (0.0,0.1,0.3,1.0,3.0):
    ts=[]
    for s in range(5):
        r=np.random.default_rng(100+s); u=np.zeros(K); hit=None
        Tmax=200000
        A=sa*r.normal(size=Tmax); N=0.5*r.normal(size=(Tmax,K)); 
        for t in range(Tmax):
            a=A[t]; do=-1.0*a+N[t]
            u=u-eta*a*(do+u*a)
            if u.mean()>=0.95: hit=t; break
        ts.append(hit if hit is not None else np.nan)
    m=np.nanmean(ts) if not np.all(np.isnan(ts)) else float('nan')
    pred=math.log(20)/(eta*sa**2) if sa>0 else float('inf')
    print(f"   {sa:6.1f}   {('never (u stays 0)' if math.isnan(m) else f'{m:10.0f}'):>28s}   {pred:24.0f}   {('-' if math.isnan(m) else f'{m*sa**2*eta:.2f}')}")

print("\nB2. Closed loop: a_t = -kappa*dObar_(t-1) + d_t (dither), wind AR(1) rho=0.8; true loading g=1. OLS vs instrumental variable (dither as instrument)")
def closed(kappa,sd,T=600000,rho=0.8,seed=0):
    r=np.random.default_rng(seed); g=1.0
    xi=0.5*r.normal(size=T); nb=(0.5/math.sqrt(K))*r.normal(size=T); d=sd*r.normal(size=T)
    w=0.0; a_prev=0.0; do_prev=0.0
    A=np.empty(T); DO=np.empty(T)
    for t in range(T):
        a=-kappa*do_prev+d[t]
        w=rho*w+xi[t]
        do=-g*a+w+nb[t]
        A[t]=a; DO[t]=do; do_prev=do
    A=A[1000:]; DO=DO[1000:]; D=d[1000:]
    ols=-(np.cov(DO,A)[0,1]/A.var())
    iv=-(np.cov(DO,D)[0,1]/np.cov(A,D)[0,1])
    return ols,iv
print("   kappa  dither_sd   u_OLS    u_IV   (truth 1.000)")
for kappa in (0.0,0.5,1.0):
    for sd in (0.3,1.0):
        o,i=closed(kappa,sd)
        print(f"   {kappa:5.1f}  {sd:9.1f}   {o:6.3f}   {i:6.3f}")

print("\nC. Reinforcement: new node links to existing node i with prob ~ deg_i^gamma. 20 seed nodes, node 0 = somatic anchor with head start w0; 1500 added nodes; 200 runs")
def attach(gamma,w0,r,M0=20,N=1500):
    deg=np.ones(M0+N); deg[0]=w0; n=M0
    for _ in range(N):
        c=np.cumsum(deg[:n]**gamma); i=int(np.searchsorted(c,r.random()*c[-1])); i=min(i,n-1)
        deg[i]+=1; deg[n]=1; n+=1
    top=int(np.argmax(deg)); return top, deg[top]/deg.sum()
print("   gamma  w0   P(anchor is top hub)   mean share of top hub   distinct seed winners (of 20) over 200 runs")
for gamma in (0.5,1.0,1.5,2.0):
    for w0 in (1,3,10):
        r=np.random.default_rng(5); wins=0; sh=[]; winners=set()
        for _ in range(200):
            top,s=attach(gamma,w0,r); wins+=(top==0); sh.append(s); winners.add(top)
        print(f"   {gamma:4.1f}  {w0:3d}   {wins/200:19.3f}   {np.mean(sh):20.3f}   {len([x for x in winners if x<20])}")
print(f"\n(elapsed {time.time()-t0:.0f}s)")
