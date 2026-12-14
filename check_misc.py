import sys, math, time
import numpy as np
sys.path.insert(0,'review')
from section10_toys import pa_runs
from scipy.stats import chi2
t0=time.time()

print("== A. single-run maximum of the top hub's share (my w0 -> head=w0-1, base=1; 200 runs, 1500 added nodes)")
for gamma in (0.5,1.0):
    for w0 in (1,3,10):
        o=pa_runs(gamma,w0-1,base=1.0,seed=500+int(10*gamma)+w0)
        print(f"gamma={gamma} w0={w0}: mean share={o['share_mean']:.4f} max share (single run)={o['share_max']:.4f}")

print("\n== B. my first Prop-2 setting replicated: 8 channels, noise sd 0.5, eta=0.01, hit when channel-mean u >= 0.95")
def first_pass(sigma, R, K=8, eta=0.01, sn=0.5, seed=0, Tmax=None):
    rng=np.random.default_rng(seed)
    pred=math.log(20)/(eta*sigma**2)
    Tmax=int(3*pred)+200
    u=np.zeros((R,K)); hit=np.full(R,-1)
    for t in range(1,Tmax+1):
        a=sigma*rng.standard_normal(R)
        do=-a[:,None]+sn*rng.standard_normal((R,K))
        u=u-eta*a[:,None]*(do+u*a[:,None])
        newly=(hit<0)&(u.mean(1)>=0.95)
        hit[newly]=t
        if (hit>0).all(): break
    return pred, hit
for s in (0.3,1.0,3.0,0.1):
    R=100 if s>=0.3 else 40
    pred,h=first_pass(s,R,seed=7)
    h=h[h>0]
    five=[h[i*5:(i+1)*5].mean() for i in range(len(h)//5)]
    print(f"sigma_a={s}: predicted {pred:.0f}; mean single-run first crossing {h.mean():.0f} (sd {h.std():.0f}); means of 5 runs: mean {np.mean(five):.0f}, sd {np.std(five):.0f}, range {min(five):.0f}-{max(five):.0f}; n={len(h)}")

print("\n== C. fitness model: attachment prob ~ fitness_i * deg_i (linear), 20 seeds degree 1, node 0 fitness f0, others 1")
def fit_runs(f0, n_add, runs=200, n0=20, seed=0, gamma=1.0):
    rng=np.random.default_rng(seed)
    N=n0+n_add
    deg=np.zeros((runs,N)); deg[:,:n0]=1
    fit=np.ones(N); fit[0]=f0
    rows=np.arange(runs)
    for t in range(n_add):
        n=n0+t
        w=fit[None,:n]*deg[:,:n]**gamma
        cum=np.cumsum(w,1)
        r=rng.random(runs)*cum[:,-1]
        idx=np.minimum((cum<r[:,None]).sum(1),n-1)
        deg[rows,idx]+=1; deg[:,n]=1
    share=deg.max(1)/deg.sum(1); win=(deg.argmax(1)==0).mean()
    return share.mean(), share.max(), win
print("f0  n_add   mean top share   max   P(anchor is top hub)")
for f0 in (1.0,2.0,4.0):
    for n_add,runs in ((150,200),(500,200),(1500,200),(5000,40)):
        m,mx,w=fit_runs(f0,n_add,runs=runs,seed=int(f0*10)+n_add)
        print(f"{f0:3.1f} {n_add:6d}   {m:8.3f}   {mx:6.3f}   {w:6.3f}")

print("\n== D. null calibration for the dither test in Prop 5 (non-movers only; d independent of everything)")
from prop5_boundary import cmi_batch
def null_run(T,reps,seed=0):
    rng=np.random.default_rng(seed)
    d=0.3*rng.standard_normal((T,reps))
    w=np.zeros((T,reps)); est=np.zeros((T,reps)); u=np.zeros((T,reps))
    w1=np.zeros(reps); w2=np.zeros(reps); uu=np.zeros(reps)
    for t in range(T):
        wt=0.5*w1+0.4*w2+0.3*rng.standard_normal(reps)
        est[t]=wt+0.3*rng.standard_normal(reps)
        uu=0.9*uu+0.3*rng.standard_normal(reps)
        u[t]=uu; w[t]=wt; w2,w1=w1,wt
    return d,w,est,u
reps=3000; T=5000
d,w,est,u=null_run(T,reps,seed=3)
for Tc in (2000,5000):
    thr=chi2.ppf(0.999,1)/(2*Tc)
    for nm,z in (("drift",w),("estimate",est),("unrelated",u)):
        f=(cmi_batch(d[:Tc],z[:Tc])>thr).mean()
        print(f"T={Tc} {nm}: false-flag rate {f:.4f} ({int(round(f*reps))} of {reps}; nominal 0.001 -> expect {0.001*reps:.0f})")
print(f"(elapsed {time.time()-t0:.0f}s)")
