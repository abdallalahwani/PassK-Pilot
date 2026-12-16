"""Stopped pass@k evaluation. Run from the extracted folder using python pilot.py."""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
import csv
import json
from pathlib import Path
from math import comb
import numpy as np
from scipy.special import gammaln as lg, digamma, betaln
from scipy.optimize import minimize
from scipy.stats import hypergeom
from stopped import evaluate

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
DATA=json.loads((ROOT/'data'/'counts.json').read_text())

def failure(n,c,k):
    """Probability a random k-subset misses all c successes. Return 0 for k>n
    only when an earlier hit ensures the actual queried prefix succeeded."""
    n,c,k=np.broadcast_arrays(n,c,k)
    safe=np.maximum(1,n-c-k+1)
    z=lg(n-c+1)-lg(safe)+lg(np.maximum(1,n-k+1))-lg(n+1)
    return np.where(k>n-c,0.,np.where(c==0,1.,np.exp(np.minimum(z,0.))))

def all_k(n,c):
    return 1-failure(np.asarray(n)[...,None],np.asarray(c)[...,None],np.arange(1,n+1))

def stop_score(n,r,t,s,k):
    """Score at the first r successes or at cap n. t is the observed length, s the count.
    k can be an array. For stopped cases k>=t, return one."""
    assert 1<=r<=n and 0<=s<=min(r,t) and (s==r or t==n)
    if s==r:
        return 1-failure(t-1,r-1,k)
    return 1-failure(n,s,k)

def online(draw,n,r):
    """One call to draw() gives the binary grade of one fresh attempt on one prompt."""
    record = evaluate(lambda size: [draw()], n, r)
    return record.t, np.fromiter(record.curve(), dtype=float, count=n)

def expected_cost(n,c,r):
    return np.where(c<r,n,(n+1)*r/(c+1))

def pmatrix(n,r):
    # Rows correspond to full counts 0..n. Columns 0..r-1 are terminal counts
    # below r. Columns r..n denote the time of the rth hit.
    P=np.eye(n+1)
    t=np.arange(r,n+1)[None,:]
    c=np.arange(r,n+1)[:,None]
    P[r:,r:]=hypergeom.pmf(r-1,n,c,t-1)*(c-r+1)/(n-t+1)
    assert np.max(abs(P.sum(1)-1))<1e-11
    return P

def score_tables(n,r):
    U=all_k(n,np.arange(n+1))
    G=np.vstack([stop_score(n,r,n if j<r else j,min(r,j),np.arange(1,n+1)) for j in range(n+1)])
    t=np.maximum(np.arange(n+1),r)
    plug=1-failure(t[:,None],r,np.arange(1,n+1))
    plug[:r]=U[:r]
    return U,G,plug

def costs():
    with open(OUT/'costs.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['panel','items','n','k_min','r','max_error_pp','full_draws','expected_draws','fraction_saved','expected_if_batch8','expected_if_batch16'])
        for name,d in DATA.items():
            n=d['n']; c=np.array(d['c'])
            choices={128:[(32,23),(61,12),(64,11)],64:[(32,10)],10000:[(100,666),(1000,67)]}
            for k,r in choices[n]:
                err=comb(n-r,k)/comb(n-1,k)
                assert err<=.001
                z=expected_cost(n,c,r).sum()
                batches=[]
                for b in (8,16):
                    if n<=128:
                        times=np.maximum(r,np.arange(n+1))
                        times[:r]=n
                        batches.append(float((pmatrix(n,r)[c]@(((times+b-1)//b)*b)).sum()))
                    else: batches.append('')
                w.writerow([name,len(c),n,k,r,100*err,len(c)*n,z,1-z/(len(c)*n),*batches])
                if n==128 and r==12:print(name,'expected attempts',z,'batched',batches)

def beta_fit(c,t,K):
    """Population beta-binomial MLE following eqs 16-17 of Kazdan et al.
    Evaluate this predictive model on the same stopped transcript. No extrapolation
    past the original cap and no claim of reproducing their original protocol."""
    def f(x):
        a,b=np.exp(x)
        obj=betaln(a,b)-betaln(a+c,b+t-c).mean()
        term=digamma(a+b+t).mean()-digamma(a+b)
        grad=np.exp(x)*[digamma(a)-digamma(a+c).mean()+term,digamma(b)-digamma(b+t-c).mean()+term]
        return obj,grad
    opts={'ftol':1e-13,'gtol':1e-8}
    runs=[minimize(f,np.log(init),jac=True,method='L-BFGS-B',bounds=[(-12,12)]*2,options=opts)
          for init in ((.25,.25),(1.,1.),(.1,1.))]
    best=min(runs,key=lambda result:result.fun)
    assert np.isfinite(best.fun) and np.linalg.norm(best.jac)<1e-5
    a,b=np.exp(best.x)
    return -np.expm1(betaln(a,b+K)-betaln(a,b))

def closed_form():
    n,r=128,12
    P=pmatrix(n,r)
    U,G,plug=score_tables(n,r)
    assert np.max(abs(P@G-U))<1e-11
    print('largest departure from the identity P @ G = U',np.abs(P@G-U).max())
    # Work in failure probabilities. Subtracting moments of scores close
    # to 1 previously left spurious nonzero RMSE even at k=n.
    K = np.arange(1, n+1)
    Q = failure(n, np.arange(n+1)[:, None], K)
    times = np.arange(r, n+1)[:, None]
    for label,threshold in [('corrected',r-1),('uncorrected',r),('first_hit',None)]:
        if threshold is None:
            bias=np.zeros_like(U); var=Q*U
        else:
            misses = Q.copy()
            misses[r:] = failure(times-(r-threshold), threshold, K)
            errors = misses[None,:,:] - Q[:,None,:]
            bias = -np.einsum('ij,ijk->ik', P, errors)
            if label == 'corrected':
                assert np.max(np.abs(bias)) < 1e-11
                bias.fill(0)
            centered = errors + bias[:,None,:]
            var = np.einsum('ij,ijk,ijk->ik', P, centered, centered)
        grouped=[]
        for name in ['Distill','DeepScaleR']:
            c=np.array(DATA[name]['c'])
            grouped.append((U[c].mean(0),bias[c].mean(0),var[c].mean(0)/len(c)))
        diff=grouped[1][0]-grouped[0][0]
        b=grouped[1][1]-grouped[0][1]
        v=grouped[1][2]+grouped[0][2]
        rmse=np.sqrt(b*b+v)
        print(label,'paired gap RMSE pp at k 1 8 16 32 61 64 96 128',np.round(rmse[[0,7,15,31,60,63,95,127]]*100,5))
        with open(OUT/(label+'.csv'),'w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['k','full_distill','full_rl','full_gap','expected_gap_error','gap_RMSE','max_item_error'])
            for i in range(n):
                mx=np.max(np.abs(errors[:,:,i][P>0])) if threshold is not None else ''
                w.writerow([i+1,grouped[0][0][i],grouped[1][0][i],diff[i],b[i],rmse[i],mx])
    print('Full gap range for k 61..128 in pp',diff[60:].min()*100,diff[60:].max()*100)

def replay(reps=1000, beta_reps=100):
    rng=np.random.default_rng(180773)
    n,r=128,12
    K=np.arange(1,n+1)
    U,G,plug=score_tables(n,r)
    full=[]; approx=[]; naive=[]; beta=[]; counts=[]
    for name in ('Distill','DeepScaleR'):
        c=np.array(DATA[name]['c'])
        # Simulate random order by drawing the negative hypergeometric hitting time.
        # In distribution T-r is beta-binomial(n-c, r, c-r+1).
        idx=c>=r
        t=np.full((reps,len(c)),n)
        t[:,idx]=r+rng.binomial(n-c[idx],rng.beta(r,c[idx]-r+1,size=(reps,int(idx.sum()))))
        states=np.where(idx,t,c)
        counts.append(t.sum(1))
        full.append(U[c].mean(0))
        hist=np.vstack([np.bincount(row,minlength=n+1) for row in states])/len(c)
        approx.append(hist@G)
        naive.append(hist@plug)
        beta.append(np.vstack([beta_fit(np.minimum(c,r),obs,K) for obs in t[:beta_reps]]))
    gap=full[1]-full[0]
    draws=counts[0]+counts[1]
    print('replays, mean draws, range',reps,draws.mean(),draws.min(),draws.max())
    with open(OUT/'paired_replay.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['replay','draws','method','max_abs_gap_error','max_abs_gap_error_k61_to128','pass1_gap','pass61_gap','pass128_gap','all_high_k_negative'])
        for label,results in [('corrected',approx),('uncorrected',naive),('beta_fit',beta)]:
            z=results[1]-results[0]
            err=np.abs(z-gap)
            hi=err[:,60:].max(1)
            print(label,'max abs gap error over k 1..128, in pp, median p95 max',100*np.quantile(err.max(1),[.5,.95,1.]),'high k max pp',100*hi.max())
            for i,row in enumerate(z):
                w.writerow([i,draws[i],label,err[i].max(),hi[i],row[0],row[60],row[-1],int((row[60:]<0).all())])

if __name__=='__main__':
    costs()
    closed_form()
    replay()
