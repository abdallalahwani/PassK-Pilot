"""Exact small cases, full-size independent rational check and finite-sample bounds."""
from pilot import *
from fractions import Fraction
from itertools import product
from collections import Counter, defaultdict
from scipy.optimize import minimize_scalar

def H(n,c,k):
    return Fraction(1) if k>n else 1-Fraction(comb(n-c,k),comb(n,k))

def exhaustive():
    combos=0
    for n in range(1,10):
        strings=list(product([0,1],repeat=n))
        for r in range(1,n+1):
            for k in range(1,n+1):
                by_c=defaultdict(list)
                for bits in strings:
                    c=sum(bits); t=0; s=0
                    for x in bits:
                        t+=1;s+=x
                        if s==r:break
                    z=H(t-1,r-1,k) if s==r else H(n,c,k)
                    by_c[c].append(z)
                    combos+=1
                for c,z in by_c.items():assert sum(z)/len(z)==H(n,c,k)
    print('Exact small cases passed for',combos,'string / r / k combinations')

def integer_check():
    # For each c,k count the strings whose first k bits contain at least one success.
    # At T=t there are C(t-1,r-1) compatible arrangements of the prefix followed
    # by the terminal hit, and C(n-t,c-r) suffixes. Use integer arithmetic throughout.
    n=128;r=12
    for k in range(1,n+1):
        prefix=[comb(t-1,r-1)-(comb(t-1-k,r-1) if t>k else 0) for t in range(r,n+1)]
        for c in range(n+1):
            target=comb(n,c)-comb(n-k,c)
            if c<r:out=comb(n,c)*H(n,c,k)
            else:out=sum(d*comb(n-t,c-r) for t,d in enumerate(prefix,r))
            assert out==target
    print('Exact conditional identity verified for every c,k at n=128, r=12')
    high=Fraction(comb(n-r,61),comb(n-1,61))
    q=lambda c:Fraction(comb(n-c,61),comb(n,61))
    assert q(10)*(1-q(4))>Fraction(1,1000)
    assert Fraction(12*128,11*124)<Fraction(1127,1000)
    assert high*2<Fraction(1,1000)
    print('Worst-case paired absolute error, simple upper bound, percentage points',float(2*high)*100)
    a,b=[DATA[name]['c'] for name in ['Distill','DeepScaleR']]
    def true_gap(k):
        return Fraction(sum(comb(n-c,k) for c in a)-sum(comb(n-c,k) for c in b),len(a)*comb(n,k))
    assert max(true_gap(k) for k in range(61,129))<-2*high
    print('Every k=61..128 point-estimate sign preserved under all possible orders')

def full_grid_bound():
    # Numerical Chernoff bound. Any nonnegative lambda works, so a suboptimal
    # minimizer affects the tightness only. A small margin is added to each MGF.
    n,r,m=128,12,1060
    P=pmatrix(n,r)
    U,G,_=score_tables(n,r)
    eps=.015
    out=[]
    for k in range(1,n+1):
        d=G[None,:,k-1]-U[:,None,k-1]
        if 2*np.abs(d[P>0]).max()<eps:
            out.append((k,0.,0.));continue
        def f(lam):
            A=(P*np.exp(lam*d)).sum(1).max()+1.e-11
            B=(P*np.exp(-lam*d)).sum(1).max()+1.e-11
            return np.log(A)+np.log(B)-lam*eps
        z=minimize_scalar(f,bounds=(0,200),method='bounded')
        out.append((k,z.x,2*np.exp(m*z.fun)))
    with open(OUT/'confidence.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['k','lambda','upper_tail_bound_two_sided']);w.writerows(out)
    print('Numerical union bound at 1.5 pp over all 128 gaps',sum(row[2] for row in out))

def batched_control():
    n=128;r=12; m=1060; rng=np.random.default_rng(180773)
    U,G,plug=score_tables(n,r)
    z=[]
    for name in ['Distill','DeepScaleR']:
        counts=np.array(DATA[name]['c'])
        order=rng.random((m,n))
        outcomes=np.argsort(order,axis=1)<counts[:,None]
        reached=outcomes.cumsum(1)==r
        T=np.where(reached.any(1),reached.argmax(1)+1,n)
        assert (outcomes.sum(1)==counts).all()
        direct=[]
        for i in range(m):
            t,g=online(iter(outcomes[i]).__next__,n,r)
            assert t==T[i]
            direct.append(g)
        assert np.max(np.abs(np.array(direct)-G[np.where(counts>=r,T,counts)]))<1e-12
        z.append((np.array(direct)-U[counts]).mean(0))
    print('Independent explicit random order check passed. Largest high-k gap error in pp',
          100*np.abs(z[1][60:]-z[0][60:]).max())

if __name__=='__main__':
    exhaustive()
    integer_check()
    full_grid_bound()
    batched_control()
