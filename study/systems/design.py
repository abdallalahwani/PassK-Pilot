"""Create the local pre-run plan. This script performs no inference."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from fractions import Fraction
from fetch import REV, REPO, DATA

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE.parent))
from certify import paired_extrema

def choose(n, low, tolerance, overshoot, concurrency, subjects):
    # Minimize worst-case within-block slack among feasible fill policies.
    r=next(h for h in range(1,n+1) if all(
        max(paired_extrema(n,h,k)[:2])<=tolerance for k in range(low,n+1)))
    max_batch=1+int(overshoot*r)
    batch=min(max_batch, (concurrency+subjects-1)//subjects)
    return r, batch

def create():
    n,low,parallel,m=32,16,32,16
    e,slack=Fraction(1,200),Fraction(3,20)
    r,b=choose(n,low,e,slack,parallel,m)
    assert (r,b)==(7,2)
    seed=127139
    rng=random.Random(seed)
    blocks=[]
    for key,size in [('gsm8k',1319),('crux',800)]:
        subset=rng.sample(range(size),4*m)
        order=['full','stop']*2
        rng.shuffle(order)
        for j,first in enumerate(order):
            blocks.append(dict(domain=key,block=j,indices=subset[j*m:(j+1)*m],
                               order=[first,'full' if first=='stop' else 'stop']))
    rng.shuffle(blocks)
    return dict(model=REPO,revision=REV,seed=seed,n=n,k_min=low,score_tolerance=str(e),
                max_overshoot_fraction_of_threshold=str(slack),r=r,batch=b,
                completion_batch_size=parallel,prefill_batch_size=8,temperature=.7,
                max_tokens=dict(gsm8k=192,crux=64),enable_thinking=False,blocks=blocks,
                dataset_hashes={k:v[1] for k,v in DATA.items()},
                prompts=dict(gsm8k='Solve this math problem. Show a short calculation, then end with #### followed by only the final numeric answer.\n\n{question}',
                             crux='What value does this Python call return? Output only the exact Python literal, using quotes for strings. No explanation or code fences.\n\n{code}\n\nf({input})'),
                grading=dict(gsm8k='Last #### followed by a signed decimal at the end, optional commas and final period. Compare exact decimals with the reference. No fallback on truncation.',
                             crux='Parse the entire response as a Python literal using ast.literal_eval and require equal values and equal outer type.'),
                timing='Paired wall-clock ratio, sums over blocks within domain. Include prompt formatting, tokenization, generation, decoding, grading and final synchronization. Exclude weights, warm-up and file I/O.',
                accuracy='On each full bank, apply the rule offline in attempt-index order and compare with its combinatorial score. Analyze live arm disagreements separately.',
                inferential_scope='Four distinct paired blocks per domain. Describe speed ratios and each block. No significance claim or population time prediction.')
if __name__=='__main__':
    p=BASE/'protocol/live.json'
    plan=create()
    if p.exists():
        assert json.loads(p.read_text())['plan']==plan
    else:
        p.write_text(json.dumps(dict(recorded_utc=datetime.now(timezone.utc).isoformat(),plan=plan),indent=2)+'\n')
    print(sha256(p.read_bytes()).hexdigest(),p)
