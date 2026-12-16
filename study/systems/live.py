"""A prospective MLX continuous batching study with per-attempt random keys."""
import argparse
import ast
import json
import platform
import re
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from fetch import MODEL, dataset
from design import BASE, create

def grade(domain, row, text):
    if domain == 'gsm8k':
        found = re.search(r'####\s*([-+]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)\.?\s*$', text)
        if not found:
            return False
        ref = row['answer'].rsplit('####',1)[-1]
        try:
            return Decimal(found[1].replace(',','')) == Decimal(ref.strip().replace(',',''))
        except InvalidOperation:
            return False
    if domain != 'crux':
        raise ValueError(domain)
    try:
        answer = ast.literal_eval(text.strip())
        truth = ast.literal_eval(row['output'])
    except (ValueError, SyntaxError, RecursionError, OverflowError, TypeError):
        return False
    return type(truth) is type(answer) and answer == truth

def keyed_sampler(mx, key, temp):
    # Same seed for (domain, item, attempt, token), independent of completion order.
    pos = 0
    def sample(logp):
        nonlocal pos
        rng = mx.random.key((key << 12) + pos)
        pos += 1
        return mx.random.categorical(logp / temp, key=rng)
    return sample

def run(model, tokenizer, mx, generator_cls, plan, rows, block, arm):
    n, b = plan['n'], plan['batch']
    domain = block['domain']
    items = block['indices']
    limit = plan['max_tokens'][domain]
    todo = {}
    finished = {i:{} for i in items}
    available = {i:0 for i in items}
    cumulative = {i:0 for i in items}
    trace = []
    eos = sorted(tokenizer.eos_token_ids)
    mx.synchronize()
    start = time.perf_counter()
    gen = generator_cls(model, max_tokens=limit, stop_tokens=[[tok] for tok in eos],
                        completion_batch_size=plan['completion_batch_size'],
                        prefill_batch_size=plan['prefill_batch_size'])
    def submit(i):
        first = available[i]
        num = min(b, n-first)
        prompt = plan['prompts'][domain].format(**rows[i])
        prompts = [list(tokenizer.apply_chat_template(
            [{'role':'user','content':prompt}], add_generation_prompt=True,
            enable_thinking=plan['enable_thinking'],tokenize=True)) for _ in range(num)]
        base = plan['seed'] + (2000 if domain=='crux' else 0)*32 + i*32
        samplers = [keyed_sampler(mx, base+idx, plan['temperature'])
                    for idx in range(first,first+num)]
        uids = gen.insert(prompts, samplers=samplers)
        for j, uid in enumerate(uids):
            todo[uid]=(i,first+j,[],len(prompts[j]))
        available[i] += num

    for i in items:
        submit(i)
    t_engine = 0.
    steps=0
    with gen.stats() as stats:
        while todo:
            tic=time.perf_counter()
            responses=gen.next_generated()
            t_engine+=time.perf_counter()-tic
            steps+=1
            if not responses:
                raise RuntimeError('empty decode with live requests')
            for out in responses:
                i,j,tokens,prompt_len=todo[out.uid]
                tokens.append(out.token)
                if not out.finish_reason:
                    continue
                del todo[out.uid]
                d0=time.perf_counter_ns()
                text=tokenizer.decode(tokens[:-1] if out.finish_reason=='stop' else tokens)
                d1=time.perf_counter_ns()
                passed=int(grade(domain,rows[i],text))
                d2=time.perf_counter_ns()
                finished[i][j]=passed
                cumulative[i]+=passed
                trace.append(dict(item=i,attempt=j,hit=passed,inputs=prompt_len,
                                  outputs=len(tokens),end=out.finish_reason,
                                  grade_us=(d2-d1)/1e3,decode_us=(d1-d0)/1e3,
                                  digest=sha256(text.encode()).hexdigest()[:20]))
                if len(finished[i]) == available[i] and available[i]<n:
                    if arm=='full' or cumulative[i]<plan['r']:
                        submit(i)
    mx.synchronize(gen.stream)
    gen.close()
    mx.synchronize()
    elapsed=time.perf_counter()-start
    for i in items:
        seq=[finished[i][j] for j in range(len(finished[i]))]
        if arm=='stop' and sum(seq)>=plan['r']:
            first=next(t for t in range(1,n+1) if sum(seq[:t])>=plan['r'])
            assert len(seq)==min(n, ((first+b-1)//b)*b)
        else:
            assert len(seq)==n
    outputs=sum(rec['outputs'] for rec in trace)
    return dict(domain=domain,block=block['block'],arm=arm,elapsed_s=elapsed,
                next_call_s=t_engine,decode_steps=steps,outputs=outputs,
                inputs=sum(rec['inputs'] for rec in trace),attempts=len(trace),
                tokens_s=outputs/elapsed,trace=trace)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--warmup-only',action='store_true')
    args=parser.parse_args()
    planpath=BASE/'protocol/live.json'
    config=json.loads(planpath.read_text())['plan']
    assert config==create()
    data={key:dataset(key) for key in config['max_tokens']}
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import BatchGenerator
    assert mx.metal.is_available() and mx.default_device()==mx.gpu
    mx.random.seed(config['seed'])
    t=time.perf_counter()
    model,tokenizer=load(str(MODEL),tokenizer_config={'trust_remote_code':False})
    mx.eval(model.parameters())
    mx.synchronize()
    load_s=time.perf_counter()-t
    print('device',mx.default_device(),'load',load_s,'EOS',tokenizer.eos_token_ids,flush=True)
    warm=dict(config,n=2,max_tokens={'gsm8k':32})
    test=run(model,tokenizer,mx,BatchGenerator,warm,
             [dict(question='What is 3 times 4?',answer='#### 12')]*16,
             dict(domain='gsm8k',indices=list(range(16)),block=-1),'full')
    print('warmup', test['elapsed_s'],test['tokens_s'],sum(t['hit'] for t in test['trace']),flush=True)
    if args.warmup_only:
        return
    output=BASE/'results/live'
    output.mkdir(exist_ok=True,parents=True)
    meta=dict(plan_hash=sha256(planpath.read_bytes()).hexdigest(),
              source_hash=sha256(Path(__file__).read_bytes()).hexdigest(),
              device=str(mx.device_info()),os=platform.platform(),python=sys.version,
              packages={k:version(k) for k in ['mlx','mlx-metal','mlx-lm','transformers']},
              load_s=load_s,warmup_s=test['elapsed_s'])
    for block in config['blocks']:
        for arm in block['order']:
            name=f"{block['domain']}-{block['block']}-{arm}"
            path=output/f'{name}.json'
            if path.exists():
                prior=json.loads(path.read_text())
                assert all(prior['meta'][key]==meta[key] for key in ('plan_hash','source_hash','packages'))
                continue
            stamp=datetime.now(timezone.utc).isoformat()
            print('starting',stamp,name,flush=True)
            result=run(model,tokenizer,mx,BatchGenerator,config,data[block['domain']],block,arm)
            result.update(meta=meta,started_utc=stamp)
            part=path.with_suffix('.part')
            part.write_text(json.dumps(result)+'\n')
            part.replace(path)
            print('done',name, result['attempts'],result['outputs'],round(result['elapsed_s'],3),
                  round(result['tokens_s'],2),flush=True)
if __name__=='__main__':
    main()
