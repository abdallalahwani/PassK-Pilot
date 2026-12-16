"""Download public model and benchmark inputs. Never load remote model code."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

CACHE = Path(__file__).resolve().parents[1] / 'cache'
REPO = 'mlx-community/Qwen3-1.7B-4bit'
REV = '3b1b1768f8f8cf8351c712464f906e86c2b8269e'
MODEL = CACHE / 'qwen3-1.7b'
def download(meta):
    name = meta['rfilename']
    if not name.endswith(('.safetensors','.json','.txt')):
        return
    path = MODEL / name
    if path.parent != MODEL:
        raise ValueError(name)
    part = path.with_suffix(path.suffix+'.part')
    if not path.exists():
        subprocess.run(['curl','--fail','--silent','--show-error','--location','--retry','3',
                        '--max-time','1800','-o',str(part),f'https://huggingface.co/{REPO}/resolve/{REV}/{name}'],check=True)
    src = path if path.exists() else part
    if 'lfs' in meta:
        h = hashlib.sha256()
        expected = meta['lfs']['sha256']
    else:
        h = hashlib.sha1(f"blob {meta['size']}\0".encode())
        expected = meta['blobId']
    with src.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):
            h.update(chunk)
    if src.stat().st_size != meta['size'] or h.hexdigest()!=expected:
        raise IOError(f"hash mismatch for {name}")
    src.replace(path)
    print('verified',name,meta['size'],flush=True)

if __name__ == '__main__':
    MODEL.mkdir(exist_ok=True,parents=True)
    with urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true') as r:
        meta=json.load(r)
    assert meta['sha']==REV
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(download,meta['siblings']))

DATA = {
    'gsm8k': ('https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl',
              '3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'),
    'crux': ('https://raw.githubusercontent.com/facebookresearch/cruxeval/190faf16d175b5847b0af05d937872b1fb395942/data/cruxeval.jsonl',
             '8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96'),
}
def dataset(key):
    url,sha = DATA[key]
    path = CACHE / f'{key}.jsonl'
    if not path.exists():
        with urlopen(url,timeout=90) as resp:
            path.write_bytes(resp.read())
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
        raise IOError(f'bad source {key}')
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

if __name__=='__main__':
    for key in DATA:
        print(key,len(dataset(key)))
