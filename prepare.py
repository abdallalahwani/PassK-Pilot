"""Rebuild compact counts and optional order checks from hash-verified sources."""
import argparse
import io
import json
from hashlib import sha1
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parent


def source_reader(folder):
    sources = json.loads((ROOT / "sources.json").read_text())

    def source(key):
        s = sources[key]
        if folder:
            raw = (Path(folder) / s["file"]).read_bytes()
        else:
            with urlopen(s["url"], timeout=45) as response:
                raw = response.read()
        # Some transfers add a trailing newline. Test the raw file first,
        # since the original DeepScaleR JSONL blobs already end in newlines.
        candidates = [raw]
        if folder and s["file"].endswith(".json") and raw.endswith(b"\n"):
            candidates.append(raw[:-1])
        for b in candidates:
            if sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest() == s["sha"]:
                return b
        raise RuntimeError("Upstream blob hash mismatch for " + key)

    return source


def main(folder=None, check=False, ordered=False):
    source = source_reader(folder)
    trials, tokens, audit = {}, {}, []

    def panel(name, z, lengths=None):
        if not np.isin(z, [0, 1]).all():
            raise ValueError(f"nonbinary outcome in {name}")
        n = z.shape[1]
        counts = z.sum(1, dtype=int)
        trials[name] = {"n": n, "c": counts.tolist()}
        if lengths is not None:
            if (lengths.shape != z.shape or lengths.dtype.kind not in "ui"
                    or np.any(lengths < 0)):
                raise ValueError("invalid output lengths")
            # Only retain two totals per prompt, never answers or question text.
            tokens[name] = np.column_stack(((lengths * z).sum(1),
                                             (lengths * (1-z)).sum(1))).astype(int).tolist()
        if ordered:
            from order_check import replay
            audit.extend(replay(name, z, lengths))

    for i, name in enumerate(json.loads(source("manifest"))["configs"]):
        with np.load(io.BytesIO(source("mb" + str(i))), allow_pickle=False) as raw:
            z = raw["is_correct"]
        assert z.ndim == 2 and z.shape[1] == 10000
        panel(name, z)

    ids = None
    for i, name in enumerate(["Distill", "DeepScaleR"]):
        rows = [json.loads(x) for x in source("ds" + str(i)).splitlines() if x.strip()]
        now = [(d["id"], d["source"]) for d in rows]
        assert len(set(x[0] for x in now)) == len(rows) == 1060
        assert all(d["n"] == 128 and 0 <= d["c"] <= 128 for d in rows)
        assert ids is None or now == ids
        ids = now
        trials[name] = {"n": 128, "c": [d["c"] for d in rows]}

    for i in [1, 2]:
        for name, rows in json.loads(source("da" + str(i)))["models"].items():
            z = np.array([v["correct"] for v in rows])
            assert z.shape == (200, 64)
            panel(name, z, np.array([v["len"] for v in rows]))

    for filename, values in [("counts.json", trials), ("token_totals.json", tokens)]:
        path = ROOT / "data" / filename
        text = json.dumps(values) + "\n"
        if check:
            if path.read_text() != text:
                raise RuntimeError("reconstruction differs from " + filename)
            print("Verified", filename)
        else:
            path.write_text(text)
    if ordered:
        from order_check import write_audit
        write_audit(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", help="use local upstream files named as in sources.json")
    parser.add_argument("--check", action="store_true", help="compare without replacing data files")
    parser.add_argument("--ordered", action="store_true", help="audit the supplied binary order")
    main(**vars(parser.parse_args()))
