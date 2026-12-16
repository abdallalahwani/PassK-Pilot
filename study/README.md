# Research extensions

The [evaluation pilot](../README.md) and [research note](../output/pdf/stopped-pass-at-k.pdf) describe the archived comparison. This directory holds the training studies and a separate, paused live evaluation.

## Training

| Topic | Write-up | Implementation |
|---|---|---|
| Stopped policy gradients | [RLVR](RLVR.md) | [rlvr.py](rlvr.py) |
| Variance at equal rollout cost | [Variance and cost](VarianceCost.md) | [variance_cost.py](variance_cost.py) |

The generated [tables](../results/) use the `rlvr_` prefix.

## Live evaluation · paused

The [recorded plan](protocol/live.json) covers eight blocks across GSM8K and CRUXEval-O. Each block has a full and a stopped run. The [nine saved traces](results/live/) cover four complete pairs and one additional full run. The study is incomplete.

| Benchmark | Blocks with both arms | Full arm only | No saved arms |
|---|---|---|---|
| GSM8K | 2, 3 | 1 | 0 |
| CRUXEval-O | 2, 3 | — | 0, 1 |

[Systems code](systems/) includes the design, source download, evaluation and dependency lock files. Model weights, raw benchmark downloads, virtual environments and installation logs are excluded. The [Yang et al. implementation](vendor/yang/) includes its upstream revision and license.
