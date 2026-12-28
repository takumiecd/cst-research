# Training with the revised count from a fixed Atom rate

English (canonical) | [日本語](split-ffn-replication-20261226.ja.md)

**The new 110D setting passed the three-seed criterion by a small margin.** At 7,680 updates the mean CE gaps were +0.01544 and +0.01909 nats per byte. Two of the three pairs passed individually. Dense had the lower final CE on each segment in all three pairs.

## Independent seeds at width 256

We fixed the Atom rate at 0.008 and the target initial change at 0.1357110937. The [revised curve](split-ffn-response-20261226.md) gives a continuous multiplier of 110.429. We used 110D, or 28,160 Atoms per FFN matrix, and set λ to 0.01548486264 after rounding. We kept the ordinary Adam learning rate of 0.001, the Atom rate and λ constant. The earlier 111D result used a different formula and different seeds. The width, task and rate were already explored.

We trained one full Dense and one CST model per new seed, matched on ordinary weights and batch order. The declared target requires mean CST minus Dense CE at most +0.02 nats per predicted byte on both validation segments at 7,680 updates. Each pair is prefix / tail, 131,072 and 1,015,808 predicted bytes. In the last column μ reports the number of seeds that met both thresholds individually.

| Seed | Dense CE | 110D CE | Difference | ≤0.02 |
|---:|---|---|---|---:|
| 846111 | 1.45086 / 1.44225 | 1.47470 / 1.46712 | +0.02384 / +0.02487 | × |
| 846112 | 1.46499 / 1.45156 | 1.47219 / 1.46663 | +0.00721 / +0.01508 | ✓ |
| 846113 | 1.44924 / 1.43525 | 1.46452 / 1.45259 | +0.01527 / +0.01733 | ✓ |
| μ | 1.45503 / 1.44302 | 1.47047 / 1.46211 | +0.01544 / +0.01909 | 2/3 |

The tail had only 0.00091 nats of headroom. Removing seed 846112 raises that mean to +0.02110. The [separate finite-step check](split-ffn-prospective-20261226.md) measured a mean target error of 1.80% at this learning rate on nine other settings. Accurately targeting the first update leaves meaningful variation in downstream loss.

### Omitting one seed

Entries are mean paired differences on the prefix at each training checkpoint and on the tail at the final step. The row with no omission is the primary result. Sensitivity to omitting a seed does not supply a confidence interval.

| Omit | 1,920 | 3,840 | 5,760 | 7,680 | Tail | Both ≤0.02 |
|---:|---:|---:|---:|---:|---:|---:|
| — | +0.01875 | +0.01317 | +0.01807 | +0.01544 | +0.01909 | ✓ |
| 846111 | +0.01647 | +0.00849 | +0.01216 | +0.01124 | +0.01620 | ✓ |
| 846112 | +0.02526 | +0.02065 | +0.02497 | +0.01956 | +0.02110 | × |
| 846113 | +0.01451 | +0.01036 | +0.01708 | +0.01553 | +0.01997 | ✓ |

These trials differ from the [original 111D comparison](split-ffn-inverse-20261226.md) in seed, penalty and count. We did not pool the means or infer a causal effect of moving by one multiplier. All comparisons use previously examined validation segments.

## Costs and reproduction

We measured mean synchronized full update times after 10 warm-up updates, excluding evaluation. Setup includes initial validation. CUDA peaks include setup and validation during training, before reload.

| Model | Parameters | ms/step | Setup s | Allocated MiB | Reserved MiB |
|---|---:|---:|---:|---:|---:|
| Dense | 2,510,336 | 1.76 | 0.53 | 147.37 | 178.00 |
| 110D | 1,782,272 | 21.28 | 0.90 | 160.47 | 190.00 |

Times and peaks are means over the three seeds. The model uses 71.0% of the trainable scalars of Dense and the FFN uses 53.7%. The ratio of mean step times was 12.06× on this frozen spectral path. The [faster retained weight experiment](split-ffn-fast-20261226.md) used separate seeds and counts. We keep its cost comparison separate.

[Training records](split-ffn-replication-20261226-measures.csv) · [Paired gaps](split-ffn-replication-20261226-gaps.csv) · [Registration and hashes](../src/cst_research/studies/split-ffn-replication-20261226.json). Three decoder blocks, WikiText-103 raw v1, 24 × 64 predictions per step, fourfold expansion, balanced Split Fourier initialization, first-moment transport only, no decay. We verified the ordinary initial weights, training orders, saved optimizer steps and model reloads. The GPU was an RTX 6000 Ada 48 GB, SM 8.9, driver 570.86.15 with PyTorch 2.9.1+cu128 and Triton 3.5.1, explicit FP32 spectral weights and TF32 off.

Set TORCHCST_ROOT to the recorded checkout and supply data/train.npy, data/validation.npy and data/tail.npy. Use a fresh output path.

~~~bash
export PYTHONPATH="$PWD:$PWD/src:$TORCHCST_ROOT/src"
out=evidence/xv26-replay
mkdir -p "$out"
study=split-ffn-replication-20261226
python -S -m scripts.split_ffn_response --width 256 --eta 0.008
for i in $(seq 0 5)
do
    python -m scripts.split_ffn_matrix --study "$study" --index "$i" --out "$out/runs"
done
python -S -m scripts.split_ffn_matrix_report --study "$study" --runs "$out/runs" --out "$out"
python -S -m scripts.split_ffn_replication --out "$out"
PYTHONPATH=src python -S -m unittest discover -s tests -p test_split_ffn_replication.py -v
python -m cst_research validate --json
~~~
