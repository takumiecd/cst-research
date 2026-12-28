# Which setting changed FFN learning at 4,096 Atoms?

English (canonical) | [日本語](split-ffn-factorial-20261226.ja.md)

At width 1024, raising the FFN Atom rate eightfold and dividing the penalty by eight improved cross-entropy on both validation segments for all three seeds. The two replications also improved at width 512. Even the best of the four settings remained more than 0.09 nats per byte behind full Dense on both means at both widths.

## Replication on two additional training seeds

At width $D$, put $s=D/256$. The ordinary learning rate remains $0.001/s$. The [previous study](split-ffn-lr-20261226.md) kept the number of Atoms per projection fixed and used one seed. We completed the missing λ-only control and repeated all four cells on seeds 846008 and 846009. A joint change multiplies only the six FFN table rates by $s^{3/2}$ and divides λ by that factor. The joint setting keeps the baseline product at each width. We chose the pair before each fit and held both rates and λ constant for all 7,680 updates. The gradients, moments and effective-weight metric evolve during training.

The primary comparison is joint minus base at width 1024 for the two added seeds. A negative value favors the joint setting. We required a lower **mean** validation cross-entropy (CE) on both disjoint segments after 7,680 updates. The final column counts seeds with both differences below zero. Interaction equals joint minus rate only minus λ only plus base. A negative interaction indicates a larger gain from raising the rate at the smaller penalty. The other rows are secondary comparisons.

| Width | Contrast | Prefix ΔCE | Tail ΔCE | Both negative |
|---:|---|---:|---:|---:|
| 512 | Joint − base | -0.01011 | -0.00726 | 2/2 |
| 512 | Joint − rate only | -0.00530 | -0.00616 | 2/2 |
| 512 | Joint − λ only | -0.00550 | -0.00360 | 2/2 |
| 512 | Interaction | -0.00069 | -0.00251 | 1/2 |
| 1024 | Joint − base | -0.00946 | -0.00670 | 2/2 |
| 1024 | Joint − rate only | -0.00762 | -0.00470 | 2/2 |
| 1024 | Joint − λ only | -0.01014 | -0.00714 | 2/2 |
| 1024 | Interaction | -0.00830 | -0.00513 | 2/2 |

At width 1024 and the original rate, weakening the penalty alone changed the two means by +0.00068 and +0.00044. Increasing the rate alone changed them by −0.00184 and −0.00200. The negative interaction was present on both segments in both replications. At width 512 the interaction sign was less consistent.

## All three seeds including the original fit

CE is measured in nats per byte. Reset and removal show mean increases in prefix CE after restoring just the FFN tables to their starting values or zeroing the residual FFN outputs. Original CE was verified after restoring the trained state. These interventions describe model dependence. They cannot estimate performance from training a separate model without the FFN.

| Width | Condition | Atom rate | λ | Prefix CE | Tail CE | Reset | Removal |
|---:|---|---:|---:|---:|---:|---:|---:|
| 512 | Base | 0.0005 | 1 | 1.55265 | 1.54042 | +0.00651 | +0.02910 |
| 512 | Rate only | 0.0014142 | 1 | 1.54990 | 1.54088 | +0.03804 | +0.07348 |
| 512 | λ only | 0.0005 | 0.353553 | 1.55032 | 1.53929 | +0.01751 | +0.04669 |
| 512 | Joint | 0.0014142 | 0.353553 | 1.54638 | 1.53556 | +0.14868 | +0.20769 |
| 512 | Dense | — | — | 1.44154 | 1.43255 | — | — |
| 1024 | Base | 0.00025 | 1 | 1.52830 | 1.51643 | -0.00023 | +0.00821 |
| 1024 | Rate only | 0.002 | 1 | 1.52648 | 1.51526 | +0.00256 | +0.01471 |
| 1024 | λ only | 0.00025 | 0.125 | 1.52818 | 1.51668 | +0.00093 | +0.01174 |
| 1024 | Joint | 0.002 | 0.125 | 1.52011 | 1.50971 | +0.27113 | +0.34369 |
| 1024 | Dense | — | — | 1.42767 | 1.41773 | — | — |

At width 1024 the joint setting ranked first among the four on each seed and segment. Resetting the trained FFN raised mean prefix CE by 0.27113, compared with −0.00023 for the baseline. At width 512 the original seed had a slightly worse prefix (+0.00143) and nearly identical tail (−0.00005) relative to baseline. The three-seed joint gaps to Dense were +0.10484 and +0.10301 at 512, and +0.09243 and +0.09198 at 1024. None of the six joint fits met the Dense target on both segments. The intervention demonstrates considerable use of the learned FFN despite that gap.

[New fits](split-ffn-factorial-20261226-measures.csv) · [Per-seed differences and interaction](split-ffn-factorial-20261226-contrasts.csv) · [Registration and hashes](../src/cst_research/studies/split-ffn-factorial-20261226.json)

## Scope and replication

The historical controls were the seed-846007 [baseline FFNs](split-4096-20261226-measures.csv), [ablations](split-ffn-lr-20261226-controls.csv), [joint and rate-only runs](split-ffn-lr-20261226-measures.csv) and [Dense for all three seeds](split-4096-20261226-reference.csv). The Dense target is a gap of at most +0.02 on each segment. No unseen test data were used. WikiText-103 raw v1 training uses 24 × 64 targets per update for 11,796,480 total draws per fit. The validation prefix and tail contain 131,072 and 1,015,808 targets. Validation reuse and two replication seeds limit inference.

We compared initialization, data order, moments and group rates, checkpoint hashes, reload and segment scores. Both new Dense fits at seed 846008 reproduced the four earlier prefix scores and final tail score exactly. Job fc26 used a single RTX 6000 Ada 48 GB, SM 8.9, driver 570.86.15, PyTorch 2.9.1+cu128, Triton 3.5.1. The frozen model uses three blocks and expansion 4, balanced initialization, FP32 with TF32 disabled, explicit spectral weights, first-moment transport only and no decay. Dense uses Adam.

Means below cover only the new fits. Synchronized timings include complete updates after ten warm-ups and exclude evaluation. Setup includes initial validation. Peaks are CUDA allocator values during setup and training including validation, before final reload. The Dense timing uses one replay at each width.

| Width | Model | Fits | ms/step | Setup s | Allocated MiB | Reserved MiB |
|---:|---|---:|---:|---:|---:|---:|
| 512 | Dense | 1 | 6.42 | 0.64 | 317.29 | 390.00 |
| 512 | CST | 9 | 17.33 | 0.95 | 257.79 | 344.00 |
| 1024 | Dense | 1 | 21.21 | 1.13 | 880.90 | 1066.00 |
| 1024 | CST | 9 | 61.89 | 1.61 | 564.57 | 722.00 |

Set TORCHCST_ROOT to the pinned source and put train.npy, validation.npy and tail.npy in data/. Use an empty output directory. The standalone report reads the recorded tables by default.

~~~bash
export PYTHONPATH="$PWD:$PWD/src:$TORCHCST_ROOT/src"
out=evidence/fc26-replay
mkdir -p "$out"
for i in $(seq 0 19)
do
    python -m scripts.split_ffn_matrix --index "$i" --out "$out/runs"
done
python -S -m scripts.split_ffn_matrix_report --runs "$out/runs" --out "$out"
PYTHONPATH=src python -S -m scripts.split_ffn_matrix_report
PYTHONPATH=src python -S -m unittest discover -s tests -p test_split_ffn_matrix.py -v
python -m cst_research validate --json
~~~
