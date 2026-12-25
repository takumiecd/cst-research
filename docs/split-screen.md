# Split Fourier screen

[日本語](split-screen.ja.md)

This is an exploratory protocol. It measures end-to-end training with equal example counts. It does not establish equal runtime, a minimum Atom count or an optimal optimizer.

## Prepare

Use Python 3.11+, PyTorch 2.6+, NumPy and a separate torchcst checkout. Prepare from trusted CIFAR-10 Python batches and the cached WikiText-103 raw v1 Arrow directory with PyArrow. Transfer only the resulting data directory to the training host. Test data is excluded. In the research root run

```bash
export PYTHONPATH="src:$TORCHCST_ROOT/src"
python -m scripts.prepare_split_data "$WIKI_ARROW" "$CIFAR_BATCHES" data
python -m scripts.test_split_screen
python -m scripts.run_split pilot wiki
scripts/split_panel.sh smoke wiki cpu evidence/local
scripts/split_panel.sh smoke cifar cpu evidence/local
```

The registry pins the initial Linear reference. CUDA Conv2d requires the upcoming integrated kernel. Before a GPU cohort, record the final runtime commit, run the corresponding CUDA oracle checks and use a fresh evidence directory. The fixed CUDA selectors request exact FP32 auto plans. An unavailable plan must fail. Run each phase separately on allocated hardware.

```bash
scripts/split_panel.sh smoke wiki cuda evidence/gpu
scripts/split_panel.sh smoke cifar cuda evidence/gpu
scripts/split_panel.sh pilot wiki cuda evidence/gpu
scripts/split_panel.sh pilot cifar cuda evidence/gpu
scripts/split_panel.sh confirm wiki cuda evidence/gpu
scripts/split_panel.sh confirm cifar cuda evidence/gpu
scripts/split_panel.sh scale wiki cuda evidence/gpu
python -m scripts.split_boundary --out evidence/gpu
```

## Conditions

- WikiText uses 16 MiB plus one byte for training, validation prefix of 131,072 predictions, 24 windows of 64 bytes per update. Three causal blocks, width 128, head size 32 and 4× GELU FFN. Compare Dense, each of Q/K/V/O/up/down separately, QK, VO, attention, FFN, and all six. Each projection has 7D Atoms.
- CIFAR uses training rows 0–44,999 with replacement and rows 45,000–49,999 for development. Batch 128, no augmentation. ResNet with three blocks per stage and widths 32/64/128. Replace only the 3×3 residual convolutions in each stage separately or all stages with patch operators, 21 × min(input, output channels) Atoms. Stem, shortcuts and classifier stay dense.
- Compare Adam to CSTAdam at 0.001, movement penalty 1, transport first moment only. Same ordinary initialization and batch stream per seed. Each CST site has its own fixed initialization seed. Replaced weights start from their native initializers. Use terminal validation CE in nats and accuracy. Timings include sampling, forward, backward and step after ten updates. Allocator peaks include evaluation. Eager FP32 only.
- Smoke uses two updates and a small validation slice. Pilot uses seed 846007 for 7,680 / 3,500 updates on language / images. Confirm uses seeds 846007–846009 for 30,720 / 17,500 updates, including the pilot seed. This is a longer development comparison, not independent confirmation.
- Scale uses one seed, 7,680 steps, fixed depth, widths 128/256/512/1024, and 2/4/7/12/20/32 times D Atoms per replaced projection for QK, VO and FFN. Pair against same-width Dense. Report CE gaps at 0.01/0.02/0.05. Refine brackets with independent seeds before fitting any exponent. Flag nonmonotone and unbounded results. No DST control in this panel.
