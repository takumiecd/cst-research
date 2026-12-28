# How the FFN Atom threshold changes during training

English (canonical) | [日本語](split-ffn-horizon-20261227.ja.md)

## Question

Does the Atom count that looks sufficient at 1,920 updates still look sufficient after 7,680 updates? This analysis uses the histories of the [count scaling experiment](split-ffn-scaling-20261226.md). The comparison was specified after viewing the original 45 training histories and some refinement results, before training the three additional widths. It is exploratory and requires no new GPU run. Score the original forecasts first.

## Matched checkpoints

Use the four budgets available at every width, with $A=mD$ per FFN projection and $m$ in 56, 90, 112, 160. Widths are 256, 512, 768, 1,024, 1,536 and 2,048. Compare the same 72 CST fits to their 18 Dense controls. For each width and seed, subtract Dense validation cross-entropy at the same update. The non-FFN initialization and sample order are paired. The [learning rates and movement penalties](split-ffn-fast-20261226.md) stay fixed within a fit and vary across the grid. No repeated run counts as an additional seed.

The validation prefix of 131,072 predicted bytes was measured at updates 1,920, 3,840, 5,760 and 7,680. A cell is within the margin if the mean paired gap over seeds 846007–846009 is at most +0.02 nat per predicted byte. Compare all four observations on this same prefix. At the final update, also require the mean gap on the separate 1,015,808-byte tail to be within the margin for the original two-slice decision. The earlier observations do not have a tail score.

Report the pass sequence, the number of switches, the final prefix gap minus its first and previous values, and the number of individual seeds within the margin. At each observation, use the [same open lower and closed upper Atom brackets](split-ffn-scaling-20261226.md) on this common grid and repeat after omitting each seed. A change of status only locates two observations with different decisions. Training may cross the margin multiple times in between. The conditional exponents describe compatibility with these discrete decisions. They do not predict longer training. The test split is unused.

## Status

The [registered analysis](../src/cst_research/studies/split-ffn-horizon-20261227.json) awaits the original forecast scores. Run `python -S -m scripts.split_ffn_horizon` with `PYTHONPATH=.:src` after the parent study is complete.
