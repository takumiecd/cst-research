# Predicting the FFN Atom budget at new widths

English (canonical) | [日本語](split-ffn-scaling-20261226.ja.md)

## Design

This secondary analysis of [retained-grid FFN training](split-ffn-fast-20261226.md) was specified after seeing some results at the calibration widths. The three evaluation widths had yet to start. The [registration](../src/cst_research/studies/split-ffn-scaling-20261226.json) pins the method. The primary validation of 112D in the wide study is separate.

Each FFN projection uses $A=mD$ Atoms in a three-block byte decoder with intermediate width $4D$. All six projections use the same count. Each training run takes 7,680 steps with the same rate rule as in the parent. Increasing $m$ also changes the Atom learning rate and movement penalty. The estimand is performance under this joint rule. Each gap is the validation cross entropy of CST minus that of the full Dense model with the same seed, width, non-FFN initialization and batch order. The two slices contain 131,072 and 1,015,808 nonoverlapping predictions. Define

$$
g(D,m) = \max_{s\in\{\mathrm{prefix},\mathrm{tail}\}}
\frac{1}{3}\sum_{i=1}^{3}\left(L^{\rm CST}_{s,i}-L^{\rm Dense}_{s,i}\right).
$$

A cell meets the loss criterion when $g\le 0.02$ nats per predicted byte. The average is taken before the maximum. This can differ from requiring every seed to meet the criterion.

| Role | Widths $D$ | Atoms per width $m$ | Cells |
| --- | --- | --- | --- |
| Calibration | 256, 512, 1024 | 28, 56, 64, 72, 80, 90, 100, 112, 128, 160 | 30 |
| Prediction | 768, 1536, 2048 | 56, 90, 112, 160 | 12 |

## Method

Compare $f(D)=D$, $D\log D$, $D^\alpha$ and $D^2$. Fit a single nonincreasing curve for each family by least squares on the 30 equally weighted cells, with $x=\log(A/f(D))$ shifted by a constant so that $x=\log m$ at $D=512$. Pool ties within $10^{-12}$ with their multiplicities. Use linear interpolation between fitted knots and report a flag for each prediction held at an endpoint outside the measured range.

Choose $\alpha$ on the grid from 0 to 2 in steps of 0.01 by holding out each calibration width in turn and minimizing mean absolute error across the 30 cells. Ties within $10^{-12}$ favor the exponent closest to one, then the smaller value. Refit on all calibration widths and freeze predictions before the wide training. Rank the four rules by mean absolute error over the 12 new cells. Report RMS error, signed bias (forecast minus observed), largest absolute error, clipped cells and false passes and failures. Repeat the entire procedure with each seed omitted in turn. All widths reuse the same batches and validation data. These are predictions for new widths only, with no test-set or independent-seed claim.

## Interpreting a scaling exponent

A predictive exponent describes how these loss curves line up. A separate calculation asks whether any common threshold $A_*(D)=cD^\alpha$ can separate all observed successes and failures under monotonicity. A failure at or above an observed success rules out an exact monotone cutoff for those measurements. Curve alignment also has a stricter diagnostic using the worst vertical correction needed to fit a common nonincreasing response. Report both diagnostics with and without width 128. The threshold calculation includes the 4,096-Atom comparison. Curve alignment and forecast fitting exclude that control. These conditional bounds and leave-one-seed checks are descriptive.

The forecast and evaluation are pending.
