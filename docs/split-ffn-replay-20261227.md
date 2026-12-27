# Repeating the retained-grid FFN panel from initialization

English (canonical) | [日本語](split-ffn-replay-20261227.ja.md)

The previous JupyterHub session stopped before the planned endpoint and geometry diagnostics. Its local checkpoint directory was unavailable on the replacement server. All 45 sets of [original metrics](split-ffn-fast-20261226.md) and their metadata were already verified locally. The new fits restore access to trained weights for separate diagnostics and measure how much the results vary on a second execution.

## What stays fixed

The second execution runs the exact original launch archive `fd5fe0a52ecfdb1439b1003450321709ee781beabd83e073cc2fbb5efc057b1f` with its internal `fg26` identifiers in a separate folder. The runtime, initial seeds, minibatch order, 7,680 updates, data, FFN locations, Atom initialization and learning rates remain fixed. Use the same RTX 6000 Ada model with FP32 GEMMs. The [first report](split-ffn-fast-20261226.md) defines the training criterion and the data split. Only verified replay rows receive new identifiers `fr27-000` through `fr27-044`.

## What the repeat can establish

Require matching initial parameter and example-order hashes per run. Compare all four recorded validation losses and the second validation slice, Dense-relative changes by seed and width, and the paired timing ratios. Preserve any differences, including any changes to the +0.02 nat per predicted byte decision. The original measurements remain the input for scaling forecasts. Repeating the same 3 seeds adds no independent seeds. Endpoint and geometry analysis of replay weights must use their own checkpoint and result hashes.

## Status

Protocol recorded before replay.
