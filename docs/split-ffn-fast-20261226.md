# FFN Atom counts across three decoder widths with a retained NUFFT weight

English (canonical) | [日本語](split-ffn-fast-20261226.ja.md)

## Question and protocol

Will the same number of Atoms per unit width keep the FFN within a specified loss gap to a full Dense model? Job `fg26` restarts all 45 fits from initialization. It uses the [original budget design](split-ffn-budget-20261226.md) with one change to CST execution. The Split Fourier layer now synthesizes a weight using an approximate NUFFT and keeps it for the input gradient. The earlier spectral job stopped after 21 fits. Its overlapping scores are a separate runtime check. They do not increase the number of seeds.

Each decoder has three blocks, model width $D$, head width 32 and FFN width $4D$. Only the six FFN projections use CST. For each of $D=256,512,1024$ and seeds 846007, 846008, 846009, train full Dense, 4,096 Atoms per projection, $28D$, $56D$ and $112D$. With five scalars per Atom and $A=mD$, the FFN parameter fraction is $5m/(4D)$. Total model size includes the remaining Dense layers. The Dense and CST arms share non-FFN initialization and training draws. They have different FFN parameterizations.

Use 7,680 updates with 24 byte sequences of length 64 per batch on WikiText-103 raw v1. Rates stay fixed within each fit. The ordinary rate is $0.001(256/D)$. For Atoms use the [two-point initial displacement model](split-ffn-transfer-20261226.md)

$$
H(m)^2 = 0.7056169864999123m + 0.017175278189466237m^2,
\qquad
\eta = 0.13571109374364215/H(m),
\qquad
\eta\lambda = 0.000125\sqrt{(m/112)(256/D)}.
$$

CSTAdam uses the effective-weight movement penalty and transports only the first moment. Weight decay is zero. Changing $m$ also changes the Atom rate and penalty. This tests the combined recipe. The initial displacement equation by itself supplies no accuracy threshold.

## Decision rule

For each width subtract the same-seed historical Dense cross-entropy from each trained CST result. Average separately on 131,072 prefix targets and 1,015,808 disjoint tail targets. Mark a cell within the margin only when **both** means are at most +0.02 nats per predicted byte. Count how many individual seeds meet both conditions. A rule transfers only if it passes at all three widths. Rerun Dense once per pair of width and seed to check the histories and compare times. No early stopping or choice between checkpoints. Repeated validation use makes this exploratory. The test set is unused.

Training and verification are in progress. The [registration](../src/cst_research/studies/split-ffn-fast-20261226.json) records the complete schedule and source identities.
