# Planned FFN diagnostics on the original retained-grid checkpoints

English (canonical) | [日本語](split-ffn-fast-endpoint-20261226.ja.md)

The diagnostic run was stopped before execution. The server session that held the original checkpoint files ended, and the files were unavailable on the replacement server. This affects the endpoint intervention (`ef26`) and the CPU geometry probe (`gd26`). No measurements were obtained for these two designs.

The [original 45 training records](split-ffn-fast-20261226.md), histories, launch bundle and checkpoint hashes were verified before the interruption. They remain the inputs for the scaling study. The diagnostic runners check the full checkpoint digests. Replaying the seeds does not reconstruct the original file identity.

The [separate replay](split-ffn-replay-20261227.md) has its own identifiers. Any diagnostics using those new checkpoints must bind their actual measurements and checkpoint hashes independently.
