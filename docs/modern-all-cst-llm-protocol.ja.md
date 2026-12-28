# 現代的全層 CST Transformer スケーリング階段（2B / 4B / 8B）検証プロトコル

[English](modern-all-cst-llm-protocol.md) | 日本語

本資料は、Attention（$Q,K,V,O$）と SwiGLU FFN（`gate/up/down`）の全射影を CST 化した現代的サブワード言語モデルをゼロから学習し、必要なバックボーン学習パラメータ数が幅の二乗 $O(D^2)$ ではなく線形 $O(D)$ でスケールすることを実証するための構造・ランナー・実験手順を定義する。

## 動機とアーキテクチャ

これまでの監査済み研究（`fg26`, `fj26`, `fw26`, `px26`, `tf26`, `tp26`）は、3層 WikiText-103 バイト復号器の FFN において固定 `112D` 規則が $D=2048$ まで転用できることを実証した。現代的 LLM 規模で $O(D)$ 対 $O(D^2)$ を検証するため、`scripts/modern_cst_llm.py` は Llama/Qwen 系のデコーダ型 Transformer を実装する。

- **現代的構成要素**：回転位置埋め込み（`RoPE`, $\theta=500{,}000$）、前正規化 `RMSNorm`、ヘッド別 `QK-Norm`、`GQA`（causal SDPA）、バイアスなし `SwiGLU`（`GELU` 比較切替可）、共有 GPT-2 BPE 埋め込み（`vocab = 50,304`、64の倍数）。
- **全層 CST 化**：全ブロック内の全線形射影（$Q, K, V, O, \text{gate}, \text{up}, \text{down}$）に `torchcst.CSTLinear`（`split_fourier`、Blackwell/Ada `nufft_weight_packed` `noretain` 経路、`--kernel-plan packed_bf16` または `packed_fp8`）を適用する。
- **固定・幅不変 Atom 学習率則**：Atom 数を幅に線形（`qk_mult = vo_mult = 28`, `ffn_mult = 112`）とし、`split-ffn-transfer-20261226` の固定二点校正則を再調整なしで適用する。
  - FFN（$m=112$）：$\eta_{\rm Atom}=0.0079084$、$\lambda = K(D,112)/\eta_{\rm Atom} \propto D^{-1/2}$。
  - Attention（$m=28$）：$\eta_{\rm Atom}=0.0235450$、$\lambda = K(D,28)/\eta_{\rm Atom} \propto D^{-1/2}$。
  - 非 CST 変数（埋め込み・LM ヘッド・RMSNorm・Dense 比較群の行列）には `AdamW`（線形ウォームアップ＋コサイン減衰）を用いる。
  - 残差出力射影（$O$, `down`）は深さに応じた初期振幅スケーリング（$1/\sqrt{2L}$）を適用する。

## モデル階段プリセット（`scripts/modern_cst_llm.py`）

| プリセット | $D$ | $d_{\rm ff}$ | $L$ | ヘッド ($H / H_{\rm kv}$) | Dense バックボーン | All-CST (`d`) | 圧縮比 (`d`) | All-CST (`d_kv`) | 圧縮比 (`d_kv`) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `pilot512` | 512 | 1,536 | 8 | 8 / 8 | `27.3M` | `9.2M` | `2.97×` | `9.2M` | `2.97×` |
| `pilot1024` | 1,024 | 3,072 | 12 | 16 / 8 | `151.0M` | `27.5M` | `5.49×` | `25.8M` | `5.85×` |
| `ladder2b` | 2,048 | 6,144 | 28 | 16 / 8 | `1.41B` | `128.5M` | **`10.97×`** | `120.4M` | **`11.70×`** |
| `ladder4b` | 3,072 | 8,192 | 32 | 24 / 8 | `3.22B` | `220.2M` | **`14.63×`** | `201.9M` | **`15.96×`** |
| `flagship8b` | 4,096 | 12,288 | 32 | 32 / 8 | `6.17B` | `293.6M` | **`21.03×`** | `266.1M` | **`23.20×`** |

共有 GPT-2 埋め込み（`50,304 × D`）は両比較群に共通で `103.0M`（`ladder2b`）、`154.5M`（`ladder4b`）、`206.0M`（`flagship8b`）を加算する。

## 段階的実行計画

1. **データ前処理（`scripts/prepare_fineweb_edu.py`）**：
   - `HuggingFaceFW/fineweb-edu`（`sample-10BT`）を `tiktoken` `gpt2` で `uint16` 化し、文書単位で完全に分離した `val_000000.bin`（`10M` トークン）と `train_*.bin`（1シャード `100M` トークン）および SHA256 付き `manifest.json` を生成する。
   - 全比較群が完全に同一のトークン列（`ShardStream`）と検証窓を使用する。
2. **第1段階 — パイロット（`pilot512`・`pilot1024`、`100M–300M` トークン）**：
   - `dense`（BF16）対 `all`（`noretain` BF16-IO）対 `all`（`noretain` FP8 `E4M3`）、および `SwiGLU` 対 `GELU`、`kv_atom_rule=d` 対 `d_kv` を比較。
   - 拡大前ゲート：FP8 スペクトル行列積が BF16-IO と同等の検証損失に収束し、RoPE + QK-Norm + SwiGLU 下で Atom 振幅・勾配が安定動作することを確認する。
3. **第2段階 — $O(D)$ 対 $O(D^2)$ スケーリング階段（`ladder2b`, `ladder4b`, `flagship8b`）**：
   - アイドル状態の RTX PRO 6000（`96 GB`, `SM120a`）上で同一トークン予算の `dense` 対 `all`（FP8 `noretain`・FP32 `CSTAdam`）を学習し、バックボーン変数数対検証損失で線形則 $O(D)$ を実証する。
4. **第3段階 — 本命 8B フルスクラッチ継続学習**：
   - `flagship8b` のチェックポイント（`tests/test_modern_cst_llm.py` でビット一致再開を確認済み）から長期学習を継続し、公開重みおよび `cst-paper` v1.0 へ反映する。

## 再現・テスト手順

```bash
# 標準ライブラリのみのリポジトリ CI（PyTorch 不要）
python -m unittest discover -s tests
python -m cst_research validate --json

# ランナー・チェックポイント再開 CPU テスト（torch + torchcst 必須）
PYTHONPATH="$PWD:$TORCHCST_ROOT/src" python -m unittest tests/test_modern_cst_llm.py -v
```
