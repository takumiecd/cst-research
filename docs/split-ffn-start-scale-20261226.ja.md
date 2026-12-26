# 小さいモデルから FFN の初期振幅を見積もる

[English](split-ffn-start-scale-20261226.md) | 日本語

## 初期振幅を別の幅に移す

出力幅 b、Atom 数 A の balanced 初期配置では振幅の絶対値は a = √(b/(3A))。異なる幅で a を揃えると A = b/(3a²) となる。拡張率が一定なら線形の増加を仮定することになる。探索の開始点は決まるが、スケーリング指数は測れない。

[幅別の測定表](split-width-ada-20261226-grid.csv)を再集計した。seed 846007、7,680 更新、λ = 1、学習率 0.001 × min(1, 256/D)。D = 128 の FFN で 2D、4D、7D、12D、20D、32D のうち両検証区間とも損失が最小だったのは 32D。初期振幅の絶対値は上り 0.20412、下り 0.10206 だった。4 つの幅で両方の値を CPU で確認した。同じ振幅を使うと全幅で 32D になる。

| D | 先頭の差 | 別区間の差 | 6 条件中の順位、先頭 / 別区間 |
|---|---:|---:|---:|
| 128 | +0.12534 | +0.11819 | 1 / 1 |
| 256 | +0.12681 | +0.11723 | 1 / 1 |
| 512 | +0.09889 | +0.09846 | 1 / 1 |
| 1024 | +0.09899 | +0.09332 | 3 / 1 |

差が正なら Dense より交差エントロピーが高い。単位は 1 バイトあたり nat。単一 seed の事後比較であり、32D は探索の上端だった。ここでの FFN はどれも +0.02 に届いていない。別の[調整後の実験](split-ffn-count-20261226.ja.md)では、D = 256 でこちらも上端の 56D が平均の差 +0.03167 / +0.03059 で最良だった。ただし Atom 学習率と正則化の強さが異なる。

## 振幅を上下で揃える候補

同じ幅別の研究の D = 128 で、Q/K と V/O はどちらも 7D で両区間の差が +0.02 以内に収まった。出力 1 個あたりの Atom 数が 7 なら a = 1/√21 である。この値を FFN の両射影に使えば上り 28D・下り 7D になる。これは別の射影から立てた仮説で、上の FFN の実測とは区別する。

D = 256 で、[32D / 4D の検査](split-ffn-amplitude-20261226.ja.md)と同じ seed 846010–846012、同じ訓練用 8 バッチを使い、28D / 7D を[測定した](./split-ffn-start-scale-20261226-initial.csv)。パラメータは動かしていない。Atom 学習率 0.016、λ = 1/64 のとき、初回の更新係数が半分以上残る位置座標の割合と、残差に加える出力の RMS を示す。どちらの非対称配分も学習後の成績は未測定。

| 上り / 下り | 振幅の絶対値 | 上り | 下り | RMS |
|---|---|---:|---:|---:|
| 28D / 7D | 0.2182 / 0.2182 | 89.96% | 95.06% | 0.1981 |
| 32D / 4D | 0.2041 / 0.2887 | 90.91% | 93.48% | 0.1979 |

## 最終チェックポイントで分かること

count26 の [CST 30 試行](./split-ffn-start-scale-20261226-centers.csv)を CPU で読み、ハッシュを検証した。位相を反映した計量の対角成分と、保存したバイアス補正後の二次モーメントを使った。分子と分母の履歴を固定し、ペナルティ項を除いた場合の半分以上の係数が残る中心位置を調べた。2 つの中心位置が両方とも条件を満たす Atom と、少なくとも片方が満たす Atom を別々に数えた。各個数は 3 ブロック・3 seed にわたる 1 行列あたりの平均を整数に丸めた。fixed は 0.016、1/64。rate は Atom 学習率だけを 0.004 に変更。penalty は λ だけを 1/16 に変更した。

| 倍率 | 設定 | 両方・上り | 両方・下り | 片方以上・上り | 片方以上・下り | CE 差、先頭 / 別区間 |
|---|---|---:|---:|---:|---:|---:|
| 7D | fixed | 438 | 684 | 984 | 1,137 | +0.08016 / +0.08033 |
| 14D | fixed | 685 | 1,014 | 1,714 | 1,899 | +0.06641 / +0.06615 |
| 14D | rate | 3,584 | 3,584 | 3,584 | 3,584 | +0.08198 / +0.08198 |
| 14D | penalty | 186 | 456 | 619 | 1,041 | +0.07577 / +0.07400 |
| 28D | fixed | 1,112 | 1,499 | 2,877 | 3,057 | +0.05253 / +0.05368 |
| 28D | rate | 7,168 | 7,168 | 7,168 | 7,168 | +0.06558 / +0.06211 |
| 28D | penalty | 441 | 869 | 1,291 | 1,931 | +0.05904 / +0.05854 |
| 56D | fixed | 2,043 | 2,023 | 5,094 | 4,577 | +0.03167 / +0.03059 |
| 56D | rate | 14,336 | 14,334 | 14,336 | 14,336 | +0.04663 / +0.04625 |
| 56D | penalty | 1,030 | 1,609 | 2,740 | 3,559 | +0.03784 / +0.03594 |

14D、28D、56D の 9 組全てで、学習率を下げると両方の数え方で個数が増えたが、全 9 組で両区間の CE が悪化した。相対的な更新係数が上がっても実際の歩幅は小さくなりうる。この個数では役に立った Atom や最良の学習率を特定できない。新しい学習やテストデータの利用は行っていない。

## 再現方法

[登録情報](../src/cst_research/studies/split-ffn-start-scale-20261226.json)に対応するランタイムを Python の検索パスに設定し、元の訓練バイト列とチェックポイントを使う。前半と後半の検査は独立して実行できる。後半では count26 のチェックポイントの場所を指定する。

```bash
python - <<'PY'
import csv, json, pathlib, subprocess, sys
import numpy as np
import torch
from scripts import split_ffn_amplitude as probe
torch.set_num_threads(1)
train = pathlib.Path('data/train.npy')
spec = json.loads((probe.width.REPO / probe.width.ORIGINAL).read_text())
assert probe.count.sha(train) == spec["protocol"]["sha256"]["train"]
tokens = torch.from_numpy(np.load(train, allow_pickle=False))
for seed in probe.FRESH:
    print(list(probe.measure("equal7", 28, 7, seed, tokens)))
with open("docs/split-ffn-start-scale-20261226-centers.csv") as f:
    hashes = {r["trial"]: r["checkpoint"] for r in csv.DictReader(f)}
subprocess.run([sys.executable, "-m", "scripts.split_ffn_centers",
                "evidence/count26/runs", "7680", json.dumps(hashes)], check=True)
PY
PYTHONPATH=src python -S -m unittest tests.test_split_ffn_centers -v
```
