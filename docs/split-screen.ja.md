# Split Fourier の比較実験

[English](split-screen.md)

同じサンプル数でモデル全体を学習する探索用の計画です。実行時間の一致、必要最小 Atom 数、最適なオプティマイザーは未確定です。

## 準備

Python 3.11 以上、PyTorch 2.6 以上、NumPy と別に用意した torchcst を使います。信頼できる CIFAR-10 Python バッチと WikiText-103 raw v1 のキャッシュ済み Arrow ディレクトリから PyArrow でデータを生成します。学習先へは生成した data ディレクトリだけをデータとして転送します。テストデータは読みません。研究リポジトリのルートで以下を実行します。

```bash
export PYTHONPATH="src:$TORCHCST_ROOT/src"
python -m scripts.prepare_split_data "$WIKI_ARROW" "$CIFAR_BATCHES" data
python -m scripts.test_split_screen
python -m scripts.run_split pilot wiki
scripts/split_panel.sh smoke wiki cpu evidence/local
scripts/split_panel.sh smoke cifar cpu evidence/local
```

登録したコミットは Linear の初期参照版です。CUDA Conv2d には今後のカーネル統合版が必要です。GPU 比較前に最終版のコミットを記録し、対応する CUDA の参照値比較を行い、新しい保存先を用意します。固定セレクターで FP32 exact auto を指定し、未対応時は停止します。割り当て済みの計算機で各段階を個別に実行します。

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

## 条件

- WikiText は学習用先頭16 MiB と1バイト、検証用先頭131,072予測。1更新は長さ64バイトの24窓。因果デコーダー3ブロック、幅128、ヘッド次元32、4倍幅の GELU FFN。Dense、Q/K/V/O/up/down 各単独、QK、VO、Attention、FFN、6射影すべてを比較。各射影は 7D Atom。
- CIFAR は学習用の0〜44,999行を復元抽出し、45,000〜49,999行を検証に使用。バッチ128、データ拡張なし。幅32/64/128、各段3ブロックの ResNet。残差枝の3×3畳み込みを各段単独または全段で patch 方式に置換。Atom 数は入出力チャネル数の小さい方の21倍。入口、短絡枝、分類器は Dense。
- Adam と CSTAdam の学習率は0.001、移動正則化は1、一次モーメントのみ輸送。同じシードでは共通パラメータの初期値とデータ順を一致させ、CST 層ごとにシードを固定。置換箇所は各方式標準の初期化。最終検証 CE（nat）と精度を比較。最初の10更新を除き、抽出・順伝播・逆伝播・更新を計時。アロケータのピークには検証を含む。FP32 eager のみ。
- smoke は2更新と小規模検証。pilot はシード846007で言語7,680更新、画像3,500更新。confirm は同じシードを含む846007〜846009で言語30,720更新、画像17,500更新。既知の検証区間を使う長期間の比較であり、独立検証は別途必要。
- scale は1シード、7,680更新、深さ固定、幅128/256/512/1024。QK、VO、FFN で各射影の Atom 数を D の2/4/7/12/20/32倍とし、同じ幅の Dense と比較。CE 差の許容値は0.01/0.02/0.05。非単調や探索範囲外を明示し、指数の推定前に独立シードで境界を絞ります。DST 対照はこの計画に含みません。
