# 新しいmulti-label実験

2026年11月27日の新実験計画に対応します。全データをOuter 10-foldに分け、各開発部分でInner 5-foldを行います。固定の追加ホールドアウトや、外側結果を使った最終構成の選び直しはありません。

## 実行方法

プロジェクト直下で実行します。Python 3.10以上を使用してください。

```bash
python -m pip install -r requirements_multi_label.txt
```

macOSでLightGBMやXGBoostの読み込み時に `libomp.dylib` が見つからない場合は、OpenMPランタイムを用意してください。通常は `brew install libomp` で対応できます。

まず入力の整合性を確認し、分割だけを保存します。学習は行いません。

```bash
python run_nested.py --config config.yaml --run-id 20261127 --stage prepare
```

外側fold 1で、一連の学習・候補選択・メタ学習・外側評価を実行します。

```bash
python run_nested.py --config config.yaml --run-id 20261127 --outer-folds 1
```

同じrun-idで全10foldへ進めます。完了済みのfitはハッシュを照合して再利用します。

```bash
python run_nested.py --config config.yaml --run-id 20261127
```

最初から全10foldを実行する場合は、上の最後のコマンドだけでも構いません。既定は9モデル、Outer 10-fold、Inner 5-foldです。モデルのベース学習呼び出しは計540回です。CNN・MLPのエポック選択や活性別二値分類器の内部処理は、この回数に含めません。

全10foldが完了した場合だけ `summary/` を作成します。完了後の集計の再生成は次のコマンドです。

```bash
python run_nested.py --config config.yaml --run-id 20261127 --stage report
```

設定・コード・入力・特徴量・分割が変わった場合は、同じrunを再開せず、新しいrun-idにしてください。別PCへ移して本番を開始するときも、その実行環境で新しいrun-idを作成してください。

## 三つの比較方式

各外側foldの開発データから、内側OOF確率を新しく作成します。

1. 全511通りの確率平均を保存する。
2. Aは単独9候補の最良モデル、Bは複数502候補の最良構成を選ぶ。
3. CはBと同じ構成を固定し、活性ごとにLRを1本、計3本学習する。
4. 開発データ全体で9モデルを各1回再学習し、同じ外側確率をA・B・Cで共有する。
5. 外側ではLRを更新せず、三つの方式と単独9モデルを評価する。

候補選択は、全内側OOFのMacro F1降順、Macro AP降順、モデル数の少なさ、固定モデルID順です。丸め前の数値を使います。総合1位が単独モデルであっても、Bは2モデル以上に限定し、その事実を `selection.json` に保存します。

各活性の確率を平均してから0.5で二値化します。三つの確率の合計を1にする処理はありません。メタLRへ異なる活性の確率は混ぜません。メタLRの学習に使ったOOF上の成績を、Stackingの評価値として報告する処理もありません。

## 入力データとESM-2

既定では三つの元CSVからラベルを作り直し、完全一致配列を論理和で統合します。

- 抗酸化：`data/antioxidant_peptides.csv`
- 抗菌：`data/naturalAMPs_APD2024a.csv`
- 毒性：`data/poisonous.csv`（見出しなしの先頭配列も含む）

特殊記号・小文字などを含む配列は理由とともに除外します。元データは書き換えません。現在の想定は8,002種類から39件除外し、7,963件です。sample_idは配列のSHA-256から作成し、一意性を検証します。元CSVの行番号も残します。

ラベルを別途作成する場合は `config.yaml` の `data.input_csv` にCSVを指定してください。必須列は `sequence,antioxidant,antimicrobial,toxic`、任意で `sample_id` や取得元などのメタデータを追加できます。重複配列・重複ID・欠損や0/1以外のラベルは受け付けません。

保存済みの `data/multi_label/multi_label_esm2_650M.npz` のXを、配列文字列で照合して再利用します。行番号や旧ラベルyをそのまま流用しません。旧ラベルと異なる件数は監査記録に残します。Xの形状、float32、有限値、配列重複、ESM-2 650M・33層・残基平均のmetadataを検証します。新しい配列が特徴量に存在しない場合は停止します。共通 `ESM-2.py` で別の出力ファイルへ抽出してください。

## コードの分類

| 場所 | 役割 |
|---|---|
| `run_nested.py` | 実行の入口 |
| `config.yaml` | 分割・モデル順・学習設定・閾値・メタLR設定 |
| `multi_label_pipeline/data.py` | 元データの統合、sample_id、特徴量の照合 |
| `multi_label_pipeline/splits.py` | 外側・内側の分割とIDの検証 |
| `multi_label_pipeline/models/` | 9モデル別の実装と共通API |
| `multi_label_pipeline/oof.py` | 内側OOF、fitごとの記録・再開用キャッシュ |
| `multi_label_pipeline/ensemble.py` | 511候補の順位付け、A/Bの選択、活性別LR |
| `multi_label_pipeline/metrics.py` | 指標、NA理由、fold集計、対応差 |
| `multi_label_pipeline/workflow.py` | 外側ループと各段階の保存 |
| `multi_label_pipeline/report.py` | 全10foldの集計、図・Excel・相関・選択頻度 |
| `multi_label_pipeline/storage.py` | 保存、ハッシュ、二重実行防止 |
| `tests_multi_label/` | 合成データによる自動テスト |
| `results_multi_label/` | 新実験の分割と結果 |
| `experiment_logs_multi_label/` | 新実験の実装・検証記録 |

旧実験は現在 `../multi-lable(before)/` にあり、新コードから旧プログラムをimportしていません。共有するのは元CSVとencoding済み特徴量です。

## 学習モデル

| ID | 方式 |
|---|---|
| cnn | ESM特徴量方向のCNN、重み付きBCE、3出力のSigmoid |
| rf | 活性別Random Forest、balanced_subsample |
| lightgbm | 活性別LightGBM、balanced |
| lr | 学習部分だけで標準化、活性別Logistic Regression |
| mlp | 1280→256→64→3、重み付きBCE、Sigmoid |
| chain | 標準化、LRの連鎖、固定順0→1→2、学習部分内の3-fold予測 |
| catboost | MultiLoglossで3活性を学習 |
| xgboost | 活性別XGBoost、学習部分の陰性／陽性比による重み |
| svm | 学習部分だけで標準化、活性別RBF SVM、確率出力 |

CNN・MLPの学習回数は、そのfitの学習部分をさらに約8:2に分けて選びます。外側・内側の評価データを早期終了に使いません。その後、選んだ回数で学習部分全体から新しいモデルを学習します。内部検証のID、学習履歴も保存します。

## 主な保存ファイル

`results_multi_label/<run-id>/` 以下です。

```text
config.yaml / config.json / manifest.json
dataset.csv / excluded_sequences.csv / data_audit.json
splits/outer.csv
outer_01/ ... outer_10/
    inner_splits.csv
    inner_oof.npz
    single_metrics.csv
    ranking.csv
    selection.json
    meta_lr.joblib / meta_coeff.csv / meta_invariance.json
    inner/fold_01/<model>/ ...
    refit/<model>/
    outer_predictions.npz
    metrics.csv / status.json
progress.json
summary/                         全10fold完了後のみ
    fold_metrics.csv / mean_sd.csv
    paired_deltas.csv / paired_summary.csv
    fold_selections.csv / selection_frequency.csv
    comparison_by_fold.csv
    meta_coefficients_all_folds.csv
    outer_oof.npz / outer_oof_metrics.csv
    prediction_and_error_correlations.csv
    summary.xlsx / interpretation.json
    macro_f1_mean_sd.png / paired_macro_f1.png
    single_models_outer_f1.png / selection_frequency.png
    outer_oof_roc.png / outer_oof_pr.png
```

NPZの確率は、保存された `sample_ids`、`model_names`、`label_names`、`method_names` の順に対応します。`inner_oof.npz` は `(n_dev, 9, 3)`、`outer_predictions.npz` のベース確率は `(n_test, 9, 3)`、A/B/C確率は `(n_test, 3, 3)` です。

`metrics.csv` は `method, scope, metric, value, reason` を持つ縦長形式です。全体は `scope=overall`、活性別は活性名です。`mean_sd.csv` は有効fold数も保存します。AUC/APが定義できない場合は空欄と理由を残し、0で埋めません。F1・Precision・Recallの0除算は0とします。

主結果は外側fold平均と標本SD（ddof=1）です。全Outer OOFを結合して再計算した結果は別ファイルに保存します。対応差B−A、C−Bの平均と正負・同点fold数を保存し、誤差指標では低い方がよいことを明記します。foldを独立した10実験とする有意差検定は行いません。

メタLRはjoblibと係数CSVを保存し、保存後に読み直した係数と外側予測後の係数が同じことを検証します。ベースモデル本体は保存せず、予測・学習設定・学習ID・履歴を保存します。評価後の全データによる運用モデル作成は別作業です。

## 中断と再開

完了したfitごとの `fit_status.json` とハッシュを照合します。入力・設定が一致する場合だけ予測キャッシュを再利用します。途中で失敗したfitは、次回同じseedで学習し直します。外側fold全体の完了時にも保存物のハッシュを固定します。破損した完了ファイルは黙って再計算せず停止します。

最初の学習時の依存ライブラリ版は `training_environment.json` に保存し、学習の再開時に一致を確認します。バージョンが変わった環境でキャッシュを混在させません。

`.run.lock` は同じrunへの同時書き込みを防ぐファイルです。強制終了で残った場合は、そのrunの処理が動いていないことを確認してから削除してください。

## 自動テスト

```bash
python -m unittest discover -s tests_multi_label -v
```

一連の外側10×内側5の検証には軽量な合成予測器を使い、540回のfit呼び出し、データ混入防止、B/Cの構成一致、LRの不変性、再開、改変検出を確認します。別テストで実際のモデルAPIを小さな合成データで確認します。合成データのスコアを研究成績として扱いません。
