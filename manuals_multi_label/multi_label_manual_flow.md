# マルチラベル実験 入力から結果までのマニュアル

## 1 順に実行しながら入力と出力を確認する

研究フォルダで次の2行を順に実行します。1行目は準備、2行目は学習から集計まで行います。

```bash
python run_nested.py --config config.yaml --run-id 20261201 --stage prepare
python run_nested.py --config config.yaml --run-id 20261201
```

入力はdata/のantioxidant_peptides.csv・naturalAMPs_APD2024a.csv・poisonous.csvと、data/multi_label/のmulti_label_esm2_650M.npz（multi_label_esm2_650M.metadata.jsonも必要）です。

出力パスは `results_multi_label/20261201/` 以下。表の2〜5は通常実行で自動的に進みます。

| 入力 | 計算と処理 | 出力 | 確認と分析 |
| --- | --- | --- | --- |
| 元CSV 3点＋ESM特徴量＋config.yaml | 1 データの準備<br>同一配列のラベルをORで統合し、特徴量と照合。外側10分割と各開発側の内側5分割を保存する。 | dataset.csv<br>data_audit.json<br>splits/outer.csv<br>outer_01/inner_splits.csv | data_audit.jsonで採用件数・陽性数を確認する。分割CSVで、各配列がどのfoldに入るかを確認する。 |
| 開発側の特徴量・ラベル＋内側の分割 | 2 内側の予測を集める<br>9モデルを内側5-foldで学習し、学習に含めなかった配列の確率を集める。 | outer_01/inner_oof.npz<br>outer_01/single_metrics.csv | 内側OOFは構成選択用の確率。single_metrics.csvで単独モデルの内側成績を確認する。最終性能は5で見る。 |
| inner_oof.npzの確率と開発側の正解ラベル | 3 構成の選択とLR学習<br>Voting確率＝選択モデルの確率の合計÷モデル数。Macro-F1等で候補を順位付け。C用の活性別LRも学習する。 | outer_01/ranking.csv<br>outer_01/selection.json<br>outer_01/meta/ | selection.jsonでA＝最良単独、B＝最良複数の構成を確認。CはBと同じ構成。meta/にLR本体と係数が入る。 |
| 開発側の元の特徴量・ラベル＋外側の特徴量＋選択結果・メタLR | 4 再学習して外側を予測<br>開発全件で9モデルを新規学習・保存・固定。その後、外側を予測する。Aは単独、Bは確率平均、Cは固定LRで統合する。 | outer_01/refit/<br>outer_01/outer_predictions.npz | refit/は学習済みモデル。NPZは各配列の予測確率と0/1予測。確率0.5以上を1とする。 |
| 外側の予測確率・予測ラベルと、外側の正解ラベル | 5 評価して10foldを集計<br>F1・AUC・Sensitivity等を計算する。全10fold完了後、平均・SDと方式間の差をまとめる。 | outer_01/metrics.csv<br>summary/summary.xlsx<br>summary/mean_sd.csv<br>summary/paired_summary.csv<br>summary/内のPNG | summary.xlsxのMean_SDでmethodをA_single/B_voting/C_stacking、scopeをoverallにする。f1_macro等の平均を比較する。Fold_ABCでfold別の差も見る。 |

外側foldごとに2〜4と成績計算を行い、最後に10fold分を集計します。outer_01はfold 1の例です。

## 2 必要な場合だけ補助分析を実行する

全10fold完了後に実行します。

```bash
python run_diagnostics.py --run-dir results_multi_label/20261201
```

| 入力 | 処理 | 出力先 | 分析のしかた |
| --- | --- | --- | --- |
| 主実験のdataset・分割・外側予測 | 長さだけの分類器を同じ分割で評価し、取得元別にも成績を集計する。 | analyses_multi_label/20261201/<br>length_and_sources/ | length_only/の成績を主実験と比較する。source_groups/で取得元ごとの成績の偏りを見る。 |

## 3 ファイルの具体的な機能

data.py等はmulti_label_pipeline/以下にあり、自動で呼び出されます。

| ファイル | 具体的な機能 |
| --- | --- |
| run_nested.py | 主実験の入口。prepareで1、通常実行で1〜5を順に進める。 |
| run_diagnostics.py | 主実験後の長さ・取得元別の補助分析を実行する。 |
| ESM-2.py | 配列を1280次元の特徴量に変換する。今回は抽出済みなので実行不要。 |
| config.yaml / configs/model_params.yaml | 入力先、分割、モデル順、閾値、各モデルの学習条件を指定する設定ファイル。 |
| data.py / splits.py | ラベルの統合、特徴量との照合／学習・検証用IDの分割。 |
| oof.py | 内側OOFを作成し、開発全件での再学習も行う。 |
| ensemble.py | 候補の確率平均・順位付け・構成選択と、活性別メタLRの学習・予測。 |
| models/ / model_io.py | 各モデルの学習・確率出力／モデルと前処理の保存・再読込。 |
| workflow.py | OOF、選択、再学習、全モデルの固定、外側予測・評価の順序を制御。 |
| metrics.py / report.py | 評価指標の計算／全10foldの表・Excel・図の作成。 |

F1・AUC・Sensitivityは高い方、Brier・Log Lossは低い方がよい。方式間の差はpaired_summary.csvで確認します。
