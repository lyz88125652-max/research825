# マルチラベル実験 簡単マニュアル

## 1 実行手順とファイルの役割

準備済みのPython環境で、研究フォルダへ移動します。

```bash
cd /Users/liuyizhen/myproject/research825
```

### ① データと分割を確認する

```bash
python run_nested.py --config config.yaml --run-id 20261201 --stage prepare
```

入力を確認し、分割を保存します。まだ学習しません。

### ② 学習と評価を実行する

```bash
python run_nested.py --config config.yaml --run-id 20261201
```

9モデルの学習、Voting・Stacking、全10foldの評価、成績表と図の出力まで行います。

### ③ 補助分析をする場合だけ実行する

```bash
python run_diagnostics.py --run-dir results_multi_label/20261201
```

②が終わってから、長さ・取得元の補助分析を行います。

### ファイルの役割

| ファイル | 役割 |
|---|---|
| run_nested.py | メインファイル。9モデルの学習・評価・結果出力をまとめて行う |
| run_diagnostics.py | 補助分析用。長さだけの予測と、取得元別の成績を調べる |
| ESM-2.py | 配列を特徴量へ変換する。現在は抽出済みなので実行不要 |
| config.yaml / configs/model_params.yaml | 実験条件と各モデルの設定。実行するファイルではない |
| multi_label_pipeline/ | メインから自動で呼ばれる処理。個別に実行しなくてよい |

20261201は実験の保存名です。中断したら同じ条件・同じ名前で②を再実行します。

## 2 出力ファイルとその意味

②の出力先は `results_multi_label/20261201/`。最初に `summary/summary.xlsx` を開きます。

| 出力 | 意味 |
|---|---|
| summary/summary.xlsx | 最初に開く成績表。単独・Voting・Stackingの結果を確認する |
| summary/mean_sd.csv<br>summary/paired_summary.csv | 評価指標の平均・ばらつき／方式間の成績差 |
| summary/*.png | モデルの成績比較、ROC・PR曲線などの図 |
| outer_01/metrics.csv | 外側fold 1で評価した各モデル・方式の成績 |
| outer_01/ranking.csv<br>outer_01/selection.json | 組み合わせ候補の順位／選ばれたモデルの構成 |
| outer_01/inner_oof.npz | モデルの選択に使った、内側検証の予測確率 |
| outer_01/outer_predictions.npz | 外側検証の各配列の正解ラベル・予測確率・予測ラベル |
| outer_01/refit/<br>outer_01/meta/ | 再学習した9モデルと前処理／StackingのLRと係数 |
| dataset.csv | 統合後に採用した配列と、抗酸化・抗菌・毒性のラベル |
| splits/outer.csv | 各配列を、どの外側foldで検証するかの記録 |
| progress.json | どの外側foldまで完了したかの記録 |

outer_01は外側fold 1の結果です。outer_02〜outer_10にも同じ形式で保存されます。summaryは全10fold完了後の集計です。

③の出力先は `analyses_multi_label/20261201/length_and_sources/` です。

| 出力 | 意味 |
|---|---|
| length_distribution.csv / .png | 配列の長さの集計と図 |
| length_only/ | 長さだけで予測した場合の成績とモデル |
| source_groups/ | 取得元別の成績 |
