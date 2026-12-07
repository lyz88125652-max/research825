# マルチラベル実験 実行手順

2026年12月7日版。現在のコードとconfig.yamlに合わせた手順です。ESM-2.pyによる特徴量抽出は完了しているため、作成済みファイルを使って進めます。

まず、Pythonの実行環境を有効にして、ターミナルで研究フォルダへ移動します。必要なライブラリをまだ入れていない場合だけ、続けてインストールします。

```bash
cd /Users/liuyizhen/myproject/research825
python -m pip install -r requirements_multi_label.txt
```

以下では実験名を20261207とします。出力先はresults_multi_label/20261207/です。別の条件で実験するときは、別の実験名に変えてください。

## 1. データを整理し、分割を保存する

学習を始める前に、次のコマンドで入力データと分割を確認します。

```bash
python run_nested.py --config config.yaml \
  --run-id 20261207 --stage prepare
```

**読み込み：**config.yamlとconfigs/model_params.yamlから、入力先・分割数・モデルの設定を読み込みます。元データとしてdata/内のantioxidant_peptides.csv、naturalAMPs_APD2024a.csv、poisonous.csvを読み込みます。

**データの整理：**同じペプチド配列を1件にまとめ、抗酸化・抗菌・毒性の順で0/1ラベルを作ります。複数の元データにある配列は、対応するラベルをすべて1にします。0には未登録・未知の活性も含みます。

data/multi_label/multi_label_esm2_650M.npzと同名の.metadata.jsonを読み、配列を照合して特徴量Xを取り出します。NPZ内の旧ラベルyは使わず、上記CSVから作ったラベルを使います。

**分割：**ラベルの比率をできるだけ保ちながら全データを10分割し、各回は約90％を開発用、約10％を外側検証用とします。さらに各回の開発データだけを5分割します。検証用の10％を交代させるため、別に固定の10％を残す方式ではありません。

**出力と確認：**出力先にdataset.csv（使用データ）、excluded_sequences.csv（除外配列と理由）、data_audit.json（集計）、splits/outer.csv（外側分割）、outer_01～outer_10のinner_splits.csv（内側分割）を保存します。splits/split_counts.csvで各分割の件数とラベル数を確認できます。この段階では学習しません。

## 2. 学習から外側検証まで実行する

手順1の分割を使って学習するため、同じ実験名で次を実行します。この1コマンドで、以下の処理が順番に自動実行されます。

```bash
python run_nested.py --config config.yaml \
  --run-id 20261207
```

**読み込み：**手順1と同じ元CSV・ESM特徴量・設定ファイルを再び読み、保存した分割と照合します。dataset.csvは確認用の記録であり、次の学習入力として直接読み込むファイルではありません。

**① 内側CV：**開発データの内側5分割で9モデルを学習します。各ペプチドについて、そのペプチドを学習に使わなかったモデルの予測確率を集めます。これがOOF予測で、outer_01/inner_oof.npzなどに保存されます。

**② 比較する方法を決める：**内側OOFだけで、9モデルの全511通りの組み合わせを確率平均し、Macro-F1で順位を付けます。Aは最良の単独モデル、Bは2モデル以上で最良の平均です。CはBと同じモデルを使い、活性ごとにLRを学習して確率を統合します。順位はranking.csv、採用構成はselection.json、CのLRはmeta/に保存します。

**③ 外側検証：**9モデルを開発データ全体で学習し直し、前処理と一緒にrefit/へ保存します。構成・モデル・閾値を固定してから、保存モデルを読み直し、外側の約10％を予測します。外側データで追加学習はしません。確率0.5以上を1とし、outer_predictions.npzに正解・確率・予測ラベル、metrics.csvに評価値を保存します。

**④ 全体を集計：**①～③を外側10回分繰り返します。全ペプチドが1回ずつ外側検証の対象となり、最後にsummary/へ集計表と図が自動出力されます。途中経過はprogress.jsonで確認できます。

## 3. 集計結果を開いて比較する

学習が10回とも完了したら、新しいコマンドは不要です。次のExcelを開きます。

```bash
results_multi_label/20261207/summary/summary.xlsx
```

Fold_ABCシートでは各回のA・B・Cの構成とMacro-F1を確認します。Mean_SDシートではscope＝overall、metric＝f1_macroに絞り、A_single・B_voting・C_stackingのmean（平均）とsd（ばらつき）を比較します。

AUCはroc_auc_macro、感度はrecall_macro、特異度はspecificity_macroを同じシートで確認します。主な比較値は10回の平均とSDです。Pooled_OOFは全外側予測をまとめた別の集計なので、平均値と区別して読みます。

## 4. 必要なら、長さと取得元の影響を調べる

主実験が10回とも完了した後、補助分析を行う場合は次を実行します。

```bash
python run_diagnostics.py \
  --run-dir results_multi_label/20261207
```

**読み込み：**保存済みの実験設定・分割・summary/outer_oof.npzと、元CSV・ESM特徴量を読み込みます。元の入力が変わっていないことも確認します。

**処理：**配列長の分布を集計し、長さだけを入力するLRを同じ外側分割で学習・評価します。また、主実験の外側予測を元データの取得元別に分けて評価します。

**出力と確認：**analyses_multi_label/20261207/length_and_sources/に保存します。length_distribution.pngで長さの偏り、length_only/mean_sd.csvで長さだけの性能、source_groups/mean_sd.csvで取得元別の性能を確認します。主実験との差を見るための補助結果です。

## コマンドとプログラムの役割

手で実行するのは上のコマンドです。下表の内部プログラムは自動で呼び出されます。内部プログラムの保存先はmulti_label_pipeline/です。

| コマンド・プログラム | 役割 |
| --- | --- |
| run_nested.py --stage prepare | 手順1。データを整理し、学習せずに分割を保存する。 |
| run_nested.py（stage指定なし） | 手順2。内側CV、構成選択、再学習、外側検証、集計を実行する。 |
| run_diagnostics.py | 手順4。長さのみの分類器と取得元別の補助分析を行う。 |
| config.yaml<br>configs/model_params.yaml | 入力先、分割数、閾値、各モデルの設定を指定する。 |
| data.py / splits.py | 元データと特徴量を配列で対応させ、外側・内側の分割を作る。 |
| oof.py / models/ | 9モデルの学習、内側OOF予測、開発データ全体での再学習を行う。 |
| ensemble.py | 組み合わせの順位付け、確率平均、活性別のメタLRを扱う。 |
| workflow.py / model_io.py | 実験の順序、モデルの保存・固定・再読込を管理する。 |
| metrics.py / report.py | 評価指標を計算し、10回分をExcel・CSV・図へ集計する。 |

## 入力・出力ファイルの役割

data/は研究フォルダ直下の入力です。それ以外はresults_multi_label/20261207/からの相対パスです。outer_01は1回目で、outer_02～outer_10も同じ構造です。

| ファイル・フォルダ | 中身と確認すること |
| --- | --- |
| data/antioxidant_peptides.csv<br>data/naturalAMPs_APD2024a.csv<br>data/poisonous.csv | 抗酸化・抗菌・毒性の元データ。配列を統合して、3つの活性ラベルを作る。 |
| data/multi_label/内の<br>multi_label_esm2_650M.npz<br>同名の.metadata.json | 保存済みESM特徴量Xと抽出条件。配列を照合して、モデルの入力に使う。 |
| dataset.csv<br>excluded_sequences.csv<br>data_audit.json | 使用データ、除外配列と理由、件数・ラベル集計。データ整理の結果を確認する。 |
| splits/outer.csv<br>outer_01/inner_splits.csv<br>splits/split_counts.csv | 検証foldの割り当てと各分割の件数・ラベル数。どの配列をいつ検証するか確認する。 |
| outer_01/inner_oof.npz | 開発データの内側OOF予測確率。構成選択とCのメタLRの入力になる。 |
| outer_01/ranking.csv<br>outer_01/selection.json | 内側OOFでの全組み合わせの順位と、A・B・Cの採用構成。外側結果による再選択は行わない。 |
| outer_01/refit/<br>outer_01/meta/ | 開発データ全体で学習した9モデル・前処理と、CのメタLR。外側予測に使う保存モデル。 |
| outer_01/outer_predictions.npz<br>outer_01/metrics.csv | 外側検証のID・正解・確率・予測ラベルと評価値。配列単位の予測と各回の性能を確認する。 |
| summary/summary.xlsx | 最初に開く集計表。A・B・Cの構成、各回の値、平均・SD、対応差を見る。 |
| summary/mean_sd.csv<br>summary/paired_summary.csv | 10回の平均・SDと、B−A・C−Bの差。性能の平均と、改善の一貫性を確認する。 |
| summary/outer_oof.npz<br>summary/outer_oof_metrics.csv | 全ペプチドの外側予測と、その全体集計。10回の平均とは別に確認する。 |

同じ条件で途中から再実行するときは、手順2を同じ実験名で実行します。完了済みの結果は整合性確認後に再利用されます。入力データ・設定・コードを変えるときは、新しい実験名を使います。
