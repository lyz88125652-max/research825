# PPTPP マルチラベル実験　実行マニュアル

2026年12月16日版　／　PPCTを除く6視点　／　実験ID 20261216_6views

実行環境は Ubuntu です。作業フォルダは `/home/user/kurata2026/research825ryu/experiment_1216` です。このフォルダ内の実験専用の Python 3.10 環境 `.venv/` を使います。

新しいターミナルを開いたら、次を実行します。

```bash
cd /home/user/kurata2026/research825ryu/experiment_1216 &&
source .venv/bin/activate &&
python -c "import sys; print(sys.executable); print(sys.version)"
```

表示される実行ファイルが `experiment_1216/.venv/bin/python`、バージョンが `3.10.x` であることを確認します。以下のコマンドは、この実験フォルダ内で実行してください。`&&` でつないだ手順は、途中で失敗すると次へ進みません。

仮想環境の有効化を省く場合は、`python main.py prepare` の代わりに `.venv/bin/python main.py prepare` のように指定できます。

結果はすべて `results/20261216_6views/`（絶対パスは `/home/user/kurata2026/research825ryu/experiment_1216/results/20261216_6views/`）に入ります。以下の保存先はこのフォルダを起点に示します。

## 初回設定

このUbuntuに作成済みの `.venv/` はそのまま使います。別のUbuntuで作り直す場合は、Python 3.10とvenv機能を用意してから次を実行します。

```bash
cd /home/user/kurata2026/research825ryu/experiment_1216 &&
python3.10 -m venv .venv &&
.venv/bin/python -m pip install -r requirements.txt &&
.venv/bin/python -m pip check
```

`ensurepip is not available` と表示される場合は、Ubuntuで `sudo apt install python3.10-venv` を実行してからやり直します。環境を用意した後、毎回ライブラリを再インストールする必要はありません。

参照元は親フォルダの `MvAl-MFP(prior_research)/` です。このUbuntuではGitに記録されたコミット `7dc3c22f53f8d191a2c1287a75cdec57803c4ce9` を配置します。別環境でフォルダが空の場合は、次で取得します。

```bash
git -C .. submodule update --init -- 'MvAl-MFP(prior_research)'
```

`RawData/PPTPP/sequence.fasta`、`RawData/PPTPP/labels.csv`、`dataset/PPTPP/labels.txt`、`dataset/example/` が必要です。参照元の依存ライブラリを別途インストールする必要はありません。

実行環境の確認は次で行います。

```bash
python -m pip check &&
python -c "from importlib.metadata import version; print({k: version(k) for k in ['numpy', 'scikit-learn', 'iterative-stratification', 'lightgbm', 'xgboost', 'catboost', 'pandas']})" &&
python test_pipeline.py
```

`test_pipeline.py` は一時フォルダの小規模な合成データで学習・予測・集計を確認します。本実験の学習や結果の更新は行いません。

**このUbuntuでの確認結果（2026年12月16日）**　Python 3.10.12、NumPy 1.26.4、scikit-learn 1.7.2、iterative-stratification 0.1.9、LightGBM 4.6.0、XGBoost 3.2.0、CatBoost 1.2.10、pandas 2.3.3 を導入済みです。依存関係の検査と合成データテストに成功し、`prepare` は4,386配列・10シード・6特徴量の照合を通過しました。既存の準備済み結果を再利用し、この時点の記録では `pilot` と `run` は未実行でした。

## 1. データを整理し、分割を保存する

```bash
python main.py prepare
```

**読み込み**　先行研究の `RawData/PPTPP/sequence.fasta` と `labels.csv` を読み、`dataset/PPTPP/labels.txt` とラベルを照合します。

**データの整理**　4,386配列に8活性のラベルを対応させ、AAC、DP、DR、KSCTriad、Onehot、PAAC の6視点の特徴量を用意します。先頭10件は先行研究の公開見本と照合します。

**分割**　10種類の乱数シードで、それぞれ外側を5分割します。各回で約80%を開発用、約20%を外側評価用とし、開発用だけをさらに5分割します。各配列はシードごとに1回、合計10回、外側評価に入ります。

**出力と確認**　`prepared/` に配列・ラベル・分割、`encoded/` に特徴量が保存されます。画面に `Verified 6 feature matrices` と表示されれば準備完了です。再実行時は保存済みのデータを照合して再利用します。

## 2. パイロットを実行し、外側評価まで進める

まずシード42の外側fold 1だけで処理が完了することと、所要時間を確認します。

```bash
python main.py pilot
```

**読み込み**　手順1の分割と特徴量を使います。最初のfoldでは開発用が3,508件、外側評価用が878件です。

**① 内側CV**　開発用データの内側5分割で5モデルを学習し、その配列を学習に使わなかったモデルの予測確率（OOF）を集めます。モデルごとに6視点の確率を平均します。

**② 構成選択**　内側OOFで単独5通りと複数26通りを比較します。Macro-F1を主指標にA（最良単独）とB（最良の複数モデル平均）を選び、CではBと同じモデルのOOF確率を使って活性別のロジスティック回帰を学習します。

**③ 外側評価**　開発用全件でベースモデルを再学習し、確定したA・B・Cで外側評価用の配列を予測します。同じ分割で6視点の比較用ロジスティック回帰Rも評価します。

**出力と確認**　`seed_42_fold_1/runtime.json` を開きます。`seconds` が実測秒数です。`estimated_49_folds_seconds` を3,600で割ると、残り49回の概算時間が分かります。`peak_rss_bytes` はプロセスの最大メモリ使用量です。

パイロットが完了したら、残りを実行します。

```bash
python main.py run
```

**④ 全体を集計**　パイロットを1回分として再利用し、残り49回で内側CVから外側評価までを繰り返します。全50回が終わると `summary/` にCSVを作ります。中断時は同じコマンドで再開できます。設定・入力・コードを変える場合は、全コマンドに同じ新しい `--run-id` を指定します。

## 3. 集計結果を開いて比較する

1. `summary/3_primary_fold_summary.csv` を開きます。`metric` が `F1` の行で、A・B・C・Rの `mean` を比較します。F1は8活性のF1の平均です。`std` は標本標準偏差、`count` は集計数です。
2. Cの追加効果は `summary/5_differences_fold_summary.csv` の `pair=C-B`、`metric=F1` で確認します。`mean` が正ならC、負ならBの平均F1が高いことを示します。改善回数は `summary/5_counts.csv` の `improved` で確認します。
3. `*_fold_summary.csv` は50foldを集計します。`*_seed_summary.csv` はシードごとの5fold平均を10個集計します。学習データが重なるため、50foldの結果には互いに依存があります。
4. `summary/4_common_fold_summary.csv` でAUCなどの共通指標を見ます。OneErrorとRankingLossは低いほど良い指標です。APSは定義の違いを考慮し、MacroAPとLRAPを併記します。原著表4のBest-7掲載値は参考値とし、同じ6視点・同じ分割での比較にはRを使います。

## 4. 必要なら、保存済みの結果を再集計する

```bash
python main.py report
```

**読み込み・出力**　完了済みの全50foldの保存結果を読み、`summary/` のCSVを再作成します。通常は `run` の完了時に集計まで済みます。結果表にメモを残す場合はコピーを使います。

## コマンドとプログラムの役割

| コマンド・プログラム | 役割 |
| --- | --- |
| `python main.py prepare` | 手順1。配列・ラベルを照合し、分割と特徴量を保存します。 |
| `python main.py pilot` | 手順2。最初の外側foldを実行し、所要時間と成績を保存します。 |
| `python main.py run` | 手順2。完了済みのfoldを再利用し、残りの学習・評価と集計を行います。 |
| `python main.py report` | 手順4。保存した結果から集計表を作り直します。 |
| `protocol.py` / `encode.py` | 配列・ラベルの照合、分割、6視点の特徴量の準備を行います。 |
| `learning.py` / `report.py` | 学習・モデル選択・評価を行い、結果をCSVに集計します。 |

## 入力・出力ファイルの役割

出力のパスは `results/20261216_6views/` を起点に示します。

| ファイル・フォルダ | 中身と確認すること |
| --- | --- |
| 先行研究の `RawData/PPTPP/` と `dataset/` | 元配列、ラベル、特徴量の公開見本。 |
| `prepared/dataset.csv` | ID、配列、8活性の登録状況。0には未知の活性も含まれます。 |
| `prepared/splits.csv` / `label_counts.csv` | 分割の割り当てと活性別の件数。`outer_test` は外側評価の番号です。`inner_for_outer_1` の0は外側fold 1の評価対象、1〜5は内側の検証番号です。 |
| `encoded/six_views.npz` / `verification.json` | 6視点の特徴量と公開見本との照合結果。 |
| `seed_42_fold_1/inner_oof.npz` / `outer.npz` | 構成選択に使う内側予測確率と、性能評価に使う外側予測確率。後続のfoldにも同じファイルが出ます。 |
| `seed_42_fold_1/ranking.csv` / `selection.json` | 内側の31候補の順位、A・Bの構成、Cの係数と切片。 |
| `seed_42_fold_1/metrics.csv` / `runtime.json` | 最初の外側評価の成績と所要時間。 |
| `summary/1_models_fold_summary.csv` / `2_selection.csv` | 固定5モデルの単独性能と、A・Bの各構成が選ばれた頻度。 |
| `summary/3_primary_fold_summary.csv` / `4_common_fold_summary.csv` | F1・適合率・感度・8ラベル完全一致率と、AUCなどの共通指標。 |
| `summary/5_differences_fold_summary.csv` / `5_counts.csv` | B−A、C−B、B−R、C−Rの差と改善・悪化・同点の回数。 |
| `summary/6_labels_fold_summary.csv` / `6_pairs_fold_summary.csv` | 活性別の成績と、予測の相関・誤りの重複。 |
