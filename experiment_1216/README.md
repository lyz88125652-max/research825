# PPTPP マルチラベル実験　実行マニュアル

2026年12月16日版　／　PPCTを除く6視点　／　実験ID 20261216_6views

Ubuntuでの環境設定と検証済みの手順は [2026-12-16_execution_manual.md](2026-12-16_execution_manual.md) を参照してください。新しいターミナルでは、実験専用の仮想環境を有効化します。

```bash
cd /home/user/kurata2026/research825ryu/experiment_1216 &&
source .venv/bin/activate
```

結果はすべて results/20261216_6views/ に入ります。以下の保存先はこのフォルダを起点に示します。Python 3.10の専用環境 `.venv/` と参照元データの準備は、上記マニュアルの初回設定に従います。

## 1　配列とラベルを照合し、分割を保存する

```bash
python main.py prepare
```

**入力**　先行研究の RawData/PPTPP/ にある sequence.fasta と labels.csv を読み、dataset/PPTPP/labels.txt とラベルを照合します。

**処理**　4,386配列に8活性のラベルを対応させ、AAC、DP、DR、KSCTriad、Onehot、PAAC の6種類の特徴量を作ります。先頭10件を公開見本と照合します。

**分割**　10種類の乱数シードごとに外側を5分割します。約80%を開発用、約20%を評価用にし、開発用だけをさらに5分割します。各配列が外側評価に回るのは各シードで1回、合計10回です。

**完了の目印**　画面に Verified 6 feature matrices と表示されます。再実行時は保存済みの分割と特徴量を照合して再利用します。

| 開くファイル | 確認する箇所 |
|---|---|
| prepared/dataset.csv | ID、配列、8活性の登録状況。0には未知の活性も含みます。 |
| prepared/splits.csv | outer_test は外側評価の番号。inner_for_outer_1 の0は外側1の評価対象、1〜5は内側の検証番号です。 |
| prepared/label_counts.csv | role で train、valid、test を選び、各活性の陽性件数を確認します。 |
| encoded/verification.json | 公開見本との最大絶対差。特徴量本体は同じ場所の six_views.npz にあります。 |

# パイロットから本実験まで

## 2　最初の1回で所要時間を測る

```bash
python main.py pilot
```

**入力**　手順1で作った分割と特徴量から、シード42の外側fold 1を使います。開発用は3,508件、外側評価用は878件です。

**処理**　内側5分割で、各配列を学習に使わなかったモデルの予測確率（OOF）を集めます。各モデルで6視点の確率を平均し、単独5通りと複数26通りをMacro-F1で比較します。選んだ構成を開発用全件で再学習し、外側評価用の配列を予測します。

**確認**　seed_42_fold_1/runtime.json を開きます。seconds が実測秒数、estimated_49_folds_seconds を3,600で割った値が残り49回の概算時間です。peak_rss_bytes はプロセスの最大メモリ使用量です。

| 同じフォルダの出力 | 何が分かるか |
|---|---|
| ranking.csv | 31候補の内側順位。selected が A または B の行を確認します。 |
| selection.json | AとBの構成、Cが使うモデルの順序、活性別の係数と切片。 |
| metrics.csv | 最初の外側評価の成績。最終的な比較には手順4の集計表を使います。 |

## 3　残りの49回を実行する

```bash
python main.py run
```

**処理**　パイロットの結果を1回分として再利用します。外側foldごとに内側の選択からやり直し、全50回が終わると summary/ に集計表を作ります。

**中断したら**　同じコマンドを再実行します。完了したfoldは照合してスキップし、中断したfoldは最初から計算します。設定・入力・コードを変える場合は、手順1から全コマンドに同じ新しい --run-id を付けます。

## 4　集計表だけを作り直すとき

```bash
python main.py report
```

全50回の保存結果を読み、summary/ のCSVを再作成します。通常は run の完了時に集計まで済みます。CSVはコピーを編集すると、再集計後もメモが残ります。

# 結果の読み方とファイル早見表

最初に summary/3_primary_fold_summary.csv を開き、metric が F1 の行で method ごとの mean を比較します。F1 は8活性のF1を等しく平均した値です。std は標本標準偏差、count は集計した数です。

| 方式 | 予測方法 |
|---|---|
| A　Single | 内側で選んだ単独モデルの6視点平均。 |
| B　Soft Voting | 内側で選んだ複数モデルの確率を均等平均。 |
| C　Stacking + LR | Bと同じモデルのOOF確率で、活性ごとにロジスティック回帰を学習して統合。 |
| R　比較用LR | 6視点ごとにロジスティック回帰を学習し、確率を均等平均。 |

**Cの効果を見る**　5_differences_fold_summary.csv で pair が C-B、metric が F1 の行を選びます。mean が正ならCの平均F1が高く、負ならBが高いことを示します。5_counts.csv の improved で改善した回数を確認します。

**比較条件**　原著表4のBest-7にはPPCTが含まれます。掲載値は参考値とし、同じ6視点・同じ分割で比較する場合はRを使います。OneError と RankingLoss は低いほど良い指標です。APSは定義に違いがあるため、MacroAP と LRAP を併記します。

## コマンド・プログラム・出力の対応

| main.py の引数 | 主なプログラム | 主な出力と役割 |
|---|---|---|
| prepare | protocol.py、encode.py | prepared/ に配列・分割、encoded/ に特徴量を保存。 |
| pilot | learning.py | inner_oof.npz は選択用、outer.npz は外側評価用の予測確率。 |
| run | learning.py、report.py | 各foldの予測と成績を保存し、全50回を集計。 |
| report | report.py | 保存済みの結果から下表のCSVを再作成。 |

## summary フォルダで探すファイル

| ファイル名 | 確認できること |
|---|---|
| 1_models_fold_summary.csv | 固定した5モデルの単独性能。 |
| 2_ranking.csv、2_selection.csv | 内側の全順位と、A・Bで選ばれた構成の頻度。 |
| 3_primary_fold_summary.csv | F1、適合率、感度、8ラベル完全一致率。 |
| 4_common_fold_summary.csv | AUC、MacroAP、LRAP、最上位の誤り、順位の誤り。 |
| 5_differences_fold_summary.csv | B−A、C−B、B−R、C−Rの平均差。 |
| 6_labels_fold_summary.csv | 活性別の成績。6_pairs_fold_summary.csv で予測の相関と誤りの重複も確認できます。 |

末尾が fold_summary は50回分、seed_summary は各シードの5回平均を10個集計します。学習データが重なるため、50回の結果には互いに依存があります。
