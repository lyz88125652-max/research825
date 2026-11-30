# マルチラベル実験 実行マニュアル

research825 · 2026年11月30日版研究計画に対応 · 2026年12月1日作成

実行する順番を確認するときは1〜3章、保存物を調べるときは6〜10章を使ってください。実験用コードの役割と、出力ファイルの見方を説明します。

## 1 最初に行う操作

主実験で実行するファイルはrun_nested.pyです。9モデルの学習、内側の候補選択、外側検証、集計をこの入口から順に行います。ほかのモデル用ファイルを一つずつ実行する必要はありません。

初回は2章の環境準備を行い、以下の順で進めます。run-idは実験の保存名です。本書では20261201を例に使います。別名にするときは、以後のコマンドと結果の参照先も同じ名前にそろえてください。

### 実行する場所

```bash
cd /Users/liuyizhen/myproject/research825
```

### 手順1 データと分割だけを確認する

```bash
python run_nested.py --config config.yaml --run-id 20261201 --stage prepare
```

モデルは学習しません。入力を照合し、外側10分割と各開発部分の内側5分割を保存します。

### 手順2 外側fold 1を最後まで実行する

```bash
python run_nested.py --config config.yaml --run-id 20261201 --outer-folds 1
```

内側5-fold、構成選択、メタLR、全9モデルの再学習・保存、外側評価まで行います。短い空実行ではなく、実データの学習を伴います。

### 手順3 同じ条件で全10foldを完了する

```bash
python run_nested.py --config config.yaml --run-id 20261201
```

条件が一致する完了済みの工程を再利用し、残りを実行します。全10foldが終わるとsummary/に最終集計と図が作られます。

### 結果を開く場所

```text
results_multi_label/20261201/summary/summary.xlsx
```

最初にFold_ABCとMean_SDシートを見ます。詳しい読み方は9章です。

マニュアルの使い方

| 読みたいこと | 参照する章 |
| --- | --- |
| 環境準備と入力データ | 2章 |
| 実行オプションと再開 | 3章 |
| 処理の流れとコードの役割 | 4〜5章 |
| 出力ファイルの場所と意味 | 6〜8章 |
| 成績表と図の読み方 | 9〜10章 |
| 補助分析とエラー対応 | 11〜12章 |

## 2 実行環境と入力データ

### 初回の環境準備

Python 3.12で動作検証しています。以下は新しい仮想環境を作る例です。既存の研究用環境を使う場合は、その環境を有効にしてください。以後のpythonは、有効な環境のPythonを指します。

```bash
cd /Users/liuyizhen/myproject/research825
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_multi_label.txt
```

requirements_multi_label.txtは検証したライブラリ版を指定します。別のターミナルを開いたときは、研究フォルダへ移動し、source .venv/bin/activateをもう一度実行します。

### 学習前の動作確認

```bash
python -m unittest discover -s tests_multi_label -v
```

合成データで分割、学習、保存、再開などを検査します。実データの研究成績を作るコマンドではありません。

### 通常実験の入力

config.yamlの既定入力

| 場所 | 意味 |
| --- | --- |
| data/antioxidant_peptides.csv | 抗酸化の登録配列 |
| data/naturalAMPs_APD2024a.csv | 抗菌の登録配列 |
| data/poisonous.csv | 毒性の登録配列 |
| data/multi_label/<br>multi_label_esm2_650M.npz | ESM-2 650Mで抽出済みの1280次元特徴量 |
| 同じ場所の<br>multi_label_esm2_650M.metadata.json | 特徴量のモデル名・層・平均化方法などの条件 |

3CSVの同一配列を統合し、ラベルを抗酸化・抗菌・毒性の順でORにします。現行データは7,963配列です。ラベル0は未登録・未知も含むため、必ずしも実測された陰性ではありません。

### ESM 2の位置づけ

現在の特徴量は抽出済みなので、通常の学習ではESM-2.pyを実行する必要はありません。run_nested.pyは元CSVからyを作り直し、保存済みXを配列で照合します。NPZに残る旧yは教師としてそのまま流用しません。

新しい配列のencodingを行う場合は共通ESM-2.pyを使います。既定の旧入力パスに依存せず、--inputと別の--outputを明示してください。通常実験の設定と特徴量の組を確認してから切り替えます。

## 3 実行と再開の操作

run_nested.pyの主な使い分け

| 指定 | 何を行うか | 学習するか |
| --- | --- | --- |
| --stage prepare | 入力照合と全分割の保存 | しない |
| --outer-folds 1 | 指定した外側foldの一連の処理 | する |
| 指定なしの通常実行 | 全10foldの処理と最終集計 | 未完了分を学習 |
| --stage report | 全fold完了の確認と集計の作成・照合 | しない |

--stageを省略するとrunです。prepareとreportには--outer-foldsを付けません。--outer-folds 2 3のように、複数の外側番号も指定できます。

### 全fold完了後に集計を確認する

```bash
python run_nested.py --config config.yaml --run-id 20261201 --stage report
```

全10foldが未完了ならエラーになります。完成済みのsummaryがある場合は保存内容を照合します。完成済みファイルを上書き編集して集計し直す使い方は想定していません。

### 中断した実験を再開する

```bash
python run_nested.py --config config.yaml --run-id 20261201
```

同じrun-id、入力、特徴量、設定、コード、分割、学習ライブラリ版で再実行します。ハッシュが一致する完了工程は再利用します。学習中に失敗したモデルは、そのfitを最初から実行し直します。CNNの途中epochからの再開ではありません。

### 進み具合を確認する

場所によって異なるstatus.jsonの意味

| 確認先 | 読み方 |
| --- | --- |
| progress.json | completed_foldsは完了した外側番号。各foldの終了時などに更新される。全学習中の細かな進捗率ではない |
| outer_01/status.json | その外側foldの状態。completeが完了、failedにerrorがあれば原因を確認 |
| 実験直下のstatus.json | 最終集計まで完了するとstatusがcompleteになる |

prepareでもouter_01〜outer_10のフォルダが作られます。フォルダがあるだけでは学習完了を意味しません。fold 1だけ終わった段階でsummary/がまだないのは正常です。

### 条件を変更する場合

config.yamlやモデル設定、コード、入力を変更するときは、変更内容を記録し、新しいrun-idで始めます。外側fold 1の成績を見て調整した場合も新しい探索として扱います。実行中の同じrunへ条件を混在させません。

既定の全10foldでは、ベースモデルのfit呼び出しは540回、メタLRは30本です。活性別の二値学習、確率化、内部のエポック選択はさらに加わります。学習時間と全9モデルの保存容量を確保して進めます。

## 4 内部の流れとコードの役割

外側10-foldは全配列を検証役として1回ずつ交代させる内部検証です。各回の開発約90%で内側5-foldを行います。固定の追加テスト集合は置きません。外側のyは層化分割の作成後、最後の評価に使います。

![図1 一つの外側foldの流れ](figures/experiment_workflow.png)

Pは内側OOFの確率、Qは再学習したモデルによる外側の確率です。ベースモデルの再学習には、開発全件の元のXとyを使います。Pは構成選択とメタLRの学習に使います。

同じ外側データで比較する三つの方式

| 方式 | 内側で決めること | 外側での出力 |
| --- | --- | --- |
| A 最良単独 | 単独9候補から1モデルを選ぶ | そのモデルのQ |
| B Soft Voting | 複数502候補から構成を選ぶ | 選択モデルのQを平均 |
| C Stacking＋LR | Bと同じ構成で活性別LRを学習 | 同じQを固定したLRで統合 |

multi_label_pipeline/以下のファイルは入口から自動で呼ばれる

| モジュール | 担当する処理 |
| --- | --- |
| data.py / splits.py | 元データと特徴量の照合／学習・検証の分割 |
| models/ | 9種類のモデルを新しく作り、学習・確率出力を行う |
| oof.py | 内側OOFの作成と、開発全件による再学習 |
| ensemble.py | 511候補の順位付け、A/Bの選択、メタLR |
| model_io.py | モデルと前処理の保存、再読込、予測一致の検査 |
| workflow.py | 全体の順序、凍結、外側評価、再開の制御 |
| metrics.py / report.py | 評価指標／10fold集計・図・Excel |
| storage.py / diagnostics.py | 保存とハッシュ／長さ・取得元の補助分析 |

## 5 モデルと設定ファイル

全モデルは、1配列について抗酸化・抗菌・毒性の3確率を出します。例えば0.9、0.8、0.2なら、閾値0.5で予測ラベルは1、1、0です。これはその配列への出力であり、モデル全体の性能値ではありません。

IDはフォルダ名やmodel_namesにも使われる

| ID | モデル名 | models/以下の実装ファイル |
| --- | --- | --- |
| cnn | CNN | cnn.py、neural.py |
| rf | Random Forest | random_forest.py |
| lightgbm | LightGBM | lightgbm_model.py |
| lr | Logistic Regression | logistic_regression.py |
| mlp | MLP | mlp.py、neural.py |
| chain | Classifier Chain | classifier_chain.py |
| catboost | CatBoost | catboost_model.py |
| xgboost | XGBoost | xgboost_model.py |
| svm | SVM | svm.py |

models/はmulti_label_pipeline/models/を指します。CNNは1280次元の特徴量方向に畳み込みます。RF、LightGBM、LR、CatBoost、XGBoost、SVMは活性別の二値分類、Chainは固定順のLR連鎖です。3確率の合計を1にする制約はありません。

設定ファイルと役割

| ファイル | 変更・確認する内容 |
| --- | --- |
| config.yaml | ラベル順、分割、seed、閾値、モデル順、メタLR、出力先、保存検査 |
| configs/model_params.yaml | 全9モデルのハイパーパラメータ、CNN/MLPの層構造・最適化条件 |
| requirements_multi_label.txt | 動作検証したライブラリ版 |
| configs/diagnostics.yaml | 長さだけの補助分類器の設定 |
| configs/cluster_validation.example.yaml | 類似配列クラスタを用いる追加検証のテンプレート |

閾値は0.5、内側分割seedは42＋外側番号です。CのメタLRはL2、C=1、lbfgs、上限1000反復、切片ありです。設定のnullはライブラリのautoを選ぶという意味で、fit後の有効値もtraining.jsonへ記録します。

training.deviceは主にCNN/MLPの装置を指定します。autoでは利用できるCUDA、MPS、CPUの順に選びます。ほかの分類器は現在CPUで学習します。training.jobsは対応する分類器の並列数です。

## 6 出力の全体像とデータの記録

既定の出力先は`results_multi_label/<run-id>/`です。`<run-id>`は実行時に付けた名前に置き換えます。以下は20261201を使った場合です。

```text
results_multi_label/20261201/
  manifest.json  config.yaml  config.json
  dataset.csv  data_audit.json  excluded_sequences.csv
  splits/outer.csv  splits/split_counts.csv
  outer_01/ ... outer_10/
    inner_splits.csv  inner_oof.npz  ranking.csv
    selection.json  meta/  inner/  refit/
    outer_predictions.npz  metrics.csv  status.json
  progress.json  status.json
  summary/  # 全10foldと最終集計の完了後に確認
```

実験フォルダ直下と分割の記録

| ファイル | 何が保存されるか |
| --- | --- |
| dataset.csv | 採用した配列と一意なsample_id、3ラベル、長さ、取得元・元の行番号 |
| data_audit.json | 登録数、統合・除外件数、活性別陽性数、ラベルパターン、特徴量の照合結果 |
| excluded_sequences.csv | 除外した配列とreason。なぜ採用されなかったかを確認する一覧 |
| splits/outer.csv | 各sample_idを外側検証に使うfold番号。各IDは1回 |
| outer_01/inner_splits.csv | 外側fold 1の開発用IDを、内側のどのfoldで予測したか |
| splits/split_counts.csv | 外側・内側の学習／検証ごとの件数、活性別陽性・0ラベル数、seed |
| manifest.json | 入力・特徴量・コード・設定・分割等のハッシュと実験条件 |
| config_source.yaml | 実行時に指定した元の設定ファイルのコピー |
| config.yaml / config.json /<br>model_parameters.json | 参照先のモデル設定やパスも展開した、実行条件の保存版 |
| training_environment.json / runtime.json | 学習時のライブラリ版／Python・OS・seed規則・装置指定等 |

split_counts.csvは同じ分割について活性ごとの記録を持ちます。3活性分のsamplesを足して、配列数を3倍に数えないようにします。実際に使う装置は各モデルのtraining.jsonでも確認できます。

出力のconfig.yamlは記録用です。次の実験の条件はプロジェクト側の設定で管理し、保存済みの実験内のファイルは編集せず保管します。

## 7 内側OOFと構成選択の出力

この章の場所はouter_01/を例にします。他の外側foldでも同じ構造です。内側で作る結果は、外側検証へ進む前にモデル構成を決めるために使います。

内側で決めた内容を確認するファイル

| ファイル・場所 | 意味と見るポイント |
| --- | --- |
| inner_oof.npz | 開発全件について、その配列を含めず学習したモデルの確率Pを集めたもの |
| single_metrics.csv | 各単独モデルの内側fold別指標と、全OOFで計算した指標。構成選択・診断用 |
| ranking.csv | 全511候補の順位、candidate、モデル数、Macro-F1、AP、ROC-AUC |
| selection.json | Aの単独モデル、Sの選択集合、同じ集合を使うB/C、閾値と選択規則 |
| inner_status.json / selection_status.json | OOF工程／構成選択工程の完了状態とハッシュ。再開時の確認に使う |

候補順位はMacro-F1降順、AP降順、モデル数の少なさ、固定ID順で決定します。Aは単独9候補の最良、Bは2モデル以上の502候補の最良、CはBと同じモデル集合です。AやSは外側foldによって変わる場合があります。

### OOFの中身

inner_oof.npzのprobabilitiesは（開発件数, 9モデル, 3活性）です。sample_ids、y、model_names、label_names、inner_foldも保存します。write_countsは（開発件数, 9）で、全部1なら各配列・各モデルに予測が一度ずつ記録されています。

### 内側の各学習の記録

inner/fold_01/cnn/など、内側番号とモデルごとにpredictions.npz、training_ids.csv、training.json、identity.json、fit_status.jsonを保存します。ここでのpredictions.npzは、そのモデルの内側検証用の確率です。

CNN/MLPではhistory.csvにエポックごとの学習履歴、internal_split.csvに早期終了の選択用IDも保存します。内側モデル本体の保存は既定でOFFです。外側で使うモデル本体は次章のrefit/に保存します。

### メタLRの保存先はmetaフォルダ

Bの構成を使って学習したCのメタLR

| meta/以下のファイル | 意味 |
| --- | --- |
| meta_lr.joblib /<br>antioxidant.joblib / antimicrobial.joblib / toxic.joblib | 3活性のLRをまとめた本体／活性ごとのLR本体 |
| meta_coeff.csv | モデル・活性ごとの係数と切片。係数の対応はfeature_indexとモデル名で確認 |
| metadata.json / training_ids.csv | 入力モデル順・ラベル順・設定・収束状態／メタ学習に使った開発ID |
| reload_check.json | 保存したメタLRを読み直して予測が一致したか |

メタLRはPを学習に使います。その同じP上の成績をCの最終性能として報告せず、外側のQによる評価を使います。

## 8 再学習モデルと外側予測の出力

refit/には、内側モデルを引き継がず、開発全件の元の特徴量とラベルから新規学習した9モデルを保存します。全9モデルの保存と凍結を終えてから、外側の配列を予測します。

modelはcnn、rfなどのIDに置き換える

| `refit/<model>/`以下 | 保存内容 |
| --- | --- |
| model.joblib | RF・LightGBM・LR・Chain・CatBoost・XGBoost・SVMの学習済み本体。前処理も本体に含む |
| weights.pt / model.json | CNN/MLPの学習済み重み／モデル構造や再構築に必要な設定。推論用で、optimizer状態は含まない |
| preprocessor.joblib | 標準化の学習済み情報。標準化しないモデルではNoneを保存 |
| training_ids.csv | 開発全件がfit対象であり、外側検証IDが含まれないことを確認する記録 |
| training.json | 実際の設定、学習件数、seed、装置、fit後の有効値、警告等 |
| history.csv / internal_split.csv | CNN/MLPのエポック履歴／内部の学習・検証のID |
| bundle.json / reload_check.json | 本体等のハッシュ／保存前後の予測一致。passed=trueが成功 |
| identity.json / fit_status.json | そのfitの識別情報／完了状態と保存物のハッシュ |

モデル本体は木の構造や重みです。予測確率の表とは別物です。再利用・保管するときは、重みだけでなく前処理・設定を含むrefit/のモデルフォルダ一式を残します。

### 外側で新しく計算した予測

NPZはPythonで開く数値配列の保存形式

| outer_predictions.npzのキー | 中身 |
| --- | --- |
| base_probabilities | Q。（外側件数, 9, 3）の各単独モデルの陽性確率 |
| probabilities / predictions | A/B/Cの確率／0.5で二値化した予測。形状は（件数,3,3） |
| sample_ids / sequences / y | 評価した配列のID／配列／正解の3ラベル |
| model_names / label_names / method_names | モデル・活性・比較方式の名前と順番 |

metrics.csvにはA/B/Cと全9単独モデルの外側指標を保存します。外側確率はA/B/Cで共有します。Bは選択モデルの確率平均、Cは同じ確率を保存済みメタLRへ渡した結果です。

### 凍結と完了を確認する

outer_freeze.jsonは外側予測前に固定した構成・閾値・モデル等の記録です。base_invariance.jsonとmeta_invariance.jsonは、予測前後で学習済み状態が変わらなかったかを示します。outer_01/status.jsonのcompleteはそのfold全体の完了を示します。

## 9 成績表を読む順序

全10foldが完了したら、summary/summary.xlsxを開きます。1つの外側foldだけの最高値で判断せず、各方式を同じfold・同じ対象で比較します。

summary.xlsxの5シート

| Excelシート | 最初に確認すること |
| --- | --- |
| Fold_ABC | 各foldのA、B/Cの構成、A/B/CのMacro-F1、B−A、C−B |
| Mean_SD | 各方式・各活性の指標について、10foldの平均と標本SD、有効fold数 |
| Paired_deltas | 対応差B−A、C−Bの平均・SDと、正・負・同点のfold数 |
| Selections | 各foldで内側OOFから選ばれた構成 |
| Pooled_OOF | 全配列の外側予測を結合して再計算した指標 |

### 平均Macro F1を見るための絞り込み

Mean_SDでscopeをoverall、metricをf1_macroにします。methodのA_single、B_voting、C_stackingを比較します。meanが平均、sdが標本SD、valid_foldsが計算できたfold数です。

活性別の値はscopeをantioxidant、antimicrobial、toxicに切り替えます。例えばrecallはSensitivityと同じ指標名です。単独9モデルはmethodがbase_cnn、base_rf等の行にあります。

Excelに加えて使う主なCSVとNPZ

| summary/のCSV | 何を調べるか |
| --- | --- |
| comparison_by_fold.csv / mean_sd.csv | ExcelのFold_ABC／Mean_SDと対応する詳細表 |
| fold_metrics.csv | 全foldの指標を1つにした縦長表。method、scope、metric、valueで読む |
| paired_deltas.csv / paired_summary.csv | foldごとのB−AとC−B／それらの平均・SD・正負数 |
| fold_selections.csv / selection_frequency.csv | 選択構成／選ばれた頻度。外側成績による勝者の回数ではない |
| outer_oof.npz / outer_oof_metrics.csv | 全IDの外側予測／全体を結合して計算した指標 |
| meta_coefficients_all_folds.csv | 全foldのメタLR係数・切片をまとめた記録 |

### 差とばらつきの読み方

F1ではB−Aが正ならそのfoldでVotingがAを上回り、C−Bが正ならStackingがVotingを上回ります。BrierやLog Lossなどは低い方がよいので、差の向きに注意します。better_direction列が判断の手掛かりです。

SDはfold間のばらつきで、信頼区間ではありません。全OOFを結合した指標とfold平均は、計算方法が違うため一致しない場合があります。外側foldの学習集合は重なっており、独立した10実験とは扱いません。

## 10 評価指標と図の意味

判定指標は0.5で二値化した予測から、AUC/APは二値化前の確率の順位から計算します。Macroは活性ごとの値を等しく平均します。予測の正解yと確率・二値予測はouter_predictions.npzにあります。

主な評価指標の名前と意味

| CSVのmetric | 意味 |
| --- | --- |
| f1_macro / f1 | 見逃しと過検出を合わせて見る主指標。高い方がよい |
| precision_macro / precision | 1と予測したもののうち、登録ラベルが1だった割合 |
| recall_macro / recall | 登録1を1と予測した割合。Sensitivityと同じ |
| specificity_macro / specificity | 登録ラベル0をどれだけ0と予測できたか |
| roc_auc_macro / roc_auc | 陽性を0ラベルより高い確率に並べられたか。0/1だけから算出しない |
| average_precision_macro / average_precision | AP。確率の順位に沿ってPrecisionとRecallを評価。PR曲線の台形積分とは区別 |
| subset_accuracy / hamming_loss | 3活性すべての完全一致率／全ラベル判定の誤り率 |
| brier_macro / binary_log_loss | 確率の質を確認する指標。どちらも低い方がよい |

f1_microは全ラベルのTP等を合算したF1、f1_samplesは配列ごとのF1の平均です。label_accuracyは各ラベル判定の正解率、jaccard_samplesは配列ごとの陽性集合の一致度の平均です。活性別のaccuracyは正解率、mccは両クラスの判定をまとめる指標です。

TPは登録1を1、FNは登録1を0、FPは登録0を1、TNは登録0を0と予測した件数です。nは評価件数、positives/negativesは登録1/0の件数です。F1・Precision・Recallの0除算は0。Specificityは登録0がなければNAです。ROC-AUC/APは正解が1種類だけならNAで、1活性でも定義不能ならMacro値もNAです。理由はreason等で確認します。

図は全10foldの最終集計時に自動で作られる

| summary/のPNG | 図から確認すること |
| --- | --- |
| macro_f1_mean_sd.png /<br>paired_macro_f1.png | A/B/Cの平均とSD／同じfoldでのB−A、C−B |
| single_models_outer_f1.png | 全9単独モデルの外側F1 |
| outer_oof_roc.png / outer_oof_pr.png | 全Outer OOFから作った活性別ROC・PR曲線 |
| selection_frequency.png /<br>meta_coefficients.png | 選ばれた頻度／メタLRの係数・切片。未選択は空欄 |
| probability_pearson.png /<br>probability_spearman.png | 同じ外側Qから計算した、値／順位の予測相関 |
| error_jaccard.png | 2モデルの誤判定集合がどの程度重なるか |

相関の数値はprediction_and_error_correlations.csv、fold別は同名末尾が_by_fold.csvのファイルです。相関が定義できない定数予測や、両者に誤りがないJaccardはNAです。係数は相関のある入力に影響されるため、因果的な寄与とは解釈しません。

## 11 補助分析の手順と出力

補助分析の入口はrun_diagnostics.pyです。主実験の分割をそのまま使い、長さだけで予測できる度合いや、取得元別の成績を調べます。主実験のA/B/Cを選び直す処理ではありません。

### 通常は全10foldの終了後に実行する

```bash
python run_diagnostics.py --run-dir results_multi_label/20261201
```

既定では長さと取得元の両方を分析します。取得元別の分析には、主実験の全10foldの完了が必要です。出力先は次の場所です。

```text
analyses_multi_label/20261201/length_and_sources/
```

### 長さだけならprepare後にも実行できる

```bash
python run_diagnostics.py --run-dir results_multi_label/20261201 \
  --tasks length --analysis-id length_only
```

主実験と同じ外側IDで、log1p(length)の1特徴量による固定LRを学習・評価します。長さだけの実行では、出力先の最後がlength_only/になります。--analysis-idは補助分析の保存名です。

主実験のresults_multi_label/とは別の場所に保存する

| 補助分析の出力 | 意味 |
| --- | --- |
| length_distribution.csv / .png | 活性・取得元別の配列長の統計／活性別陽性配列の箱ひげ図 |
| length_only/fold_metrics.csv / mean_sd.csv | 長さだけの分類器のfold別指標／平均・SD |
| length_only/outer_oof.npz /<br>outer_oof_metrics.csv | 長さ分類器の全外側予測／結合後の指標 |
| length_only/outer_01/model/ | 長さ分類器本体、前処理、学習ID、保存の検査記録 |
| source_groups/counts.csv / fold_metrics.csv | 取得元ごとの検証件数／fold別指標 |
| source_groups/mean_sd.csv / pooled_metrics.csv | 取得元別の平均・SD／全外側予測を結合したA/B/Cの指標 |
| manifest.json / status.json / interpretation.json | 分析条件と照合情報／状態／解釈上の注意 |

取得元グループは重なる場合があります。取得元はラベル作成にも関わるため、取得元別成績を新規外部データの検証とは扱いません。AUC/APがNAになる場合は、まずそのグループに両クラスがあるか確認します。

### 類似配列の追加検証

configs/cluster_validation.example.yamlは通常実験とは別の追加検証用です。クラスタ手法、identity、coverage、coverageの定義、ツール版、コマンドを先に決め、全採用IDを1回ずつ含むsample_id,cluster_idのCSVを用意します。テンプレートは未記入のまま実行せず、別run-id・別出力先で管理します。クラスタ作成自体はこのスクリプトでは行いません。

## 12 困ったときとファイルの開き方

エラー時はまずouter_XX/status.jsonやfit_status.jsonのerrorを確認

| 状況・表示 | 確認すること |
| --- | --- |
| ModuleNotFoundError /<br>Install requirements... | 使っているPython環境を確認し、同じ環境へrequirements_multi_label.txtをインストールする |
| libomp.dylibが見つからない | macOSのOpenMPランタイムを確認。通常はbrew install libompで用意し、同じ環境で再確認する |
| Input, features, config or code changed | 以前と条件が違う。変更を記録し、新しいrun-idで始める |
| Artifact changed / Model artifact changed | 完成済みファイルが変化・破損している。元の保存物を確認し、無視して上書き再開しない |
| Run is locked | 同じrunが動いていないか確認。強制終了で残った場合だけ、停止を確認して.run.lockを削除する |
| Some input peptides lack ESM features | 入力の配列と特徴量の組を確認。新配列には別途ESM-2のencodingが必要 |
| Final aggregation requires every outer fold... | まだ未完了の外側foldがある。通常実行で残りを完了させる |
| fold 1終了後にsummaryがない | 正常。全10foldと最終集計の完了後に確認する |

### 拡張子ごとの開き方

CSVとXLSXはExcel等で閲覧できます。JSONとYAMLはテキストエディタで確認します。NPZは数値配列なのでPythonで開きます。JOBLIBとPTは学習済みモデル用で、成績表として開くファイルではありません。完成済みの保存物は閲覧用にコピーし、元の内容を保管します。

### NPZを読む最小例

外側fold 1の完了後、プロジェクト直下のターミナルに次のブロックをまとめて貼り付けます。3×3の確率は、method_namesの順の行とlabel_namesの順の列に対応します。

```bash
python - <<'PY'
import numpy as np
path = "results_multi_label/20261201/outer_01/outer_predictions.npz"
with np.load(path, allow_pickle=False) as z:
    print(z["method_names"].tolist())
    print(z["label_names"].tolist())
    print(z["sample_ids"][0], z["y"][0])
    print(z["probabilities"][0])
PY
```

### 実験を保管する単位

`results_multi_label/<run-id>/`を一式残し、対応するコード・入力・特徴量・設定・依存版もそろえて保管します。学習結果だけを移動して元データのパスが変わると、そのまま同じrunを再開できるとは限りません。旧コードはcode_history/20261127/、旧実験は../multi-lable(before)/です。git.pyはGit操作用で、学習手順で実行する必要はありません。

