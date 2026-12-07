# マルチラベル実験：2026年11月30日版

**操作を順に確認するマニュアル：** [Word版](manuals_multi_label/2026-12-07_execution_manual.docx) ／ [テキスト版](manuals_multi_label/2026-12-07_execution_manual.md)。実行順に入力・処理・出力を説明し、最後に役割を表でまとめています。

抗酸化・抗菌・毒性を別々の0/1として予測します。ESM-2 650Mの保存済み特徴量を利用し、Outer 10-fold × Inner 5-foldで、A＝最良単独、B＝最良複数モデルの確率平均、C＝Bと同じ構成のStacking + LRを比較します。

**今回の追加点は、外側予測の前に、全9モデル本体・前処理・メタLR・構成・閾値を保存して固定することです。** 保存したモデルは開発データの一部で再読込後の予測一致を確認します。外側では学習せず、予測と評価だけを行います。

## 実行手順

Python 3.12で検証しています。依存版は `requirements_multi_label.txt` に固定しました。別の版を利用する場合、全モデルのパラメータAPIを確認し、新しいrun-idで始めてください。

```bash
python -m pip install -r requirements_multi_label.txt
python -m unittest discover -s tests_multi_label -v
```

macOSでLightGBM／XGBoostの読込時に `libomp.dylib` が見つからない場合は、OpenMPランタイムの設定が必要です。通常は `brew install libomp` で用意できます。

まず、モデルを学習せずにデータと分割を確認します。

```bash
python run_nested.py --config config.yaml --run-id 20261201 --stage prepare
```

次に外側fold 1で、保存・再読込・外側評価まで動作確認します。動作確認の性能を見て設定を調整する場合は、別の探索として記録してください。

```bash
python run_nested.py --config config.yaml --run-id 20261201 --outer-folds 1
```

同じrun-idで残りも実行します。すでに完了した学習や構成選択は、内容が一致するときだけ再利用します。

```bash
python run_nested.py --config config.yaml --run-id 20261201
```

全10fold完了後に集計されます。集計状態を確認する場合は次のコマンドです。

```bash
python run_nested.py --config config.yaml --run-id 20261201 --stage report
```

入力・特徴量・設定・コード・分割・学習ライブラリ版が変わった場合は、新しいrun-idを使います。11月27日のprepare結果は、新コードで再開する対象ではありません。

## 1回の外側foldで行う処理

1. 全データの約90%を開発用、約10%を今回の外側検証用とする。
2. 開発用だけを内側5-foldに分け、9モデルのInner OOF確率Pを作る。
3. Pから全511候補を順位付けし、A＝単独9候補の1位、B＝複数502候補の1位を選ぶ。
4. Bと同じモデル集合・同じ列順で、3活性それぞれのメタLRを学習して保存する。
5. Pではなく、開発用全件の元のESM特徴量Xとラベルyで9モデルを新規学習する。
6. **全9モデルと前処理を保存・再読込し、開発用データで予測一致を確認する。構成・閾値・学習済み状態を凍結する。**
7. 外側用Xから新しい確率Qを計算し、A・B・Cが同じQを利用する。モデル・前処理・メタLRが変わっていないことを確認する。
8. 最後に外側の正解yを指標計算へ渡す。次の外側foldでは新たに学習する。

外側foldを1〜10まで交代するので、各配列は外側検証に1回登場します。固定の追加ホールドアウトは置きません。分割を作るための層化以外では、外側のyを選択・学習・早期終了・閾値調整に使いません。

## 設定を管理する場所

| ファイル | 内容 |
|---|---|
| `config.yaml` | ラベル順、分割、seed、閾値、選択規則、メタLR、保存検査 |
| `configs/model_params.yaml` | 全9モデルの構造・ハイパーパラメータ |
| `configs/diagnostics.yaml` | 長さのみの補助分類器の固定設定 |
| `configs/cluster_validation.example.yaml` | 類似配列クラスタ分割の追加実験用テンプレート |
| `requirements_multi_label.txt` | パラメータAPIと動作を検証した依存版 |

内側分割seedは **42＋外側番号（43〜52）**。ベースモデルの学習seedは `42 + 1000×外側番号 + 内側番号`、開発全体での再学習は内側番号を0とします。メタLRのseedは内側分割seedです。

モデル設定は各ライブラリの公開コンストラクタの全キーを明示しています。`null` は「ライブラリのautoを使用する」という固定した選択です。CatBoostなどでデータ依存に解決される内部値は、fit後の `training.json` に保存してから凍結します。公開APIのキーが欠ける／版と合わない場合は、最初の学習前に停止します。未記入の設定を黙って補いません。

候補選択は、内側OOF全体のMacro-F1降順 → Macro AP降順 → モデル数昇順 → 固定モデルID順。丸め前の値を使います。全体1位が単独でもBは2モデル以上です。Cの構成を別途探索しません。

## データと9モデル

元の3CSVを完全一致の配列で統合し、ラベルをORでまとめます。特殊記号等を含む配列を除外し、保存済みXを配列文字列で照合します。NPZに残る旧yは新しい教師として流用しません。

- 元データ：`data/antioxidant_peptides.csv`、`data/naturalAMPs_APD2024a.csv`、`data/poisonous.csv`
- ESM特徴量：`data/multi_label/multi_label_esm2_650M.npz`
- 想定：8,002種類から39件を除外、7,963件。陽性は抗酸化995／抗菌3,306／毒性4,411件。
- `dataset.csv`：sample_id、配列、長さ、元ファイル・元の行番号、3ラベルを記録。
- 別の統合CSVを指定する場合：`data.input_csv` を設定。必須列は `sequence,antioxidant,antimicrobial,toxic`、sample_idは任意。

| ID | 学習方法 |
|---|---|
| cnn | 1280次元の特徴量方向に畳み込み。3 logits、重み付きBCE、推論時sigmoid |
| rf | 活性別のRandom Forest。balanced_subsample |
| lightgbm | 活性別のLightGBM。balanced |
| lr | 学習部分だけで標準化して活性別のLR |
| mlp | 1280→256→64→3。重み付きBCE、推論時sigmoid |
| chain | 標準化＋LRの連鎖。固定順0→1→2、fit内部の3-fold。後続には予測を渡す |
| catboost | **活性別のCatBoost二値分類（Logloss）** |
| xgboost | 活性別のXGBoost。fit対象内の0／陽性比で重みを決定 |
| svm | 標準化＋活性別RBF SVM。確率化はfit対象の内部だけ |

CNN／MLPは、そのfit対象だけを約8:2に分けてエポック数を選び、初期化し直してfit対象全件を学習します。内部検証のIDと履歴も保存します。3活性の出力は独立した確率で、合計が1になる制約はありません。

0には未登録・未確認活性が含まれます。評価は登録ラベルとの一致であり、生物学的な陰性をすべて実測した評価ではありません。

## コードの分類

| 場所 | 役割 |
|---|---|
| `run_nested.py` | 主実験の入口 |
| `multi_label_pipeline/data.py` / `splits.py` | 入力の統合・照合、分割・件数記録 |
| `multi_label_pipeline/models/` | 9モデルの個別実装と共通fit／predict_proba API |
| `multi_label_pipeline/oof.py` | 内側OOF、開発全体の再学習、工程の再開 |
| `multi_label_pipeline/model_io.py` | モデル保存・再読込・学習済み状態の照合 |
| `multi_label_pipeline/ensemble.py` | 全511候補と活性別メタLR |
| `multi_label_pipeline/workflow.py` | 実行順序、全モデルの凍結、外側評価 |
| `multi_label_pipeline/metrics.py` / `report.py` | 指標、10fold集計、考察用の図と表 |
| `multi_label_pipeline/diagnostics.py` / `run_diagnostics.py` | 長さと取得元の補助分析 |
| `tests_multi_label/` | 単体・統合・実際の9モデルのテスト |
| `code_history/20261127/` | 変更前コードと設定のスナップショット |
| `results_multi_label/` | 主実験の分割・学習モデル・結果 |
| `analyses_multi_label/` | 補助分析の出力先 |
| `experiment_logs_multi_label/` | Wordログ、テキスト、実装対応と検証記録 |

共有の `ESM-2.py`、元CSV、encoding済みデータはそのまま利用します。旧実験は `../multi-lable(before)/` にあり、新コードからimportしません。

## 保存ファイル

`results_multi_label/<run-id>/` 以下に保存します。

```text
manifest.json / config.yaml / config.json / config_source.yaml
model_parameters.json / training_environment.json / runtime.json
dataset.csv / excluded_sequences.csv / data_audit.json
splits/outer.csv / splits/split_counts.csv
outer_01/ ... outer_10/
    inner_splits.csv
    inner_oof.npz / inner_status.json / single_metrics.csv
    ranking.csv / selection.json / selection_status.json
    meta/
        meta_lr.joblib
        antioxidant.joblib / antimicrobial.joblib / toxic.joblib
        meta_coeff.csv / metadata.json / training_ids.csv / reload_check.json
    inner/fold_01/<model>/ ...
        predictions.npz / training_ids.csv / training.json / fit_status.json
    refit/<model>/
        model.joblib                 木・LR・Chain・SVMなど
        weights.pt / model.json      CNN・MLP（state_dict）
        preprocessor.joblib / bundle.json / reload_check.json
        training_ids.csv / training.json / fit_status.json
        history.csv / internal_split.csv    CNN・MLP
    outer_freeze.json / base_invariance.json / meta_invariance.json
    outer_predictions.npz / metrics.csv / status.json
progress.json / status.json
summary/                             全10fold完了後だけ
    fold_metrics.csv / mean_sd.csv
    comparison_by_fold.csv / paired_deltas.csv / paired_summary.csv
    fold_selections.csv / selection_frequency.csv
    meta_coefficients_all_folds.csv
    outer_oof.npz / outer_oof_metrics.csv
    prediction_and_error_correlations.csv
    prediction_and_error_correlations_by_fold.csv
    summary.xlsx / interpretation.json
    *.png                            比較・ROC・PR・相関・係数の図
```

`inner_oof.npz` のPは `(n_dev,9,3)`、`write_counts` は `(n_dev,9)` で全部1であることを検査します。外側のQは `(n_test,9,3)`、A/B/Cの確率は `(n_test,3,3)`。対応するID・モデル順・ラベル順も同じNPZに入ります。

内側モデル本体の保存は既定でOFFです。内側の予測、学習ID、設定、履歴は保存し、外側で使う全9モデル本体は必ず保存します。保存容量と学習時間を確保してください。ベース学習呼び出しは540回、メタLRは30本で、内部の二値学習・確率化・エポック選択はさらに加わります。

## 評価と考察の出力

主指標はMacro-F1、閾値0.5。Precision、Recall（Sensitivity）、Specificity、ROC-AUC、AP、Micro-F1、完全一致率、Hamming Loss、Brier、Log Loss、活性別TP／FP／FN／TN等を保存します。APはAverage Precisionであり、PR曲線の台形積分とは区別します。

`mean_sd.csv` は外側foldの平均・標本SD（ddof=1）・最小・最大・有効fold数。`paired_summary.csv` は同じfoldのB−AとC−Bの平均・SD・正負・同点数です。SDを信頼区間とは呼びません。fold間の学習データは重なるので、独立した10実験とする単純な有意差検定は行いません。

全Outer OOFを結合して再計算した指標は別に保存します。AUC／APは正解が1種類しかない場合にNA、F1等の0除算は0。モデル間のPearson／Spearman相関と誤判定Jaccardは、同じQからfold別・全体別に計算します。定数予測の相関や空の誤り集合のJaccardはNAです。メタ係数・切片の図では、未選択モデルを空欄で示します。係数を因果的な寄与とは解釈しません。

## 補助分析

長さのみの固定LR分類器は同じ外側IDで評価します。取得元別の指標は全10fold完了後のOuter OOFから集計します。補助分析によってA/B/Cを選び直しません。

```bash
python run_diagnostics.py --run-dir results_multi_label/20261201
```

出力は `analyses_multi_label/20261201/length_and_sources/`。学習前でも、prepare済みの分割だけを使って長さ分類器を評価できます。

```bash
python run_diagnostics.py --run-dir results_multi_label/20261201 --tasks length --analysis-id length_only
```

取得元グループは複数に属する場合があります。取得元はラベルの作成にも関係するため、取得元別の成績を独立した新規データの検証とは扱いません。

類似配列の追加検証では、クラスタの作り方・identity・coverage・coverageの定義・ツール版・コマンドを事前に決め、`sample_id,cluster_id` のCSVを用意してください。`dataset.csv` の全採用IDを1回ずつ含めます。テンプレートのnullをすべて埋めてから、別runで実行します。

```bash
python run_nested.py --config configs/cluster_validation.example.yaml --run-id cluster_protocol01 --stage prepare
```

クラスタ全体のORラベルを層化し、同じクラスタが外側・内側の学習と検証にまたがらないことを確認します。クラスタサイズにより9:1からずれ得ます。閾値が未指定のため、今回クラスタ作成自体は実行していません。真に新しい外部データの検証と、研究後の運用モデル作成も別作業です。

## 中断・再開

各工程の完了ハッシュを検査します。内側OOF・構成選択・メタLR・全データ再学習が完了していれば、外側予測で中断しても学習せず再開します。完了済みファイルの改変や破損を検出した場合は停止します。

`.run.lock` は同じrunへの同時書込を防ぎます。強制終了後に残った場合は、そのrunの処理が動いていないことを確認してから削除します。

## 今回の検証と実験ログ

コードの動作確認は合成データで行い、実データではprepareによる照合と分割の確認を行いました。新計画の実測性能は、本学習を実行した後に記録します。[実験ログ一覧](experiment_logs_multi_label/README.md) を参照してください。
