# research825 ペプチド活性予測

抗酸化・抗菌・毒性の3活性を予測するマルチラベル研究です。現在のコードは2026年11月30日の研究計画に対応しています。プロジェクトの案内は、このREADMEにまとめています。

## 最初に読む資料

| 読みたいこと | 資料 |
|---|---|
| 実行する順番、入力・処理・出力、結果の確認方法 | [実行マニュアル（Word）](manuals_multi_label/2026-12-07_execution_manual.docx) |
| 同じマニュアルをテキストで読む | [実行マニュアル（テキスト）](manuals_multi_label/2026-12-07_execution_manual.md) |
| モデル、設定、指標、保存形式、再開方法の詳細 | [技術仕様](manuals_multi_label/technical_reference.md) |

## 実行する入口

研究フォルダ直下で実行します。必要なライブラリは、使用するPython環境に一度インストールします。

```bash
python -m pip install -r requirements_multi_label.txt
```

データ整理と分割を保存してから、同じ実験名で学習・外側検証・集計を実行します。`20261207`は実験名の例です。入力・設定・学習コードなどを変える場合は、新しい実験名を使います。

```bash
python run_nested.py --config config.yaml --run-id 20261207 --stage prepare
python run_nested.py --config config.yaml --run-id 20261207
```

結果は`results_multi_label/20261207/`に保存され、全10fold完了後に`summary/summary.xlsx`が作られます。各外側foldで約90％を開発用、約10％を検証用とし、開発用の内側5-foldで構成を選びます。A＝最良単独、B＝最良複数モデルの確率平均、C＝Bと同じ構成のStacking＋LRを比較します。固定の追加ホールドアウトは置きません。

全10fold完了後、長さと取得元の補助分析を行う場合は次を実行します。

```bash
python run_diagnostics.py --run-dir results_multi_label/20261207
```

## ファイルとフォルダの役割

| 場所 | 内容 |
|---|---|
| `run_nested.py` | 主実験の入口。分割、学習、外側検証、集計を実行 |
| `run_diagnostics.py` | 長さのみの分類器と取得元別の補助分析 |
| `ESM-2.py` | 共通の特徴量抽出コード。通常は抽出済みデータを利用 |
| `config.yaml` | 主実験の入力先、分割数、閾値、モデル順など |
| `configs/` | 9モデルのパラメータ、補助分析設定、クラスタ分割の例 |
| `multi_label_pipeline/` | データ処理、モデル、OOF、アンサンブル、評価の内部コード |
| `requirements_multi_label.txt` | 必要なライブラリと版 |
| `tests_multi_label/` | コードの動作を確認する自動テスト |
| `data/` | 元CSV・FASTAとESM特徴量。下表参照 |
| `results_multi_label/<run-id>/` | 実験ごとの分割、学習済みモデル、予測、評価結果 |
| `analyses_multi_label/<run-id>/` | 補助分析を実行したときの出力先 |
| `manuals_multi_label/` | 実行マニュアル、技術仕様、参考図 |
| `experiment_logs_multi_label/<日付>/` | 日付ごとの実験ログ、実装対応、検証記録 |
| `git.py` | research825を対象にGitのadd・commit・pushを行う補助ツール |

`git.py`は研究処理とは別の補助ツールです。実行内容だけ確認する場合は`python git.py --dry-run`を使います。スクリプトとGitリポジトリのルートが一致しない場合は停止します。

### データの場所

| データ | 保存先 |
|---|---|
| 抗酸化・抗菌・毒性の元データ | `data/antioxidant_peptides.csv`、`data/naturalAMPs_APD2024a.csv`、`data/poisonous.csv` |
| 元FASTAと毒性の元CSV | `data/naturalAMPs_APD2024a.fasta`、`data/pos_train_pos.csv`、`data/pos_train_neg.csv` |
| ESM-2 650Mの抽出済み特徴量 | `data/multi_label/multi_label_esm2_650M.npz` |
| 抽出条件と除外一覧 | 同じフォルダの`.metadata.json`、`.skipped.csv` |
| 特徴量のバックアップ | `data/multi_label/backups/` |

現在の学習コードは、元CSVからラベルを作り直し、配列文字列でNPZの特徴量Xを対応させます。NPZの旧ラベルyをそのまま教師に使いません。共通の`ESM-2.py`で別途抽出する場合は、`--input`で入力CSVを指定します。

## 実験記録

| 日付 | 実験ログ | 実装・検証の記録 |
|---|---|---|
| 2026-12-01 | [Word](experiment_logs_multi_label/2026-12-01/2026-12-01_experiment_log.docx)、[テキスト](experiment_logs_multi_label/2026-12-01/2026-12-01_experiment_log.md) | [11月30日計画との対応](experiment_logs_multi_label/2026-12-01/2026-12-01_new_plan_implementation.md)、[数値・ハッシュ・実行状況](experiment_logs_multi_label/2026-12-01/2026-12-01_implementation_evidence.json) |
| 2026-11-27 | [Word](experiment_logs_multi_label/2026-11-27/2026-11-27_experiment_log.docx)、[テキスト](experiment_logs_multi_label/2026-11-27/2026-11-27_experiment_log.md) | [新計画との対応](experiment_logs_multi_label/2026-11-27/2026-11-27_new_plan_implementation.md)、[数値とハッシュ](experiment_logs_multi_label/2026-11-27/2026-11-27_implementation_evidence.json) |

12月1日の動作確認記録は、同日のフォルダの[自動テスト結果](experiment_logs_multi_label/2026-12-01/validation/2026-12-01_unittest.txt)と[実9モデルの保存・再開検査](experiment_logs_multi_label/2026-12-01/validation/2026-12-01_native_smoke.json)です。ログには当時のファイル名・パスも記載されています。

## 過去版の保管

さらに前の学習用データ、コード、モデル、結果、分析資料、報告書は、プロジェクトの一つ上の[multi-lable(before)](<../multi-lable(before)/README.md>)に保管されています。移動対応と保存確認は、そのフォルダのREADMEと`ARCHIVE_MANIFEST.json`を参照してください。旧統合入力は`../multi-lable(before)/data/multi-label.csv`です。

現在の学習では使用しない旧コードの複製`code_history/`は、2026年12月8日に削除しました。過去の実験ログにある同フォルダの記載は、当時の保存状況を表しています。

## 2026年12月7日の整理

| 以前の場所 | 現在の場所・扱い |
|---|---|
| ルートの`README_multi_label.md` | `manuals_multi_label/technical_reference.md`に移動・改名 |
| `manuals_multi_label/README.md` | このREADMEの「最初に読む資料」に統合 |
| `experiment_logs_multi_label/README.md` | このREADMEの「実験記録」に統合 |
| `experiment_logs_multi_label/`直下のログ・資料 | 同フォルダ内の日付別フォルダへ移動 |
| 実験ログの`figures/`、`validation/` | `experiment_logs_multi_label/2026-12-01/`の中へ移動 |
| ルートの`git.py` | いったん`tools/git_sync.py`へ移動。12月8日に直下の`git.py`として対象パスを修正 |

現行の学習コード、設定、元データ、ESM特徴量、実験結果は、既存の参照先を維持しています。
