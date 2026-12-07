# research825 ペプチド活性予測

2026年11月30日の最新計画に基づき、Outer 10-fold × Inner 5-foldのmulti-label実験を実装しています。旧実験は別フォルダに保管しています。

## 新しい実験

操作を最初から確認する場合は、[日本語マニュアル Word版](manuals_multi_label/2026-12-07_execution_manual.docx) または [テキスト版](manuals_multi_label/2026-12-07_execution_manual.md) を参照してください。

実行の入口は `run_nested.py`、設定は `config.yaml` です。手順と保存ファイルは [README_multi_label.md](README_multi_label.md) を参照してください。

```bash
python -m pip install -r requirements_multi_label.txt
python run_nested.py --config config.yaml --run-id 20261201 --stage prepare
python run_nested.py --config config.yaml --run-id 20261201 --outer-folds 1
python run_nested.py --config config.yaml --run-id 20261201
```

全9モデル本体・前処理を外側予測の前に保存・凍結し、再読込後の予測一致と予測前後の不変性を確認します。モデルごとの全設定は `configs/model_params.yaml` にまとめました。

各外側foldで、A＝最良単独、B＝最良複数モデル平均、C＝Bと同じ構成のStackingを比較します。固定の追加ホールドアウトは置かず、全10fold完了後に平均・標本SD・対応差・Outer OOFを集計します。

## 変更前の実験

旧学習用データ、9モデルのコード、CV・Nested CV・ensemble・最終テストの結果、分析資料、Word報告書、テストは [multi-lable(before)](<../multi-lable(before)/README.md>) にあります。現在はプロジェクトの一つ上のフォルダに保管されています。

旧実験の実行方法と移動対応は保管先のREADMEを、ファイルの保存確認は `ARCHIVE_MANIFEST.json` を参照してください。

## 継続利用するもの

| 内容 | 保存先 |
|---|---|
| 元の活性別データ | `data/antioxidant_peptides.csv`、`data/naturalAMPs_APD2024a.csv`、`data/poisonous.csv` |
| 元のFASTAと毒性の元CSV | `data/naturalAMPs_APD2024a.fasta`、`data/pos_train_pos.csv`、`data/pos_train_neg.csv` |
| 共通の特徴量抽出コード | `ESM-2.py` |
| ESM-2 650Mのencoding済みデータ | `data/multi_label/multi_label_esm2_650M.npz` |
| encodingの条件・除外一覧 | `data/multi_label/multi_label_esm2_650M.metadata.json`、`data/multi_label/multi_label_esm2_650M.skipped.csv` |
| encodingのバックアップ | `data/multi_label/backups/` |
| 以前から共有する旧特徴量 | `data/multi_class/` |
| Git操作用コード | `git.py` |

旧 `data/multi-label.csv` と旧分割JSONは保管先へ移動しました。共通 `ESM-2.py` を使う場合は `--input` で入力を指定します。旧入力の場所は `../multi-lable(before)/data/multi-label.csv` です。

NPZのXは配列の特徴量ですが、yには旧ラベルが保存されています。新しいラベルや配列順で使用するときは、それらを照合する必要があります。

## コードと記録の管理

11月27日時点のコードは `code_history/20261127/` に保存しています。今回のコード・保存形式との違いは [実行ガイド](README_multi_label.md) に記載しています。長さ・取得元の補助分析は `run_diagnostics.py` から別フォルダへ出力します。作業記録は [実験ログ一覧](experiment_logs_multi_label/README.md) に保存します。
