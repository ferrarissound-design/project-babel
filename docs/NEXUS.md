# NEXUS — BABEL の手動比較

リポジトリ直下で実行する。既存の experiment ワークフローを使い、手動の nexus モードだけで比較する。quick / full の処理と push 時の quick は従来どおり。既定ブランチに未反映の間は次のように対象ブランチを明示する。

```sh
gh workflow run experiment.yml --ref codex/nexus-babel-pilot -f mode=nexus
gh run list --workflow experiment.yml --branch codex/nexus-babel-pilot --limit 3
# 上で確認した実行番号を RUN_ID に指定する
gh run watch "$RUN_ID" --exit-status
gh run download "$RUN_ID" -n comparison -D "out/$RUN_ID"
python -m nexus summary "out/$RUN_ID"
```

- 既存の `babel.experiments.run.run_one` で E1_main の標準 A/B/C × KES/UMB/SOT × 開発シード 0〜3 を実行。生成、解読、採点を含む。評価用シードは使わない。
- 直列1ジョブの完了後、matrix で各9件を4ジョブに割り当てる。集計1ジョブを加え計6ジョブ。各10分で打ち切る。同時実行枠不足で4件重ならなければ four_way_overlap_s は0になる。
- 各 JSON に採点と予測ダイジェストを保存。集計は順序を含め全タスクの識別子と成功、リビジョン、Python、予測ダイジェストと指標の一致を要求する。失敗時は個別の nexus-* 成果物とログを確認する。再試行は全体を手動で実行し直す。
- 成功時は Actions の Summary に計測値、comparison に5件の結果、jobs.json と summary.json が残る。成果物の保持は1日。公開されるため秘密情報や非公開データは投入しない。
- [Actions 料金](https://docs.github.com/en/billing/concepts/product-billing/github-actions)に基づき公開リポジトリの標準 ubuntu-24.04 に限定。非公開では比較をスキップする。目的は当該リポジトリのコード検証に限定し、任意コマンド、常駐処理、外部アカウント作成、課金設定変更は行わない。

## 計測値

- elapsed_s は単調時計で測った実験区間。cpu_pct は同区間のプロセスCPU秒 ÷ 経過秒 × 100（論理1コアが100%）。peak_rss_mib は Linux での Python プロセスの起動から計測までの最大常駐メモリ。4件のピーク合計は同時使用量の上限であり、VM 全体の消費量は含まない。
- parallel_span_s は各ホストの開始時刻と経過秒から求めた最初の開始〜最後の終了。ホスト間の時計差を含みうる。speedup は直列時間 ÷ parallel_span_s。queue_s は GitHub Jobs API の created_at から started_at まで（秒精度）。依存ジョブの完了待ちは除く。環境準備・転送込みの比較には jobs.json の各群最初の created_at と最後の completed_at を使う。

## 将来の実行先

実行先の選択、転送と認証はワークフロー、計測と照合は Linux 向けの Python モジュールに分離した。許可済みサーバーを使う場合は管理者が実行先を許可リストに固定し、信頼した同一コミット、同じ Python、PYTHONHASHSEED=0 と GITHUB_SHA を用意する。リポジトリ直下で `python -m nexus seed-0 out/nexus` のように実行し、同名 JSON を回収する。外部スケジューラは jobs.json の jobs 配列へ name、created_at、started_at、completed_at（UTC）を変換し、時計同期を確認する。公開リポジトリの未審査コードを外部ホストで実行しない。現段階では外部ホスト接続は実装・有効化していない。

## 第1回の実測

[Actions 50010324634](https://github.com/ferrarissound-design/project-babel/actions/runs/50010324634)（7eced3c、Python 3.13.18）で36件すべて一致。[集計JSON](../results/nexus/50010324634/summary.json) と[各ジョブの記録](../results/nexus/50010324634/)を保存した。成果物を再集計し、summary.json のバイト一致を確認した。

| 実行 | 実験秒 | 待機秒 | CPU % | 最大 RSS MiB |
|---|---:|---:|---:|---:|
| 直列 | 84.19 | 2 | 99.98 | 37.84 |
| seed-0 | 23.09 | 2 | 99.91 | 35.70 |
| seed-1 | 35.73 | 2 | 99.88 | 35.84 |
| seed-2 | 31.32 | 2 | 99.96 | 37.50 |
| seed-3 | 17.81 | 3 | 99.76 | 35.60 |

4並列の実験区間は36.87秒で2.28倍。4件同時の区間は15.36秒。ピーク合計の上限は144.65 MiB。待機・準備・成果物の送信を含めた各群の経過時間は94秒と48秒（1.96倍）。直列と並列を順番に実行し、集計まで含めたワークフロー全体は158秒。jobs.json は集計の途中で取得するため aggregate の完了時刻は null になる。

公開標準ランナーの計算料金は料金規定上0米ドル。成果物6個は計36,690バイト程度、保持設定1日。請求書の確認は行っていない。1回の比較であり、シードごとの負荷やホスト性能、起動時間の差を含む。手元のPCとの速度差は未測定。
