# main対応版の開始・移行手順

このZIPは、MERO-BPのC++/Python実装用の設計、段階別英文プロンプト、build scaffold、固定した数値仕様と小規模の参照データです。統合後の qec-decoder-sim/main を監査し、クラスタのメモリ・I/O・再開コストに対応する設計を追加しました。

参照commitは `ab548e71034f02f7458d0dd035e20768a6c8b319` です。mainを無条件に追従せず、このcommitをinstallします。MEROの更新式、default parameter、元のgolden fixtureは変更していません。

## 新しいrepositoryで始める場合

1. ZIPを展開し、`mero-bp/` をVSCodeで開きます。
2. `python scripts/validate_setup.py --verify-delivery` を実行します。
3. `START_PROMPT.txt` の全文をCodexに渡します。親agentが子agentに実装・独立テスト・監査を分担し、各phaseのgate後にcommit/pushします。push先は意図するMERO用remoteを指定します。
4. 再開時は `prompts/RESUME.md` を使います。結果はSTATUS、module文書、phase evidenceに残します。

この初期scaffoldにC++本体はまだありません。CMakeは実装前には意図的に停止し、setupの整合性検証をdecoderのunit test成功と扱わない構成です。

## 既に実装を進めている場合

このZIPを既存repositoryへ丸ごと上書きせず、別フォルダへ展開し、`UPGRADE_PROMPT.txt` をCodexへ渡します。親agentは既存コード、STATUS、完了済みphase、テスト、Git履歴を維持して差分を統合します。詳細は `docs/migration_main.md` にあります。

## クラスタ設計

`docs/cluster_audit.md` にmainの監査結果があります。task/IPC/writer bufferは制限されていますが、外部decoderのモデルメモリ見積もりは汎用値であり、再開時は全保存rowを検証します。全pointの事前準備と旧解析例の全shot配列も、大規模化時のメモリ要因です。

`docs/cluster_execution.md` と `docs/memory_budget.md` では1 point・1 view・1 caseを基本単位とし、実測workerピークからprocess数を決め、独立seedの有限shot replicaに分割します。Native adapterは get_detail=False とし、公開APIのdetail出力や非連続配列変換にはbyte上限とchunk iteratorを設けます。耐久保存、hash、lock、coverage検証は維持します。

`configs/cluster_surface.yaml` と `configs/cluster_bb72.yaml` はmainのschemaで検証した設定例です。8 CPUs、8 GiB、task 256、microbatch 32は調整開始値であり、実測済みの推奨設定ではありません。例のresource profileも未実測と明示しています。

```sh
python scripts/plan_cluster.py configs/cluster_budget.example.json
```

独立replicaのYAMLとmanifestは、pinned simulatorをinstallした環境で次のように準備できます。このcommandはsimulationやjob submissionを実行しません。

```sh
python scripts/make_cluster_configs.py configs/cluster_bb72.yaml --output-dir artifacts/campaign_configs/bb72_p003 --durable-root /path/to/persistent/mero/bb72_p003 --total-shots 1000000 --shots-per-replica 100000 --base-seed 20261203 --first-replica 0
```

保存先を実際の永続領域へ変更してください。同じbase seedで追加データを作る場合、次の未使用indexを --first-replica に指定します。同じindexを新しいフォルダで再利用すると物理サンプルを重複生成するため、集計側でもsample identityを検査します。異なるdecoderの比較で同じseedを使う場合はpaired sampleとして扱います。

## 検証と最終目標

`docs/cluster_test_matrix.md` にallocation、process/thread数、backpressure、中断/再開、storage、streaming集計、offline wheelの検証項目があります。作成時に実行したnative infrastructureの検証と、今後実装するMERO本体の検証は別に記録しています。

最終目標はMERO側からsimulatorをimportして標準surface codeとBB72のsmoke実験を行い、実データからrsmfのPDF/PNGを出すことです。大規模campaignを自動で追加実行する指示にはしていません。親agentは実装・テスト・資源測定・図を提示し、AWAITING_USER_ACCEPTANCEの状態で確認を待ちます。
