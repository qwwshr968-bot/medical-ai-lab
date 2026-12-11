# Medical AI Lab

臨床データ科学・インテリジェント医療研究ワークベンチ
Independent Research Project 002 · Baseline 001

Phase 0 では、ローカル Streamlit アプリ、合成データによる技術検証、実行記録を提供します。正式なデータ取得、コホート構築、学習、封印テストには段階ごとの承認が必要です。

Phase 1 では、検証済みの UCI 公式データと読み取り専用の記述監査を追加しました。正式なコホート確定、分割、モデル操作は承認待ちです。 [監査手順](docs/PHASE01_AUDIT.md) · [ローカル Phase 1 報告](outputs/PHASE01_REPORT.md)

## 起動と検証

デスクトップの **Medical AI Lab**、または [起動スクリプト](scripts/launch_app.bat) を開くと、[ローカルのワークベンチ](http://127.0.0.1:8502) を利用できます。サイドバーから English、简体中文、日本語を選択できます。

```powershell
& .\scripts\stop_app.ps1
.\.venv\Scripts\python.exe scripts/verify_environment.py
.\.venv\Scripts\python.exe scripts/smoke_test.py --synthetic
.\.venv\Scripts\python.exe scripts/run_tests.py
```

[Phase 0 報告](outputs/PHASE00_REPORT.md) · [利用ガイド](docs/USER_GUIDE.md) · [環境の再現](docs/REPRODUCIBILITY.md) · [研究計画案](docs/RESEARCH_PROTOCOL_DRAFT.md) · [English](README.md) · [简体中文](README_CN.md)
