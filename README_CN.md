# Medical AI Lab

临床数据科学与智能医疗研究工作台
Independent Research Project 002 · Baseline 001

Phase 0 交付本地 Streamlit 工作台、命令行合成验证及实验审计记录。正式数据获取、队列构建、训练和密封测试须分阶段授权。

Phase 1 已获取并核验 UCI 官方发布数据，可在工作台查询全库审计及候选纳排规则。正式队列、分区与模型操作等待授权。 [审计复现流程](docs/PHASE01_AUDIT.md) · [本地 Phase 1 报告](outputs/PHASE01_REPORT.md)

## 启动与验证

双击桌面上的 **Medical AI Lab** 或 [启动脚本](scripts/launch_app.bat)，访问 [本地工作台](http://127.0.0.1:8502)。侧栏可选择 English、简体中文或日本語。

```powershell
& .\scripts\stop_app.ps1
.\.venv\Scripts\python.exe scripts/verify_environment.py
.\.venv\Scripts\python.exe scripts/smoke_test.py --synthetic
.\.venv\Scripts\python.exe scripts/run_tests.py
```

[Phase 0 报告](outputs/PHASE00_REPORT.md) · [使用指南](docs/USER_GUIDE.md) · [环境复现](docs/REPRODUCIBILITY.md) · [协议草案](docs/RESEARCH_PROTOCOL_DRAFT.md) · [English](README.md) · [日本語](README_JP.md)
