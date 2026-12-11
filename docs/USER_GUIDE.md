# 使用指南

1. 在桌面打开 **Medical AI Lab**。浏览器访问 [本地工作台](http://127.0.0.1:8502)。侧栏可选择语言，Streamlit 设置可选择浅色或深色。
2. 在 **Data Explorer** 查看合成数据、字段缺失和标签分布。报告和页面以 **SYNTHETIC DATA — TECHNICAL VERIFICATION ONLY** 标识合成结果。
3. 在 **Model Training** 选模型、设备和线程。查看实际配置和 SHA-256，确认后运行 **Run Synthetic Smoke Test**。需要时点击刷新，作业日志在本页或实验管理查看。
4. 在 **Model Evaluation** 或 **Explainable AI** 切换已完成运行。报告页面提供合成评估的 CSV、JSON 以及已生成的图。Risk Assessment 是研究原型，界面保留带范围约束的模拟输入。
5. 使用 `scripts/stop_app.ps1` 关闭已登记的项目实例。当 8502 被其他程序占用时，启动器会报错并保留现有进程。

正式队列等待 Phase 2 授权。正式训练、密封测试及风险输出在 Phase 0 保持锁定。
