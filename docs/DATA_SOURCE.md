# 研究数据来源

UCI Machine Learning Repository 的 **Diabetes 130-US Hospitals for Years 1999–2008**。页面记录 1999–2008 年 130 家美国医院及综合医疗网络的 101,766 条住院记录。独立患者数待授权后按 `patient_nbr` 核算。来源页面列出 `encounter_id`、`patient_nbr`、年龄段、种族、性别、入院类别、出院去向和住院天数等变量。UCI 标注存在缺失值，且年龄、性别和种族属于敏感字段。数据许可为 CC BY 4.0。仅核对了官方页面元数据。[UCI 数据页](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008)

Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999–2008* [Dataset]. UCI Machine Learning Repository. [DOI 10.24432/C5230J](https://doi.org/10.24432/C5230J)

数据集适合研究按住院预测数据来源所记录的早期再入院。原始抽样条件、记录年代、结局覆盖和跨机构可观察性需要审查。既往医疗实践与当前部署场景的差异限制外推。

## Phase 1 实施记录

正式下载及只读审计由 `scripts/acquire_uci.py` 和 `scripts/audit_uci.py` 执行。精确归档链接、许可、文件哈希、真实记录数、词法缺失与编码审计见本地 `outputs/phase01/`。所有队列规则仍为候选。 [复现流程](PHASE01_AUDIT.md)

## Phase 0 时拟定的 Phase 1 计划

研究者明确授权后，从官方入口取得原始归档与映射表，登记下载日期、来源、许可和 SHA-256，将原始对象区隔保存。审计字段字典、数据类型、编号唯一性、患者重复、缺失与异常编码、标签分布、结局定义及出院时可获得性。提交数据审计和候选处理规则后，再等待队列构建授权。
