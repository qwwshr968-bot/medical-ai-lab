"""Verify Phase 3 and publish the reports and independent audit package."""
import re
import subprocess
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    from medical_ai_lab.clinical_features import PREP, fit_development, schema
    from medical_ai_lab.core import OUTPUTS, ROOT, write_json
    from medical_ai_lab.partition import PHASE03, SPLIT, read_json, verify_lineage, verify_split
    from medical_ai_lab.resumable import HOME, inventory, verify_run
    from medical_ai_lab.uci_reports import md_table
    from medical_ai_lab.uci_source import sha256

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, encoding="utf-8").strip()

    def doc(filename, title, content):
        (PHASE03 / f"{filename}.md").write_text(
            f"# {title}\n\nBaseline 001 · Phase 3\n\n{content.strip()}\n", encoding="utf-8")

    head = git("rev-parse", "HEAD")
    if git("status", "--porcelain") or git("remote") or git("ls-files", "--", "data", "outputs"):
        raise ValueError("Git scope or working tree integrity failure")
    for entry in read_json(PHASE03 / "phase02-snapshot.json"):
        if sha256(ROOT / entry["path"]) != entry["sha256"]:
            raise ValueError(f"Historical file altered: {entry['path']}")
    if read_json(PHASE03 / "prior-before.json") != read_json(PHASE03 / "prior-after.json"):
        raise ValueError("Previous imaging repository changed")
    lineage = verify_lineage()
    lock = verify_split(parent=lineage)
    prep = fit_development()
    assert prep == read_json(PHASE03 / "PREPROCESSING_SUMMARY.json")
    counts = read_json(PHASE03 / "SPLIT_SUMMARY.json")
    folds = read_json(PHASE03 / "CV_SUMMARY.json")["folds"]
    icd = read_json(PHASE03 / "ICD_MAPPING_COVERAGE.json")
    recovery = read_json(PHASE03 / "CHECKPOINT_VALIDATION.json")
    suite = read_json(PHASE03 / "test_evidence" / "pytest-summary.json")
    test_log = (PHASE03 / "test_evidence" / "pytest.log").read_text(encoding="utf-8")
    covered = re.search(r"^TOTAL\s+\d+\s+\d+\s+(\d+)%", test_log, flags=re.MULTILINE)
    if not covered or suite["exit_code"] or suite["skipped"]:
        raise ValueError("Incomplete test evidence")
    coverage = int(covered[1])
    browser = read_json(PHASE03 / "UI_PREVIEW" / "browser-check.json")
    for name in browser["screenshots"]:
        with Image.open(PHASE03 / "UI_PREVIEW" / name) as image:
            image.verify()
    run = recovery["full_synthetic_run"]["run"]
    run_record, _ = verify_run(HOME, run)
    tasks, attempts = inventory(run=run)
    assert len(tasks) == 17 and all(t["state"] == "Completed" for t in tasks)
    assert set(recovery["J_cv_resume"]["fold_max_abs_differences"]) == {0}
    assert recovery["I_windows_sharing_violation"]["executed"]
    cfg = schema()
    feature_names = cfg["numeric"] + cfg["categorical"]
    encoded = prep["pipelines"][0]["output_features"]
    b = recovery["xgboost_round_probe"]
    diff = b["row_subsampling"]["max_abs_prediction_difference"]
    lock_sha = sha256(SPLIT / "SPLIT_LOCK.json")
    amounts = md_table(("集合", "住院", "患者", "阳性", "事件率"), (
        ("Test（封存）" if k == "test" else k.title(), f"{counts[k]['records']:,}", f"{counts[k]['patients']:,}",
         f"{counts[k]['positive']:,}", f"{counts[k]['event_rate']:.4%}") for k in ("train", "validation", "test")
    ))
    cv_table = md_table(("折", "拟合记录 / 患者 / 阳性 / 阴性", "折内验证记录 / 患者 / 阳性 / 阴性",
                         "折内验证事件率", "患者 / 住院交集"), (
        (f["fold"], "/".join(str(f["fit"][k]) for k in ("records", "patients", "positive", "negative")),
         "/".join(str(f["within_fold_validation"][k]) for k in ("records", "patients", "positive", "negative")),
         f"{f['within_fold_validation']['event_rate']:.4%}",
         f"{f['patient_overlap']}/{f['encounter_overlap']}") for f in folds
    ))
    icd_rows = []
    for key, groups in icd.items():
        missing = groups.get("Missing diagnosis", 0)
        unresolved = groups.get("Unresolved diagnosis code", 0)
        icd_rows.append((key, sum(groups.values()) - missing - unresolved, missing, unresolved))
    icd_table = md_table(("Train 诊断位置", "可靠宽类", "原始缺失", "未解析"), icd_rows)
    doc("01_PHASE03_DECISION_RECORD", "已批准 Phase 3 决策", """
2026-12-10 起执行研究负责人授权。患者级 70/15/15，种子 42，预测单位为 encounter_id，分组单位为 patient_nbr。训练内五折 StratifiedGroupKFold，shuffle=True。Weight、Payer code、Race 排除，专科缺失单独编码，ICD 宽类保守验证。AP 主指标、AUROC 次指标，自然类别比例、不默认 SMOTE；后续对照只在训练内做类别加权。正式训练前需 Cursor 独立审计。 [决策 YAML](phase03_decisions.yaml)
""")
    doc("02_COHORT_INTEGRITY_REPORT", "冻结队列与 S1 核对", f"""
原始归档、CSV、映射、队列配置、队列锁和各载荷逐项验证。90,374 次住院、64,641 患者、10,070 阳性，通过键唯一性及标签一致性。冻结前重放已批准纳排并逐列核对原队列，保持原文件。队列 SHA-256 `{lineage['cohort_sha256']}`，映射 `{lineage['mapping_sha256']}`，配置 `{lineage['cohort_config_sha256']}`。S1 成员与主队列相同，无明确可恢复纳入的普通 Unknown/Not Available。
""")
    doc("03_PATIENT_SPLIT_REPORT", "患者级分区", f"""
将患者按任次早期事件与合格住院次数档（1、2、3–4、5+）联合分层，稳定排序后两次分层随机分配，均用种子 42。源行倒序复算一致。患者比例为目标，住院级事件率允许自然小幅差异。患者与住院交集为 0，三组覆盖完整。

{amounts}

锁 SHA-256 `{lock_sha}`，构建版本 `{lock['git_source']}`。各集合无信息 AP 参考即事件率。 [分区汇总](SPLIT_SUMMARY.json) · [文件 SHA-256](SPLIT_SHA256.json)
""")
    doc("04_GROUPED_CV_REPORT", "训练内五折", f"""
StratifiedGroupKFold，shuffle=True，种子 42，y 用正式二分类，groups 用 patient_nbr。仅使用训练集，每行恰好一次折内验证。CV 清单 SHA-256 `{lock['files']['manifests/TRAIN_CV_MANIFEST.parquet']}`。两个外部集合完全隔离。

{cv_table}
""")
    doc("05_TEST_SEALING_REPORT", "测试集封存和边界", """
Test 位于 split_v1/test_sealed。本地应用只显示获准的分区汇总。开发读器固定位置、限定操作、检查文件哈希并拒绝路径重定向；外部 Validation 只可 transform。Test 校验读取字节用于 SHA-256，不解码病例。历史真实病例预览和旧全队列重新审计入口关闭。Phase 1/2 已查看的总体历史报告仍可回顾。当前为受信任本机的应用软件隔离，系统所有者仍可直接访问本地文件。模型、变换、校准和协议锁定后，解封仍需授权。
""")
    doc("06_FEATURE_ENGINEERING_REPORT", "锁定特征及泄漏控制", f"""
主模型共 {len(feature_names)} 个字段。{', '.join(feature_names)}。

两个 ID、两种结果标签、出院去向及其代理、队列、分区、折、全库患者累计记录次数、Weight、Payer code、Race 均排除。年龄保留区间，性别按来源处理，种族另存公平性元数据。入院代码依据官方映射，既往利用来自来源前一年。化验及用药用本次住院观测定义，出院时点可获得性须在部署前审查。诊断编码、诊断次数及非实验室程序次数暂缓，因最终编码时点不可确认。 [字段注册表](FEATURE_REGISTRY.csv) · [锁定规则](FEATURE_SCHEMA.yaml)
""")
    doc("07_ICD_MAPPING_REPORT", "ICD-9-CM 候选宽类", f"""
以原论文 Table 2 区间和 FY2009 2008-10-01 版 ICD-9-CM 历史说明为依据。完整逐码词表未重新取得。范围外、无充分临床依据的 V/E 和短码保持未解析，不补零、不猜小数点。位置分开并保持原始字符串。以下仅为训练集统计和宽类证据，未证实逐码含义及每次住院的编码版本。宽类留作候选，时点待核，不进入主预处理器。

{icd_table}

[规则](ICD_GROUPING_RULES.yaml) · [未解析](tables/TRAIN_UNRESOLVED_ICD.csv) · [论文 Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC3996476/#tab2) · [CDC 历史说明](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/ICD9-CM/2008/Readme09.txt)
""")
    doc("08_PREPROCESSING_REPORT", "训练专用预处理", f"""
{len(prep['pipelines'])} 个仅包含变换器的 Pipeline。Logistic、RF、XGBoost 各做一套全训练拟合及五套独立折内训练拟合。全 Train 从 {len(feature_names)} 个变量编码为 {encoded} 列 CSR；各折数量见 JSON。外部 Validation 只 transform；折内验证只用本折变换器。Test 未 transform。每个拟合独立学习中位数及 OHE 词表，Logistic 另拟合均值和尺度。RF 不缩放。XGBoost 使用 OHE、CSR 和显式数值零。None 是未检测，与已测正常、异常及词法缺失区分；未见类别为该变量全零 OHE 块，未启用稀有类别合并。

Phase 3 已验证合成 CPU 分类器路径。Phase 0 有 CUDA 基线；最终输入的 GPU 训练和推理待后续确认。特征规则 SHA-256 `{prep['feature_rules_sha256']}`。 [预处理摘要](PREPROCESSING_SUMMARY.json)
""")
    doc("09_DEVELOPMENT_STATISTICS_REPORT", "训练集探索性统计", f"""
仅分析 Train {counts['train']['records']:,} 次住院。总体及出口标签分组的描述性 Table 1，字段缺失与分布，Cohen 型标准化均值差（两组样本方差等权平均的平方根作分母），及数值 Spearman 冗余。分母是各组住院数，不推断患者聚类 P 值，不进行 OR、逐特征筛选、验证或测试集关联。 [训练 Table 1](tables/TRAIN_TABLE_1.csv) · [缺失](tables/TRAIN_MISSINGNESS.csv) · [SMD](tables/TRAIN_SMD.csv) · [冗余](tables/TRAIN_NUMERIC_SPEARMAN.csv)
""")
    doc("10_EVALUATION_PROTOCOL", "评价协议 v0.3", """
AP 用 sklearn average_precision_score，即召回增量加权精确率。AUROC 为次指标。另计划敏感度、特异度、Precision、F1、Brier、校准截距/斜率/曲线、DCA/净收益及 Precision@K/Recall@K。候选 Dummy、Logistic、RF、XGBoost 用同一患者分区及五折。模型选择依据训练集内部验证和独立 Validation。

拟用 2,000 次患者级 Bootstrap，种子 42，患者抽中多次保留整组住院重复权重；配对差值共用同一抽样。单类别为 AP/AUROC 无效，零分母记缺失，报告有效次数及 95% 百分位区间。超参数、K、校准、风险阈值和 DCA 范围待批准。 [研究协议](../../docs/RESEARCH_PROTOCOL_DRAFT.md)
""")
    doc("11_EXPERIMENT_ENGINE_ARCHITECTURE", "可恢复引擎", """
SQLite WAL/FULL 保存 Project、Experiment、Run、Task、Trial、Fold、Attempt 与 Parent Run。登记有效配置、设备、线程、随机种子、分区/特征规则哈希、软件与 Git、PID/创建时间/系统启动时间/心跳、原因和产物。写事务防止重复领取。临时目录关闭、fsync、文件哈希及原子发布后才提交 Completed，失效尝试保留。过程与 Streamlit 独立；暂停在当前任务结束后生效，取消阻止未完成任务继续调度。仅 CPU 合成任务获准，无临床分类器入口。
""")
    doc("12_CHECKPOINT_AND_RESUME_REPORT", "检查点及恢复粒度", f"""
完整 Logistic、RF、XGBoost Trial/Fold 成功产物保存模型和变换器。中断只重做未完成的任务，不依赖优化迭代或 warm_start。CPU 合成 5+7 轮 Booster 延续，确定性直方图最大差 {b['deterministic_hist']['max_abs_prediction_difference']:.8f}，行抽样最大差 {diff:.8f}，因此生产恢复路径只启用整折／整 Trial。Bootstrap 和 SHAP 按确定性批次、draw ID／样本清单和哈希恢复，输出空间为概率。合成运行 `{run}` 完成 {len(tasks)} 项，有效配置哈希 `{run_record['config_hash']}`。
""")
    doc("13_FAULT_INJECTION_TEST_REPORT", "故障注入验证", """
A–J 均实测。合成 XGBoost 拟合回调内终止专用子进程，整折恢复与连续预测最大差值均为 0。半写入不会发布，损坏检查点失效后只重算该折，配置/分区漂移拒绝，重复启动保持一个活跃租约。Windows 真实独占句柄造成 3 次有界失败并保留上一完整文件，释放后重试成功。暂停、恢复与取消经过后台测试。工作进程及 Streamlit 重启后重新读取注册信息；没有重启操作系统或测试断电。 [机器证据](CHECKPOINT_VALIDATION.json) · [原始故障日志](recovery.log)
""")
    doc("14_TEST_REPORT", "自动化测试结果", f"""
**{suite['passed']} 项通过，{suite['failures']} 失败，{suite['skipped']} 跳过**，行覆盖率 {coverage}%，墙钟 {suite['wall_seconds']:.2f} 秒。运行 scripts/run_tests.py，pytest 命令和科研关键模块行覆盖见原始日志。故障 A–J 另由后台子进程实跑，结果独立记录。 [测试日志](test_evidence/pytest.log) · [测试摘要](test_evidence/pytest-summary.json)
""")
    doc("15_UI_UPGRADE_REPORT", "工作台升级", f"""
Overview/Cohort Builder 显示冻结分区和 Test 聚合，Preprocessing 显示已锁策略及实际折路径，Statistical Analysis 显示 Train 探索，Experiment Management 显示任务、状态、进度、心跳、历史、完整性及配置，Settings 显示 SQLite，Reports 加载新阶段记录。正式分类器入口继续锁定。真实 Edge 生成 {len(browser['screenshots'])} 张截图并检查 {len(browser['widths'])} 个语言/尺寸组合。 [浏览器证据](UI_PREVIEW/browser-check.json)
""")
    for original, copy in {
        "01_PHASE03_DECISION_RECORD": "PHASE03_DECISION_RECORD",
        "03_PATIENT_SPLIT_REPORT": "SPLIT_PROTOCOL", "06_FEATURE_ENGINEERING_REPORT": "FEATURE_POLICY",
        "07_ICD_MAPPING_REPORT": "ICD_MAPPING_EVIDENCE",
    }.items():
        (PHASE03 / f"{copy}.md").write_bytes((PHASE03 / f"{original}.md").read_bytes())
    (PHASE03 / "ICD_UNRESOLVED_REPORT.md").write_bytes((PHASE03 / "07_ICD_MAPPING_REPORT.md").read_bytes())
    doc("INDEPENDENT_AUDIT_HANDOFF", "Cursor 独立审计交接", f"""
审计版本 `{head}`。当前为 Codex 自验，独立审计待执行。只读运行 `.venv/Scripts/python.exe scripts/prepare_phase03.py --verify`，以及 `scripts/build_cohort.py --verify`。Test 只校验字节哈希，禁止解码、模型训练、特征关联或公开清单。

- 核对 [协议](../../docs/RESEARCH_PROTOCOL_DRAFT.md)、[分区锁](SPLIT_LOCK.json)、[患者分区](03_PATIENT_SPLIT_REPORT.md)、[五折](04_GROUPED_CV_REPORT.md)。源码 partition.py，复核集间两种 ID 互斥、全覆盖、训练折独立和后端封存。
- 核对 [特征注册](FEATURE_REGISTRY.csv)、[ICD 证据](ICD_MAPPING_EVIDENCE.md)、[预处理](08_PREPROCESSING_REPORT.md)。源码 clinical_features.py。重点核对出院时效、数值零和词表、独立折拟合、无测试变换、未解 ICD、S1 和公平性元数据隔离。
- 核对 resumable.py、publication.py、synthetic_jobs.py，重点为 lease 竞争、进程身份和心跳、原子持久化、损坏和配置/分区变化、假完成标记、任务结果与不等价轮次。参考 [故障](13_FAULT_INJECTION_TEST_REPORT.md) 与 [pytest](test_evidence/pytest.log)。如重跑故障脚本，使用隔离合成审计副本。完整 OS 重启及随机 Boosting 回合精确恢复未验证。
""")
    (OUTPUTS / "PHASE03_REPORT.md").write_text(f"""# Medical AI Lab · Phase 3 综合验收

**split_v1 已冻结，Test 已封存。** 核对原始数据、cohort_v1、前阶段交付和历史影像仓库一致。

{amounts}

患者、住院及每折交集均为 0。冻结锁 `{lock_sha}`。{len(feature_names)} 个入模原始变量，编码 {encoded} 列，全训练和五折共 {len(prep['pipelines'])} 个独立预处理器。验证只转换，正式分类器、正式评价及测试推理均未执行。

{icd_table}

合成故障 A–J 实测通过，无影响整折恢复的预测差异。XGBoost 行抽样轮次续训最大预测差 {diff:.8f}，恢复采用完整 Fold/Trial。pytest {suite['passed']} 项通过，覆盖率 {coverage}%。本地 Git `{head}`。等待 Cursor 独立审计与后续授权。

[分区](phase03/03_PATIENT_SPLIT_REPORT.md) · [预处理](phase03/08_PREPROCESSING_REPORT.md) · [故障证据](phase03/CHECKPOINT_VALIDATION.json) · [独立审计](phase03/INDEPENDENT_AUDIT_HANDOFF.md) · [验收](phase03/acceptance.json)
""", encoding="utf-8")
    write_json(PHASE03 / "acceptance.json", {
        "phase": 3, "complete": True, "git_commit": head, "split_source_git": lock["git_source"],
        "preprocessing_source_git": prep["git_source"], "cohort_lineage": lineage, "phase02_unchanged": True,
        "previous_imaging_project_unchanged": True, "split_frozen": True, "sealed_test": True,
        "split_lock_sha256": lock_sha, "splits": counts, "cv": folds, "icd_training": icd,
        "preprocessing": {"paths": len(prep["pipelines"]), "input": len(feature_names), "encoded": encoded,
                          "sha256": sha256(PREP / "PREPROCESSING_LOCK.json")},
        "formal_training": False, "test_transform": False, "formal_evaluation": False,
        "cursor_audit_complete": False, "s1_added_records": 0, "synthetic_engine": {
            "run": run, "tasks": len(tasks), "attempts": len(attempts),
            "evidence_sha256": sha256(PHASE03 / "CHECKPOINT_VALIDATION.json")},
        "tests": suite | {"line_coverage_percentage": coverage}, "ui": browser,
    })
    print(f"Phase 3 verified · {suite['passed']} tests · {len(tasks)} synthetic tasks · {head}")


if __name__ == "__main__":
    main()
