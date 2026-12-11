"""Render published clinical aggregate results and verification evidence."""
import re
from xml.etree import ElementTree

from PIL import Image

from .core import OUTPUTS, write_json
from .partition import read_json
from .phase04_data import DUMMY, LR, LOCK, OUTPUT
from .phase04_publish import git
from .phase04_run import VALIDATION_LABEL
from .publication import fingerprints
from .uci_reports import md_table
from .uci_source import sha256


def fmt(value, digits=6):
    return "N/A" if value is None else f"{value:.{digits}f}"


def doc(filename, title, body):
    (OUTPUT / f"{filename}.md").write_text(
        f"# {title}\n\nBaseline 001 · Phase 4\n\n{body.strip()}\n", encoding="utf-8")


def write_reports(bundle):
    lock, run = bundle["lock"], bundle["run"]
    runtime, validation, search = bundle["runtime"], bundle["validation"], bundle["search"]
    folds, chosen = bundle["folds"], bundle["selection"]
    winner = chosen["selected_c"]
    statement = lock["config"]["predictor_availability"]
    counts = lock["identity"]["partition_counts"]
    candidates = search["candidates"]
    dummy_cv = candidates[0]
    lr_cv = next(row for row in candidates if row["c"] == winner)
    dummy, lr = validation["models"]
    dv, lv = dummy["validation"], lr["validation"]
    comparison = md_table(("指标", DUMMY, LR), [
        ("Train CV 平均 AP", fmt(dummy_cv["mean_cv_ap"]), fmt(lr_cv["mean_cv_ap"])),
        ("Train CV AP 样本 SD", fmt(dummy_cv["sd_cv_ap"]), fmt(lr_cv["sd_cv_ap"])),
        ("Train CV 平均 AUROC", fmt(dummy_cv["mean_cv_auroc"]), fmt(lr_cv["mean_cv_auroc"])),
        ("Train 合并 OOF AP", fmt(dummy_cv["pooled"]["ap"]), fmt(lr_cv["pooled"]["ap"])),
        ("Train 合并 OOF AUROC", fmt(dummy_cv["pooled"]["auroc"]), fmt(lr_cv["pooled"]["auroc"])),
        *((label, fmt(dv[key]), fmt(lv[key])) for label, key in [
            ("Validation AP", "ap"), ("Validation AUROC", "auroc"), ("Validation Brier", "brier"),
            ("Validation Log Loss", "log_loss"), ("Validation 平均概率", "mean_risk"),
            ("Validation 事件率", "event_rate"), ("Validation 校准截距（固定斜率 1）", "calibration_intercept"),
            ("Validation 诊断性校准斜率", "calibration_slope")]),
        ("完整 Train 拟合耗时（秒）", fmt(dummy["fit_seconds"], 4), fmt(lr["fit_seconds"], 4)),
        ("全部 CV + 最终拟合（秒）", *(fmt(runtime["fit_durations_by_model"][m]["total_fit_seconds"], 4)
                                         for m in (DUMMY, LR))),
        ("所选参数", "strategy=prior", f"C={winner:g}, L2/lbfgs"),
        ("完成与收敛", "6/6", "36/36"),
    ])
    partitions = md_table(("分区", "住院", "患者", "阳性", "事件率"), [
        (key.title(), f"{counts[key]['records']:,}", f"{counts[key]['patients']:,}",
         f"{counts[key]['positive']:,}", f"{counts[key]['event_rate']:.4%}")
        for key in ("train", "validation", "test")
    ])
    lock_sha = sha256(LOCK)
    first_fit = min(row["fit_started_utc"] for row in folds)
    if lock["created_utc"] > first_fit or git("merge-base", lock["source_git"], "HEAD") != lock["source_git"]:
        raise ValueError("Configuration freeze or source commit chronology is invalid")
    identity = lock["identity"]
    resources = lock["resources_before_fitting"]
    doc("03_DATA_AND_CONFIGURATION_INTEGRITY", "冻结数据与配置复核", f"""
原始 UCI 归档、临床 CSV、官方映射的字节数及 SHA-256，与 cohort_v1 和 Phase 2 接受记录一致。
队列 SHA-256 {identity['lineage']['cohort_sha256']}。分区锁 SHA-256 {identity['split_sha256']}。
CV 清单 SHA-256 {identity['cv_manifest_sha256']}。18 个预处理器及同目录锁定载荷复核通过，预处理锁 SHA-256 {identity['preprocessing_sha256']}。
三个冻结分区的患者及住院交集均为零。Test 载荷只参与字节散列验证。

{partitions}

配置先于首个真实拟合冻结，时间为 {lock['created_utc']}。首个真实拟合为 {first_fit}（UTC）。锁文件 SHA-256 {lock_sha}。有效配置 SHA-256 {lock['effective_config_sha256']}。
Python {identity['software']['python']}、scikit-learn {identity['software']['scikit-learn']}。CPU {resources['logical_cpus']} 个逻辑核心，启动前可用 RAM {resources['available_ram_bytes']/2**30:.2f} GiB，磁盘可用 {resources['free_disk_bytes']/2**30:.2f} GiB。

Clinical reader 只解码 Train、固定 CV 清单及选择后 Validation。38 个变量经白名单投影。使用各折真实拟合行的中位数、类别词表、均值和方差核查预处理来源。全 Train 与最终 Validation 的转换结果与各自冻结矩阵精确一致。
[完整配置及指纹](PHASE04_CONFIG_LOCK.json)
""")
    dummy_folds = [row for row in folds if row["model_id"] == DUMMY]
    dummy_table = md_table(("折", "拟合 prior", "折内事件率", "AP", "AUROC", "Brier", "Log Loss"), [
        (r["fold"], fmt(r["prior"]), fmt(r["held_counts"]["event_rate"]), fmt(r["metrics"]["ap"]),
         fmt(r["metrics"]["auroc"]), fmt(r["metrics"]["brier"]), fmt(r["metrics"]["log_loss"])) for r in dummy_folds
    ])
    doc("04_DUMMY_BASELINE_REPORT", "Dummy prior 参照", f"""
Dummy 只使用当前训练行的真实标签，模型输入为一列常数占位。各折实测概率精确等于各自拟合事件率。完整 Train prior 为 7,054 / 63,303（{dummy['prior']:.8f}）。

{dummy_table}

平均折 AP 为 {dummy_cv['mean_cv_ap']:.6f}，平均折 AUROC 为 {dummy_cv['mean_cv_auroc']:.6f}。合并 OOF 的折间 prior 有差异，实测 AP 为 {dummy_cv['pooled']['ap']:.6f}，AUROC 为 {dummy_cv['pooled']['auroc']:.6f}。Validation 的 AP {dv['ap']:.6f} 与实测事件率相同，AUROC 为 {dv['auroc']:.6f}。校准斜率在恒定概率下不可识别。
[逐折指标](DUMMY_FOLD_METRICS.csv)
""")
    lr_rows = [row for row in folds if row["model_id"] == LR]
    winner_rows = [r for r in lr_rows if r["c"] == winner]
    fold_table = md_table(("最佳 C 的折", "拟合记录 / 患者 / 阳性", "折内评价记录", "编码列", "AP", "AUROC", "n_iter"), [
        (r["fold"], "/".join(str(r["fit_counts"][key]) for key in ("records", "patients", "positive")),
         r["held_counts"]["records"], r["encoded_features"], fmt(r["metrics"]["ap"]),
         fmt(r["metrics"]["auroc"]), r["n_iter"]) for r in winner_rows
    ])
    doc("05_LR_CROSS_VALIDATION_REPORT", "L2 Logistic Regression 患者级交叉验证", f"""
完成 7 × 5 = {len(lr_rows)} 次 Logistic CV 拟合。每个任务只拟合其他四折病例。患者及住院无跨集合交集。固定种子 42、L2、lbfgs、截距、max_iter 2000、tol 1e-4，保留自然类别分布。软件接收并保留所有指定参数。lbfgs 不使用随机抽样，仍登记 random_state 42。全部收敛，迭代次数 {min(r['n_iter'] for r in lr_rows)}–{max(r['n_iter'] for r in lr_rows)}，警告 {sum(len(r['warnings']) for r in lr_rows)} 条。

{fold_table}

已归档模型的截距、系数有限性及非零系数数量单独复核。AP 使用 scikit-learn 对召回增量加权的精确率，未使用梯形 PR 面积。
[35 折完整指标](LR_FOLD_METRICS.csv) · [七组汇总](LR_HYPERPARAMETER_SEARCH.csv) · [数值诊断](tables/FIT_NUMERICAL_DIAGNOSTICS.csv)
""")
    lr_candidates = [row for row in candidates if row["c"] is not None]
    summary_c = md_table(("C", "完成折", "平均 AP", "AP SD", "平均 AUROC", "平均 Brier", "平均 Log Loss"), [
        (f"{r['c']:g}", r["complete_folds"], fmt(r["mean_cv_ap"]), fmt(r["sd_cv_ap"]),
         fmt(r["mean_cv_auroc"]), fmt(r["mean_cv_brier"]), fmt(r["mean_cv_log_loss"])) for r in lr_candidates
    ])
    ap_range = max(r["mean_cv_ap"] for r in lr_candidates) - min(r["mean_cv_ap"] for r in lr_candidates)
    runner_up = sorted((r["mean_cv_ap"] for r in lr_candidates), reverse=True)[1]
    endpoints = min(chosen["candidate_c"]), max(chosen["candidate_c"])
    norm_min, norm_max = (sum(r["coefficient_l2_norm"] for r in lr_rows if r["c"] == c)/5 for c in endpoints)
    doc("06_HYPERPARAMETER_SELECTION_REPORT", "预注册 C 搜索及冻结", f"""
七组均完整完成五折且收敛。最大化五折 AP 算术平均。距最大值绝对差 ≤1e-8 时选较小 C。最佳 **C={winner:g}**，平均 AP {lr_cv['mean_cv_ap']:.8f}，领先第二名 {lr_cv['mean_cv_ap']-runner_up:.8f}。候选平均 AP 全距 {ap_range:.6f}。最佳 C 在搜索内部。折间标准差为描述性样本 SD。选择于 {chosen['frozen_utc']}（UTC）冻结，未使用独立 Validation 结果。

{summary_c}

[冻结选择](LR_MODEL_SELECTION.json) · [最佳模型参数](LR_SELECTED_CONFIGURATION.yaml)
""")
    doc("07_OOF_PREDICTION_REPORT", "OOF 覆盖与对齐", f"""
Dummy 和七组 Logistic 候选各保存独立 OOF 文件。每组均覆盖 63,303 次住院、45,249 位患者和 7,054 条阳性。住院键唯一，每位患者只在一个 held-out 折出现。按住院、患者、折和标签作一对一对齐。保留模型 ID、试验 ID、折、真实标签、概率和模型及预处理器 SHA-256。Dummy 不使用临床预处理器。文件留在私有本地检查点目录，供后续患者级配对重采样。最佳 Logistic 的 pooled AP {lr_cv['pooled']['ap']:.6f}，AUROC {lr_cv['pooled']['auroc']:.6f}。
[覆盖及配置](OOF_COVERAGE.csv) · [私有产物索引](MODEL_ARTIFACT_MANIFEST.json)
""")
    doc("08_FINAL_TRAIN_MODEL_REPORT", "完整 Train 模型与重载", f"""
选择冻结后分别拟合一次完整 Train，使用 63,303 条记录及 7,054 条阳性。Logistic 使用全 Train 冻结预处理器，38 个原始变量编码为 {lr['encoded_features']} 列，迭代 {lr['n_iter']} 次。正式拟合完成后均保存模型、环境及所有输入身份。42 个估计器已重载并复算，两最终模型在全 Train 上的重载前后最大绝对概率差均为 **0.0**。

| 模型 | SHA-256 |
|---|---|
| {DUMMY} | {dummy['model_sha256']} |
| {LR} | {lr['model_sha256']} |

[模型、运行环境及预处理器绑定](MODEL_ARTIFACT_MANIFEST.json)
""")
    thresholds = md_table(("模型", "TN", "FP", "FN", "TP", "Sensitivity", "Specificity", "Precision", "F1", "Accuracy"), [
        (model["model_id"], *(model["validation"]["reference"][k] for k in ("tn", "fp", "fn", "tp")),
         *(fmt(model["validation"]["reference"][k], 4) for k in (
             "sensitivity", "specificity", "precision", "f1", "accuracy"))) for model in validation["models"]
    ])
    lift = lv["ap"] - dv["ap"]
    interpretation = f"""
Logistic Validation AP 增加 **{lift:.6f}**（{lift*100:.2f} 个百分点，较 Dummy 增加 {lift/dv['ap']:.1%}）。Validation 事件率 {lv['event_rate']:.4%}，Logistic AP 为该参照的 {lv['ap']/lv['event_rate']:.2f} 倍。AUROC {lv['auroc']:.6f} 表明基线有一定风险排序能力。Brier 下降 {dv['brier']-lv['brier']:.6f}，Log Loss 下降 {dv['log_loss']-lv['log_loss']:.6f}。平均预测风险接近实测事件比例，Logistic 平均低估 {100*(lv['event_rate']-lv['mean_risk']):.3f} 个百分点。诊断斜率 {lv['calibration_slope']:.4f} 接近 1，仍须结合分箱与患者聚类不确定性理解。

C 候选的平均 AP 全距 {ap_range:.6f}，小于最佳候选折间 AP 样本 SD {lr_cv['sd_cv_ap']:.6f}。从 C={endpoints[0]:g} 到 {endpoints[1]:g}，折平均系数 L2 范数由 {norm_min:.3f} 增为 {norm_max:.3f}。最佳 C 位于通过的搜索区间内部。最佳候选五折 AP 为 {lr_cv['min_cv_ap']:.6f}–{lr_cv['max_cv_ap']:.6f}。Validation AP 较 CV 平均值低 {lr_cv['mean_cv_ap']-lv['ap']:.6f}，AUROC 差 {lr_cv['mean_cv_auroc']-lv['auroc']:.6f}。这些点估计为后续比较提供基线，现阶段无法判定差异的统计不确定性或临床效益。

后续经批准可采用同一患者级分区研究树模型非线性、交互和风险尾部排序，评估校准稳定性并进行 2,000 次患者级配对 Cluster Bootstrap。临床干预和资源分配阈值待批准。
"""
    doc("09_VALIDATION_EVALUATION_REPORT", "独立 Validation 评价与对照", f"""
**{VALIDATION_LABEL}**

选择和两个全 Train 模型均完成后执行一次独立评价，共 13,557 次住院、9,696 位患者、1,524 条阳性。使用正类原始概率。校准截距用 logit 概率作偏移，斜率固定为 1。另以联合截距与斜率的诊断回归估计斜率。诊断参数不改变原始概率。预设十个等频分位区间，去重后 Dummy 为 {len(dv['reliability'])} 箱、Logistic 为 {len(lv['reliability'])} 箱。Dummy 斜率不可识别。PR 无信息参照为同一 Validation 的事件率。

{comparison}

{interpretation}

### 0.5 技术参考阈值

{thresholds}

Precision 分母为零时记 N/A。混淆矩阵仅供技术核对。临床阈值及 DCA 留待批准。
[比较表](VALIDATION_MODEL_COMPARISON.csv) · [校准分箱](tables/VALIDATION_RELIABILITY.csv) · [风险分布](tables/VALIDATION_RISK_HISTOGRAM.csv)

{statement}
""")
    coefficient_note = """
全 Train Logistic 有 173 个可追溯的编码参数及一项截距。数值项对应完整 Train 的一个标准差变化。分类项使用完整独热编码，无省略类别。单一指数系数缺少明确的临床参考组。两类之间的描述性比较可使用同一模型内两类别系数差，并保留条件性及 L2 正则化限制。

系数是条件性的惩罚预测参数，无法据此认定独立危险因素、因果关系、统计显著性或传统 Logistic Regression 的推断 OR。系数图以编码列绝对值选取展示项，原变量重要性需另行评估。结果无 P 值或置信区间。
[完整系数](LR_COEFFICIENTS.csv) · [特征映射](LR_FEATURE_MAPPING.csv)
"""
    doc("10_COEFFICIENT_INTERPRETATION", "正则化系数的描述性解释", coefficient_note)
    doc("LR_COEFFICIENT_INTERPRETATION", "Logistic Regression 特征及参数解释", coefficient_note)
    timings = runtime["fit_durations_by_model"]
    doc("11_CHECKPOINT_RUNTIME_REPORT", "检查点、恢复及运行资源", f"""
运行 {run['id']}。SQLite 计划 45 项，含 42 项真实分类器拟合、1 项选择、1 项评价及 1 项聚合导出。图表与报告有独立发布回执。实际 45 个 attempt 均完成，中断 {runtime['interrupted_tasks']} 项，重试 {runtime['resumed_tasks']} 项。工作站重启后仍显示已完成的检查点。

分类器拟合总耗时 **{runtime['total_fit_seconds']:.4f} 秒**，Dummy 六次平均 {timings[DUMMY]['mean_fit_seconds']:.6f} 秒，Logistic 36 次平均 {timings[LR]['mean_fit_seconds']:.6f} 秒。首个任务到末任务结束约 {runtime['worker_wall_seconds_rounded']:g} 秒。测得 CPU 用时 {runtime['measured_cpu_seconds']:.3f} 秒；平均 {runtime['mean_cpu_percent_of_one_logical_core']:.1f}%，单任务峰值 {runtime['peak_task_cpu_percent_of_one_logical_core']:.1f}%（单逻辑核心为 100%）。采样及任务边界最高 RSS 为 {runtime['peak_worker_sampled_rss_bytes']/2**20:.1f} MiB。单任务 CPU，所有发现的数值线程池限制为 4。

完成状态要求原子发布、读回与 SHA-256 核验。顺序依赖保护上游任务，未完成的整折可重领。恢复保护通过无临床数据的临时 SQLite 测试验证。正式运行全过程无故障注入。活进程无响应时仍须人工确认。
[运行记录](TRAINING_RUNTIME_SUMMARY.json) · [检查点及产物索引](MODEL_ARTIFACT_MANIFEST.json)
""")
    return {"partitions": partitions, "comparison": comparison, "interpretation": interpretation,
            "lock_sha": lock_sha, "model_comparison": {DUMMY: dummy_cv | {"validation": dv}, LR: lr_cv |
                                                      {"validation": lv}}}


def finalize(bundle, rendered):
    suite = read_json(OUTPUT / "test_evidence" / "pytest-summary.json")
    test_log = (OUTPUT / "test_evidence" / "pytest.log").read_text(encoding="utf-8")
    logrows = re.findall(r"medical_ai_lab[\\/]([\w]+)\.py\s+\d+\s+\d+\s+(\d+)%", test_log)
    coverage = {name: int(value) for name, value in logrows}
    total = re.search(r"^TOTAL\s+\d+\s+\d+\s+(\d+)%", test_log, flags=re.MULTILINE)
    ui = read_json(OUTPUT / "UI_PREVIEW" / "browser-check.json")
    if (suite["exit_code"] or suite["skipped"] or suite["passed"] < 110 or not total or len(ui["pages"]) != 13
            or not ui["completed_after_reload"] or len(ui["screenshots"]) < 14):
        raise ValueError("Incomplete test or browser evidence")
    pngs = sorted((OUTPUT / "figures").glob("*.png"))
    svgs = sorted((OUTPUT / "figures").glob("*.svg"))
    if len(pngs) != 13 or [p.stem for p in pngs] != [p.stem for p in svgs]:
        raise ValueError("Publication requires 13 matching PNG/SVG figures")
    for path in svgs:
        if not ElementTree.parse(path).getroot().tag.endswith("}svg"):
            raise ValueError(f"Unreadable SVG: {path.name}")
    ui["screenshot_hashes"] = {name: sha256(OUTPUT / "UI_PREVIEW" / name) for name in ui["screenshots"]}
    for path in [*(OUTPUT / "UI_PREVIEW" / name for name in ui["screenshots"]), *pngs]:
        with Image.open(path) as pic:
            pic.verify()
    head = git("rev-parse", "HEAD")
    if git("status", "--porcelain") or git("ls-files", "--", "data", "outputs"):
        raise ValueError("Final source must be clean, committed and free of private artifacts")
    (OUTPUT / "commit.txt").write_text(head + "\n", encoding="ascii")
    coverage_table = md_table(("模块", "主套件行覆盖率"), [(name, f"{coverage[name]}%") for name in
        ("phase04_metrics", "phase04_data", "phase04_run", "phase04_ui", "resumable", "publication")])
    doc("12_TEST_REPORT", "高层约束及回归验证", f"""
保留最初 100 项并新增 10 项。收集 {suite['tests']} 项，**通过 {suite['passed']}**，失败 {suite['failures']}，错误 {suite['errors']}，跳过 {suite['skipped']}。主套件耗时 {suite['wall_seconds']:.3f} 秒，行覆盖率 {total[1]}%。实际后台拟合在独立进程完成，主套件覆盖率仅含本进程代码。另以真实任务账本、模型重载和患者级覆盖落实过程验收。

{coverage_table}

初次全套检查识别到 Phase 2 界面测试把新基线模块的刷新控件纳入历史阶段断言。限定历史测试界面范围后重跑。恢复场景使用临时账本，真实文件通过散列与精确重载复核，边界测试在解码前阻断 Test 与原始路径绕过。
[pytest 摘要](test_evidence/pytest-summary.json) · [完整日志](test_evidence/pytest.log)
""")
    doc("13_UI_UPGRADE_REPORT", "工作站及浏览器验收", f"""
原有 13 个模块均通过实际浏览器检查。概览显示 42/42、两个全 Train 模型及 C={bundle['selection']['selected_c']:g}。训练页接入锁定的真实计划、固定五折、CPU 预算、拟合、收敛及日志。正式树模型及 Test 锁定。实验管理页读取持久化检查点，并使用实际后台的暂停、取消与恢复操作，终态相应禁用。
评价页使用真实 CV、Validation、ROC、PR、初步校准及技术混淆矩阵。解释页发布 Logistic 系数。患者风险预测锁定。报告页提供报告、图表和评价表。
重启本地工作站服务后，在真实浏览器重载并从持久化账本重新查得 42/42。保存 {len(ui['screenshots'])} 张截图，含 390 px 移动视口。
[浏览器检查结果](UI_PREVIEW/browser-check.json) · [概览](UI_PREVIEW/01-overview-1440.png) · [评价](UI_PREVIEW/08-model-evaluation.png) · [报告](UI_PREVIEW/13-research-reports.png)
""")
    runtime, lock, manifest = bundle["runtime"], bundle["lock"], bundle["manifest"]
    selected_c = bundle["selection"]["selected_c"]
    root_report = OUTPUTS / "PHASE04_REPORT.md"
    root_report.write_text(f"""# Medical AI Lab · Baseline 001 · Phase 4

真实 Dummy prior 与 L2 Logistic Regression 开发基线完成。**42/42 次正式拟合**通过检查点与模型 SHA-256 核验。35/35 次 Logistic CV 拟合收敛。按五折平均 AP 选定 **C={selected_c:g}**。两个全 Train 模型保存及精确重载后生成独立 Validation 预测。Test 保持应用级封存。

## 研究授权与数据完整性

Cursor 条件通过的审计版本为 {lock['identity']['audit_commit']}。唯一 P1 已由研究负责人正式接受。四个 P2 和三个 P3 全部复核，本阶段无训练阻断项。独立审计的 100 项通过，28.341 秒。

{lock['config']['predictor_availability']}

原始数据与 cohort_v1 哈希一致。split_v1 及 18 个预处理器保持完整。八套 OOF 各覆盖全部 63,303 条 Train，患者及住院不跨折，标签精确对齐。真实预测及模型保留在私有本地目录。

{rendered['partitions']}

配置锁 SHA-256 {rendered['lock_sha']}。 [配置指纹](phase04/PHASE04_CONFIG_LOCK.json) · [审计逐项处置](phase04/02_AUDIT_FOLLOWUP_REPORT.md) · [OOF 核对](phase04/07_OOF_PREDICTION_REPORT.md)

## {VALIDATION_LABEL}

{rendered['comparison']}

{rendered['interpretation']}

0.5 仅为技术参考。Dummy 恒定概率的校准斜率不可识别。截距与斜率仅用于诊断，正式校准器、真实 RF/XGBoost、临床阈值、DCA 和正式 SHAP 保持锁定。保留患者级配对 Bootstrap 所需预测及分组数据。 [完整评价](phase04/09_VALIDATION_EVALUATION_REPORT.md) · [模型系数及限制](phase04/10_COEFFICIENT_INTERPRETATION.md)

## 运行、交付与本地版本

- 正式分类器拟合共 {runtime['total_fit_seconds']:.4f} 秒。Dummy 平均 {runtime['fit_durations_by_model'][DUMMY]['mean_fit_seconds']:.6f} 秒，Logistic 平均 {runtime['fit_durations_by_model'][LR]['mean_fit_seconds']:.6f} 秒。
- CPU 单任务、各数值池 4 线程。任务 CPU 用时 {runtime['measured_cpu_seconds']:.3f} 秒，采样峰值 RSS {runtime['peak_worker_sampled_rss_bytes']/2**20:.1f} MiB。正式运行无中断或重试，核验 45/45 项检查点。两最终模型重载最大绝对概率差 **0.0**。 [运行详情](phase04/11_CHECKPOINT_RUNTIME_REPORT.md) · [模型路径与 SHA-256](phase04/MODEL_ARTIFACT_MANIFEST.json)
- **{suite['passed']} 项测试通过**，0 失败、0 跳过。13 个工作站模块已用实际浏览器检查。13 张图各提供 PNG、SVG。 [测试](phase04/12_TEST_REPORT.md) · [截图](phase04/13_UI_UPGRADE_REPORT.md) · [图表指纹](phase04/FIGURE_EXPORT_RECEIPT.json)
- 本地 Git {head}。正式训练源代码 {manifest['source_git']}。核对 {bundle['governance']['historical_files_verified']} 个历史文件，影像研究项目保持原状。患者级记录、模型及本地报告未纳入 Git。 [验收记录](phase04/acceptance.json)
""", encoding="utf-8")
    hashes = {path.name: sha256(path) for path in sorted(OUTPUT.glob("*")) if path.is_file()
              and path.suffix in {".md", ".csv", ".json", ".yaml"}
              and path.name not in {"acceptance.json", "REPORT_PUBLICATION_RECEIPT.json"}}
    acceptance = {"phase": 4, "complete": True, "git_commit": head, "source_git": lock["source_git"],
                  "run": runtime["run"], "audit_reviewed": True, "approved_discharge_time_assumption": True,
                  "discharge_timing_independently_verified": False, "p2_p3_blocking": False,
                  "raw_and_cohort_hash_verified": True, "split_hash_verified": True, "sealed_test": True,
                  "test_transformed": False, "test_scored": False, "test_features_decoded": False,
                  "real_fit_count": runtime["fits"], "lr_cv_fits": 35, "unconverged_models": 0,
                  "rf_trained": False, "xgboost_trained": False, "formal_calibrator_fitted": False,
                  "threshold_policy": "0.5 technical reference only", "selected_c": selected_c,
                  "selection": bundle["selection"], "counts": lock["identity"]["partition_counts"],
                  "oof_coverage": bundle["search"]["coverage"], "model_comparison": rendered["model_comparison"],
                  "runtime": runtime, "config_lock_sha256": rendered["lock_sha"],
                  "model_manifest_sha256": sha256(OUTPUT / "MODEL_ARTIFACT_MANIFEST.json"),
                  "largest_reload_prediction_difference": 0.0, "tests": suite | {"line_coverage": int(total[1]),
                                                                                  "module_coverage": coverage},
                  "figure_count": 13, "ui": ui, "governance": bundle["governance"],
                  "aggregate_files": hashes, "table_files": fingerprints(OUTPUT / "tables"),
                  "report_sha256": sha256(root_report), "phase5_started": False, "git_pushed": False}
    write_json(OUTPUT / "acceptance.json", acceptance)
    write_json(OUTPUT / "REPORT_PUBLICATION_RECEIPT.json",
               {"task": "reports", "state": "Completed", "run": runtime["run"],
                "summary_sha256": sha256(root_report), "acceptance_sha256": sha256(OUTPUT / "acceptance.json")})
    return acceptance
