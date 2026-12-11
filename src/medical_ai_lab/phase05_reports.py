"""Create the ensemble research reports from published checkpoints and verified browser evidence."""
import json
import re
from xml.etree import ElementTree

import pandas as pd
from PIL import Image

from .core import OUTPUTS, write_json
from .partition import read_json
from .phase04_data import DUMMY, LR
from .phase04_publish import git
from .phase04_run import VALIDATION_LABEL
from .phase05_data import LOCK, MODELS, OUT, RF, XGB
from .publication import fingerprints
from .uci_reports import md_table
from .uci_source import sha256


def fmt(value, digits=6):
    return "N/A" if pd.isna(value) else f"{value:.{digits}f}"


def doc(name,title,body):
    (OUT/f"{name}.md").write_text(f"# {title}\n\nBaseline 001 · Phase 5\n\n{body.strip()}\n",encoding="utf-8")


def baseline_review():
    lock = read_json(LOCK)
    prior = lock["identity"]["previous"]
    data = lock["identity"]["data"]
    doc("01_PHASE04_INTEGRITY_REVIEW","Phase 4 产物及冻结数据复核",f"""
从 Phase 4 综合报告、接受记录、配置锁、选择记录、对照 CSV 及模型清单重读历史基线。
Dummy 的 Validation AP 为 {prior['validation_ap'][DUMMY]:.8f}，Logistic 为 {prior['validation_ap'][LR]:.8f}，
LR 最佳 C={prior['selected_lr_c']:g}。复核 35 个 LR CV 拟合、45 个完成任务 SHA-256、两份最终模型 Joblib、选定的 OOF 与保存的 Validation 概率。Phase 4 报告的全部 110 项测试通过。
两个模型精确重载，保存的基线概率参与本阶段四模型比较。Phase 4 配置锁为 {prior['files']['PHASE04_CONFIG_LOCK.json']}。

原始数据与 cohort_v1 哈希一致。队列指纹 {data['lineage']['cohort_sha256']}，split_v1 锁 {data['split_sha256']}，
Train CV 清单 {data['cv_manifest_sha256']}，预处理锁 {data['preprocessing_sha256']}。
出院时点仍沿用研究负责人批准的文档假设。Cursor 的患者级不确定性分析及失去响应但进程仍存活时的人工处置继续登记。前期历史总体描述保留。正式比较只读取获准开发预测。Test 只读取字节以核验散列。
[配置及原始文件清单](PHASE05_CONFIG_LOCK.json)
""")


def research_reports(bundle):
    baseline_review()
    lock,comp,selected = bundle["lock"],bundle["comparison"],bundle["selection"]
    runtime,eval_data = bundle["runtime"],bundle["evaluation"]
    models = comp.set_index("model_id")
    scope = VALIDATION_LABEL
    summaries = []
    for family,mid in MODELS.items():
        choice = selected[family]
        params = choice["parameters"]
        dat = bundle["search"][family]
        result = runtime["by_model"][family]
        item = dat.loc[dat.selected].iloc[0]
        low,high = dat.mean_cv_ap.min(),dat.mean_cv_ap.max()
        descr = f"""
**{mid}** 完成 24 组候选 × 5 个固定患者折和 1 次完整 Train 拟合。选择 **{choice['trial']}**，参数为
{json.dumps(params, ensure_ascii=False, sort_keys=True)}。按 Train 平均折 AP {choice['mean_cv_ap']:.6f} 选定。
候选平均 AP 范围 {low:.6f}–{high:.6f}，最佳候选折间 AP SD {item.sd_cv_ap:.6f}。
最佳参数位于搜索边界的项为 {json.dumps(choice['boundary'],ensure_ascii=False,sort_keys=True)}。
记录实际设备 {result['device']}、全 Train {models.loc[mid,'full_train_fit_seconds']:.3f} 秒、
Validation 推理 {models.loc[mid,'validation_prediction_seconds']:.4f} 秒，
最终文件 {int(models.loc[mid,'model_bytes']):,} 字节。

24 组折内预测均使用自然比例，每折独立转换器，完成后封存模型及概率。
[候选清单]({family.upper()}_TRIAL_MANIFEST.json) · [折指标]({family.upper()}_FOLD_METRICS.csv) · [选择文件]({family.upper()}_MODEL_SELECTION.json)
"""
        if family == "rf":
            descr += "\nRF 在 CPU 上使用六个并行树工作线程、bootstrap 与 gini。关停 warm start、OOB 选择和类别加权。\n"
        else:
            descr += "\nXGBoost 使用 hist、binary:logistic、scale_pos_weight=1、固定轮数。没有使用 early stopping 或中段续训。\n"
        doc("03_RF_DEVELOPMENT_REPORT" if family=="rf" else "04_XGB_DEVELOPMENT_REPORT",
            "Random Forest 开发" if family=="rf" else "XGBoost 开发",descr)
        summaries.append(f"- {mid} 为 {choice['trial']}。平均 CV AP {choice['mean_cv_ap']:.6f}，"
                         f"列出的边界项为 {json.dumps(choice['boundary'],ensure_ascii=False)}。")
    probe = read_json(OUT/"DEVICE_PROBE.json")
    cpu,gpu = (probe["device_results"][key] for key in ("cpu","cuda"))
    advantage = f"{1-gpu['median']/cpu['median']:.1%}" if "median" in gpu else "N/A"
    zero = probe["zero_semantics"]
    rf_probe = read_json(OUT/"RF_REPRESENTATION_PROBE.json")
    rf_first = runtime["by_model"]["rf"]["first_fold"]
    xgb_first = runtime["by_model"]["xgb"]["first_fold"]
    doc("05_RESOURCE_AND_DEVICE_REPORT","资源、设备与输入语义",f"""
RF 在 v1.2 使用已冻结转换器的 dense float32 后处理，保持每个浮点值、临床变量、特征顺序、标签与拟合参数。
合成对照测得 sparse {rf_probe['sparse_fit_seconds']:.3f} 秒、dense {rf_probe['dense_fit_seconds']:.3f} 秒，
两者最大概率差 {rf_probe['max_probability_difference']:.3g}。v1.1 在整折边界暂停，v1.2 独立完整执行相同候选清单。
采用 XGBoost {probe['xgb_version']}。合成矩阵为 {probe['matrix_shape'][0]:,} × {probe['matrix_shape'][1]}。
CPU 两次拟合中位 {cpu['median']:.3f} 秒，CUDA 为 {fmt(gpu.get('median'),3)} 秒，合成中位耗时下降 {advantage}。
实际锁定设备为 **{lock['config']['device']}**。CUDA 在验证用已加载模型上重载差异为 {fmt(gpu.get('reload_max_abs_difference'))}。
原驱动和系统未变更，设备及显存证据保存在探测 JSON。该对照衡量合成工作负载，正式研究没有额外临床 CPU 对照拟合。

XGBoost 执行配置为 dense_float32_explicit_zero_v1。合成例中 dense、CSR 隐式零和显式零的非缺失元素数分别为
{zero['nonmissing']['dense']}、{zero['nonmissing']['implicit']}、{zero['nonmissing']['explicit']}。
保留真正的 NaN，dense 与显式 CSR 的最大概率差为 {zero['dense_explicit_max_probability_difference']:.7f}，
与隐式 CSR 差 {zero['dense_implicit_max_probability_difference']:.7f}。临床 numeric 与 one-hot 零都按数值零输入。
冻结转换器本身仍为 Phase 3 产物。首个 RF 输入矩阵 {rf_first['fit_matrix_bytes']/2**20:.2f} MiB，
首个 XGB dense 矩阵 {xgb_first['fit_matrix_bytes']/2**20:.2f} MiB。
首个 RF fold 拟合 {rf_first['fit_seconds']:.3f} 秒、预测 {rf_first['prediction_seconds']:.4f} 秒，文件 {rf_first['model_bytes']:,} 字节。
首个 XGB fold 拟合 {xgb_first['fit_seconds']:.3f} 秒、预测 {xgb_first['prediction_seconds']:.4f} 秒，文件 {xgb_first['model_bytes']:,} 字节。
从进程 CPU 时间除以任务耗时估计，首个 RF fold 平均 CPU 使用为
{100*rf_first['cpu_seconds']/rf_first['elapsed_seconds']:.1f}%、XGB fold 为
{100*xgb_first['cpu_seconds']/xgb_first['elapsed_seconds']:.1f}%（一个逻辑核心为 100%）。
峰值 RSS、设备级显存和预算来源见实际运行记录。设定单外层任务、六线程，BLAS 一线程，避免线程嵌套。
[XGBoost 稀疏语义说明](https://xgboost.readthedocs.io/en/release_3.1.0/faq.html) · [合成设备记录](DEVICE_PROBE.json) · [全部任务资源](tables/FIT_RESOURCE_AUDIT.csv)
""")
    doc("06_HYPERPARAMETER_SEARCH_REPORT","锁定参数搜索与选择",f"""
按固定种子 42 从笛卡尔网格去除参考项后每族无重复抽样 23 组，参考项第一个。所有候选和顺序在首个正式拟合前锁定。
按五折 AP 算术平均最大值选择。与最大值差 ≤1e-8 时依次采用协议规定的深度、RF 叶最小行数、树数与 Trial ID。
三个独立执行版本的候选清单散列一致。历史失败和归档的稀疏 RF 拟合均未进入本次搜索。Validation 未用于选择。

{chr(10).join(summaries)}

折间 SD 为样本标准差。相同 CV 同时用于搜索与总结最佳模型，最佳 OOF 有选择带来的乐观可能。
[RF 24 组汇总](RF_HYPERPARAMETER_SEARCH.csv) · [XGBoost 24 组汇总](XGB_HYPERPARAMETER_SEARCH.csv)
""")
    doc("07_OOF_PREDICTION_REPORT","OOF 病例覆盖与标签一致性","""
48 套候选 OOF 各覆盖 63,303 次住院、45,249 位患者、7,054 条阳性。每次住院只有一次留出预测，同患者的全部住院处于同一 held-out 折。
每行的患者和住院标识、折及标签与 Phase 4 Dummy 和选定 LR 对齐。文件额外保留模型与预处理器 SHA-256。
保存 RF_SELECTED_OOF.parquet、XGB_SELECTED_OOF.parquet 和全部候选文件供后续患者级研究。最佳 OOF 受同一五折的超参数选择影响。
[私有产物索引](MODEL_ARTIFACT_MANIFEST.json)
""")
    final_rows = bundle["artifacts"]["final_models"]
    final_table = md_table(("模型","设备","编码维度","最终模型 SHA-256","预测重载最大差"),
        [(r["model_id"],r["device"],173,r["model_sha256"],f"{r['reload_max_abs_difference']:.3g}") for r in final_rows])
    doc("08_FINAL_MODEL_ARTIFACT_REPORT","完整 Train 模型与产物",f"""
两个最佳候选冻结后，分别用全部 63,303 条 Train 住院拟合，采用各自的 full_train 冻结转换器。输入输出和配置均绑定哈希。
预测经过保存和重载校验。RF 的并行累加重载容差为 1e-12，XGBoost 要求观测最大差为零。

{final_table}

模型、转换器、Fold 级概率、Validation 概率、本地检查点及日志位置均可通过清单定位。数据与模型未纳入 Git。
RF MDI 与 XGBoost gain 是算法内部描述，受编码和特征结构影响。正式 SHAP、消融、重要性比较尚未授权。
[完整产物清单](MODEL_ARTIFACT_MANIFEST.json)
""")
    keys = ("mean_cv_ap","sd_cv_ap","mean_cv_auroc","pooled_oof_ap","validation_ap","validation_auroc",
            "validation_brier","validation_log_loss","validation_calibration_intercept","validation_calibration_slope")
    comparison = md_table(("Model","CV AP","CV AP SD","CV AUROC","OOF AP","Validation AP","Val AUROC",
                           "Brier","Log Loss","Cal. intercept","Cal. slope"),
        [(mid,*(fmt(models.loc[mid,k]) for k in keys)) for mid in models.index])
    rank_ap = " > ".join(comp.sort_values("validation_ap",ascending=False).model_id)
    rank_auc = " > ".join(comp.sort_values("validation_auroc",ascending=False).model_id)
    best_brier = comp.loc[comp.validation_brier.idxmin(),"model_id"]
    rows = []
    for mid in (RF, XGB):
        row = models.loc[mid]
        rows.append(f"- {mid} 相对于 LR 的 Validation AP 差 {row.validation_ap_delta_vs_lr:+.6f}，"
                    f"AUROC 差 {row.validation_auroc_delta_vs_lr:+.6f}，Brier 差 {row.validation_brier_delta_vs_lr:+.6f}。"
                    f"AP 为 Dummy 的 {row.validation_ap_lift_vs_dummy:.3f} 倍。"
                    f"Validation AP 较其平均 CV AP 相差 {row.validation_ap-row.mean_cv_ap:+.6f}。"
                    f"完整 Train 拟合比 LR 多 {row.full_train_fit_seconds-models.loc[LR,'full_train_fit_seconds']:.4f} 秒，"
                    f"Validation 单次推理多 {row.validation_prediction_seconds-models.loc[LR,'validation_prediction_seconds']:.4f} 秒，"
                    f"模型多 {int(row.model_bytes-models.loc[LR,'model_bytes']):,} 字节。")
    nonlinear_best = comp.loc[comp.model_id.isin((RF,XGB))].sort_values("validation_ap",ascending=False).iloc[0]
    calibration_pool = f"{LR} 与 {nonlinear_best.model_id}"
    desc = f"""
按 Validation AP 排名为 **{rank_ap}**。AUROC 排名为 **{rank_auc}**。原始 Brier 最低的是 **{best_brier}**。

{chr(10).join(rows)}

训练预算、推理时间和模型规模都应与 AP 增量一起读。较大的树数或深度并未给出固定方向的改进；冻结搜索的每个候选同时改变多个参数，无法用该结果识别各参数的单独影响。折内差异和 CV／Validation 差允许有限样本波动。当前比较未估计患者聚类不确定性，无法判定增量是否值得额外计算成本用于临床决策。
待批准的 Phase 6 可优先比较 {calibration_pool} 的原始概率及校准稳定性，保留 Dummy 作恒定参照，并保留其他树模型供配对敏感性对照。以固定患者分组推进 2,000 次配对聚类 Bootstrap。当前保持 Test 封存。
"""
    doc("09_VALIDATION_COMPARISON_REPORT","四模型独立 Validation 比较",f"""
**{scope}**

使用完全相同的 13,557 条住院、9,696 位患者和 1,524 条阳性。四套预测按原顺序逐行核对住院、患者和真实标签。
Dummy 和 Logistic 使用 Phase 4 存档预测。

{comparison}

{desc}

[实际比较 CSV](FOUR_MODEL_COMPARISON.csv) · [计算成本](tables/COMPUTE_AND_PERFORMANCE.csv)
""")
    cal_rows = []
    for m in eval_data["models"]:
        v = m["validation"]
        cal_rows.append((m["model_id"],fmt(v["mean_risk"]),fmt(v["event_rate"]),
                         f"{100*(v['mean_risk']-v['event_rate']):+.3f}",
                         fmt(v["calibration_intercept"]),fmt(v["calibration_slope"]),len(v["reliability"])))
    calibr = md_table(("模型","平均风险","事件率","风险偏差百分点","校准截距","诊断斜率","有效分箱"),cal_rows)
    doc("10_CALIBRATION_DIAGNOSTICS","原始概率与校准诊断",f"""
校准截距使用以 logit 概率为 offset、斜率固定为 1 的模型。诊断斜率通过截距与斜率联合回归获得。
等频分位点去重后形成有效区间。Dummy 恒定概率的斜率不可识别。诊断系数未用于修改任何原始预测。
平均风险偏差小也可能同时存在风险段校准误差。参见等频分箱与概率分布。

{calibr}

[分箱](tables/VALIDATION_RELIABILITY.csv) · [风险分布](tables/VALIDATION_RISK_HISTOGRAM.csv)
""")
    doc("11_CHECKPOINT_AND_RUNTIME_REPORT","任务、检查点与运行时间",f"""
有效执行 {runtime['tasks']} 项工作中含 **{runtime['fit_count']} 次成功正式拟合**、两次选择、一次 Validation 评价及一次聚合导出。
有效运行失败 {runtime['failed']} 项，中断 {runtime['interrupted']} 项，重复领取任务 {runtime['resumed']} 项。
保留初始 v1 的一次真实 RF fit 调用，其后重载复核失败。v1.1 锁定 RF 重载容差 1e-12，并完成 {runtime['superseded_csr_completed_fits']} 个稀疏拟合检查点。它在整折边界暂停。v1.2 采用等值 dense 表示并重跑同一候选。跨三个独立 Run 一共 {runtime['fit_calls_including_superseded']} 次实际 fit 调用。
归档运行没有被合并进入结果。未强制终止任何正式训练进程。

有效分类器 fit 合计 {runtime['fit_seconds']:.1f} 秒，任务从首行领取至末行提交 {runtime['wall_seconds']:.1f} 秒，
累计进程 CPU 时间 {runtime['cpu_seconds']:.1f} 秒。RF 峰值 RSS {runtime['by_model']['rf']['peak_sampled_rss_bytes']/2**20:.0f} MiB，
XGBoost 峰值 RSS {runtime['by_model']['xgb']['peak_sampled_rss_bytes']/2**20:.0f} MiB，设备总样本显存
{runtime['by_model']['xgb']['peak_device_memory_mib']} MiB。WDDM 指标为设备级，包含其他进程。
恢复按整折，使用配置及数据、租约身份和产物指纹。有效完成任务不会重新拟合。存活但失去响应的 worker 有人工处置边界。
[运行摘要](TRAINING_RUNTIME_SUMMARY.json) · [检查点及归档失败执行](MODEL_ARTIFACT_MANIFEST.json)
""")
    return {"comparison":comparison,"interpretation":desc,"calibration":calibr}


def finish(bundle,rendered):
    suite = read_json(OUT/"test_evidence/pytest-summary.json")
    log = (OUT/"test_evidence/pytest.log").read_text(encoding="utf-8")
    coverage = {key:int(v) for key,v in re.findall(r"medical_ai_lab[\\/]([\w]+)\.py\s+\d+\s+\d+\s+(\d+)%",log)}
    total = re.search(r"^TOTAL\s+\d+\s+\d+\s+(\d+)%",log,flags=re.MULTILINE)
    browser = read_json(OUT/"UI_PREVIEW/browser-check.json")
    if (suite["exit_code"] or suite["passed"]<120 or suite["skipped"] or not total or
            len(browser["pages"])!=13 or not browser["completed_after_reload"]):
        raise ValueError("Incomplete test or UI evidence")
    pngs = sorted((OUT/"figures").glob("*.png"))
    svgs = sorted((OUT/"figures").glob("*.svg"))
    if len(pngs)!=15 or [p.stem for p in pngs] != [p.stem for p in svgs]:
        raise ValueError("Figure set is incomplete")
    for path in pngs+[OUT/"UI_PREVIEW"/name for name in browser["screenshots"]]:
        with Image.open(path) as image:
            image.verify()
    for path in svgs:
        if not ElementTree.parse(path).getroot().tag.endswith("}svg"):
            raise ValueError("Invalid SVG")
    head = git("rev-parse","HEAD")
    if git("status","--porcelain"):
        raise ValueError("Worktree must be committed before final report")
    doc("12_TEST_REPORT","自动化验证与覆盖率",f"""
{suite['passed']} 项通过，{suite['failures']} 失败、{suite['errors']} 错误、{suite['skipped']} 跳过。
耗时 {suite['wall_seconds']:.3f} 秒。主进程行覆盖率 {total[1]}%。历史 110 项全部保留。
子进程的正式拟合通过任务清单、模型加载及实际预测交叉核验，独立进程覆盖未计入主套件。
重要模块覆盖率见 [pytest 日志](test_evidence/pytest.log) 和 [验收记录](acceptance.json)。
""")
    doc("13_UI_UPGRADE_REPORT","科研工作站复核",f"""
已用实际浏览器访问原有 13 个模块并验证重新加载后的进度。保留 {len(browser['screenshots'])} 张截图，
展示 242 次拟合及四模型、冻结搜索、设备和资源、任务管理、开发评价、内部重要性、图表与报告。
外部 Test、正式校准、正式 SHAP 及临床风险功能依然锁定。
[浏览器记录](UI_PREVIEW/browser-check.json) · [评价截图](UI_PREVIEW/08-model-evaluation.png)
""")
    runtime = bundle["runtime"]
    selection = bundle["selection"]
    comparison = bundle["comparison"]
    report = OUTPUTS/"PHASE05_REPORT.md"
    frozen = bundle["lock"]["identity"]["data"]
    partitions = md_table(("分区","住院","患者","早期阳性"), [
        (key.title(),*(f"{frozen['partition_counts'][key][field]:,}" for field in ("records","patients","positive")))
        for key in ("train","validation","test")
    ])
    report.write_text(f"""# Medical AI Lab · Baseline 001 · Phase 5

冻结数据和 Phase 4 实体产物复核通过。两种树模型各完成 24 × 5 次固定患者级 CV 和一次全 Train 拟合，合计 **{runtime['fit_count']} 次成功正式拟合**。Test 保持封存。
初始执行的一次 RF 拟合未通过逐位重载复核，原执行已归档。技术修订 v1.1 固定 1e-12 RF 重载容差，并在整折边界保留了 {runtime['superseded_csr_completed_fits']} 个稀疏拟合检查点。
v1.2 根据合成资源对照统一采用 dense float32，完整重跑同一候选清单。仅 v1.2 用于比较。三次运行共 {runtime['fit_calls_including_superseded']} 次实际 fit 调用。

- **Random Forest** · {selection['rf']['trial']} · {json.dumps(selection['rf']['parameters'],ensure_ascii=False)}
- **XGBoost** · {selection['xgb']['trial']} · {json.dumps(selection['xgb']['parameters'],ensure_ascii=False)} · 设备 {bundle['lock']['config']['device'].upper()}

{partitions}

## {VALIDATION_LABEL}

{rendered['comparison']}

{rendered['interpretation']}

## 原始概率诊断

{rendered['calibration']}

两模型的全部候选 OOF 各覆盖 63,303 条 Train 住院并与 Phase 4 对齐。四套 Validation 预测的 13,557 次住院身份和标签完整一致。
出院时点假设仍有效，公开资料缺乏逐事件时间戳。正式校准、SHAP、临床阈值和 DCA 保持未执行。

## 运行及交付

- 变更后运行 {runtime['tasks']} 个检查点通过哈希验证，真实中断 {runtime['interrupted']} 项。合计拟合 {runtime['fit_seconds']:.1f} 秒。
  RF 最大重载差 {runtime['by_model']['rf']['max_reload_difference']:.3g}，XGBoost {runtime['by_model']['xgb']['max_reload_difference']:.3g}。
- **{suite['passed']} 项测试通过**。验证了原有 13 个模块，生成 15 张英文学术图的 PNG/SVG。
- Phase 4 历史报告及文件均保持原状。原始数据、患者预测及模型未进入 Git。影像研究项目保持原状。
- 本地提交 {head}。配置锁 SHA-256 {sha256(LOCK)}。本阶段结束于 Phase 5。

[完整比较](phase05/09_VALIDATION_COMPARISON_REPORT.md) · [设备与资源](phase05/05_RESOURCE_AND_DEVICE_REPORT.md) · [配置锁](phase05/PHASE05_CONFIG_LOCK.json) · [模型及检查点](phase05/MODEL_ARTIFACT_MANIFEST.json) · [图表](phase05/FIGURES_RECEIPT.json) · [验收](phase05/acceptance.json)
""",encoding="utf-8")
    rows = json.loads(comparison.to_json(orient="records"))
    write_json(OUT/"acceptance.json",{"phase":5,"complete":True,"git_commit":head,"run":bundle["run"]["id"],
        "source_git":bundle["lock"]["source_git"],"phase04_verified":True,"frozen_data":True,
        "config_lock_sha256":sha256(LOCK),"selection":selection,"models":rows,"runtime":runtime,
        "oof_rows_each":63303,"validation_rows":13557,"partition_counts":frozen["partition_counts"],
        "raw_files":frozen["lineage"]["raw_files"],"split_lock_sha256":frozen["split_sha256"],
        "test_sealed":True,"test_decoded":False,
        "test_scored":False,"formal_calibration":False,"shap":False,"phase06_started":False,"git_pushed":False,
        "tests":suite | {"coverage":int(total[1]),"module_coverage":coverage},
        "figures":fingerprints(OUT/"figures"),"ui":browser,"governance":bundle["governance"],
        "report_sha256":sha256(report),"artifact_manifest_sha256":sha256(OUT/"MODEL_ARTIFACT_MANIFEST.json")})
    print(head,runtime["fit_count"],suite["passed"])
