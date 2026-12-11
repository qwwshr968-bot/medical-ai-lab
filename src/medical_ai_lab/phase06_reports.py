"""Phase 6 manuscript-facing reports and acceptance from immutable evidence."""
import re
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from PIL import Image

from .core import OUTPUTS,ROOT,write_json
from .partition import read_json
from .phase04_data import DUMMY,LR
from .phase04_publish import git
from .phase04_run import VALIDATION_LABEL
from .phase05_data import OUT as PHASE05,RF,XGB
from .phase06_data import AUDIT,DRAFT,LOCK,MODELS,OUT,PROTOCOL,checked_lock
from .phase06_figures import draw_all
from .phase06_optimization import audit_opportunities
from .phase06_run import EVAL,MAPS,checked_evaluation
from .publication import fingerprints
from .uci_reports import md_table
from .uci_source import sha256


def number(value,precision=6):
    return "N/A" if pd.isna(value) else f"{value:.{precision}f}"


def doc(filename,title,text):
    (OUT/f"{filename}.md").write_text(f"# {title}\n\nBaseline 001 · Phase 6\n\n{text.strip()}\n",encoding="utf-8")


def ranges(points):
    integers = sorted(round(float(p)*100) for p in points)
    if not integers:
        return "—"
    runs = np.split(integers,np.flatnonzero(np.diff(integers)!=1)+1)
    return "、".join(f"{s[0]}%" if len(s)==1 else f"{s[0]}–{s[-1]}%" for s in runs)


def reports(lock,result,optimization):
    cfg = lock["config"]
    review = read_json(AUDIT)
    rows = result["results"]
    lookup = {(r["model_id"],r["method"]):r for r in rows}
    calib = md_table(("模型","概率","Brier","Log Loss","ECE","截距","斜率","平均风险","事件率","AP","AUROC","分箱","不同概率数"),[
        (item["model_id"],item["method"],*(number(item[k]) for k in ("brier","log_loss","ece","intercept","slope")),
         f"{item['mean_risk']:.3%}",f"{item['event_rate']:.3%}",number(item["ap"]),number(item["auroc"]),
         item["effective_bins"],item["distinct_probability_count"]) for item in rows
    ])
    delta = md_table(("模型","方法","损失","差值 · 校准－原始","95% 患者聚类百分位区间"),[
        (v["model_id"],v["method"],v["metric"],f"{v['difference']:+.8f}",
         f"[{v['lower_95']:+.8f}, {v['upper_95']:+.8f}]") for v in result["paired_losses"]
    ])
    bdiff = lambda m,k: lookup[m,k]["brier"]-lookup[m,"original"]["brier"]
    ldiff = lambda m,k: lookup[m,k]["log_loss"]-lookup[m,"original"]["log_loss"]
    notes = f"""
LR isotonic 的 Brier 差为 {bdiff(LR,'isotonic'):+.6f}，Log Loss 差为 {ldiff(LR,'isotonic'):+.6f}。
LR isotonic 的 AP 从 {lookup[LR,'original']['ap']:.6f} 变为 {lookup[LR,'isotonic']['ap']:.6f}。
RF sigmoid 的 Brier 差为 {bdiff(RF,'sigmoid'):+.6f}，Log Loss 差为 {ldiff(RF,'sigmoid'):+.6f}。
XGBoost 两种映射的 Brier 均略高于原始概率。Isotonic 可降低 ECE，同时略微提高损失。分箱误差与逐记录评分反映不同性质。

Sigmoid 在每个实际模型上的斜率均为正，排序保持。Isotonic 把不同输入映到相同概率，观测 AP／AUROC 可因平局而改变。Dummy 的概率恒定，斜率不可辨识。整体截距及斜率无法替代风险分箱检查。
"""
    maps = read_json(OUT/"CALIBRATOR_MANIFEST.json")
    fit_table = md_table(("模型","方法","Train 记录","映射摘要","SHA-256"),[
        (model,method,item["train_records"],
         f"截距 {item['intercept']:.6f}，斜率 {item['slope']:.6f}" if method=="sigmoid"
         else f"{item['threshold_count']} 个阈点，{item['distinct_fitted_levels']} 个拟合水平",
         item["artifact_sha256"]) for model,methods in maps["models"].items() for method,item in methods.items()
    ])
    doc("02_CALIBRATION_REPORT","概率校准与患者级配对评估",f"""
复核 56 套 Train 候选 OOF 和相应原始 Fold 文件。每套有 63,303 条住院、45,249 位患者和 7,054 条阳性。对应折拟合和预处理排除该患者。模型候选选择使用同一批折，校准训练概率具有选择依赖。
理想方案需要患者级外层折、各外层训练子集重新拟合预处理及内层选参。完整五外层 × 五内层按原预算约 1,390 次额外基础模型拟合。本阶段使用预先登记的探索性替代设计，未重拟合基础模型。

六个映射只使用已冻结的 Train OOF 行。校准模型冻结于 {maps['frozen_utc']}，之后评估置于 {result['evaluated_utc']}（UTC），四模型共用 13,557 条 Validation 住院。
Sigmoid 为在裁剪后的原始概率 logit 上拟合的非加权截距与单变量逻辑映射。Isotonic 使用非递减回归，超出训练分数范围时按最邻近端点处理。校准器与保存预测的哈希见清单。

{fit_table}

**{VALIDATION_LABEL}**

使用相同 Phase 5 定义比较 Brier、Log Loss、AP 和 AUROC，并重新验证四个原始结果。
截距用固定斜率为 1 的偏移诊断，另以联合回归估计诊断斜率。ECE 为最多十个等频箱的样本加权绝对误差，概率平局不拆分；各方法边界和有效箱数可不同。

{calib}

{notes}

采用 2,000 次成对患者聚类重采样，每次保留被抽中患者的全部住院。区间条件于固定映射和固定 Validation 预测，并未重估候选搜索或训练不确定性。以下为逐项区间，没有多重性调整或显著性判定。

{delta}

[校准结果](CALIBRATION_RESULTS.csv) · [分箱](tables/RELIABILITY.csv) · [校准器清单](CALIBRATOR_MANIFEST.json) · [校准方法参考](https://pubmed.ncbi.nlm.nih.gov/31842878/)
""")
    dca = pd.DataFrame(result["dca"])
    display = [i/100 for i in cfg["dca"]["display_points"]]
    grid_table = []
    benefit_spans = []
    for (m,method), group in dca.groupby(["model_id","method"],sort=False):
        by = group.set_index("threshold")
        grid_table.append((m,method,*(number(by.loc[x,"net_benefit"]) for x in display)))
        dominates = group.net_benefit.gt(np.maximum(group.treat_all,group.treat_none)+1e-12)
        benefit_spans.append((m,method,ranges(group.loc[dominates & group.threshold.le(.3),"threshold"])))
    refs = dca.drop_duplicates("threshold").set_index("threshold")
    for name,key in [("Treat-all","treat_all"),("Treat-none","treat_none")]:
        grid_table.append((name,"—",*(number(refs.loc[x,key]) for x in display)))
    benefits = md_table(("模型或策略","概率",*(f"{v:.0%}" for v in display)),grid_table)
    xgb_dca = dca.loc[dca.model_id.eq(XGB)].set_index(["method","threshold"]).net_benefit
    dominance = md_table(("模型","概率","在 1–30% 网格中同时超过两条参照的点"),benefit_spans)
    tech = md_table(("模型","概率","TN","FP","FN","TP","Sensitivity","Specificity","Precision","F1"),[
        (r["model_id"],r["method"],*(r[k] for k in ("tn","fp","fn","tp")),
         *(number(r[k],4) for k in ("sensitivity","specificity","precision","f1"))) for r in result["technical"]
    ])
    doc("03_DCA_REPORT","探索性决策曲线与阈值敏感性",f"""
**{VALIDATION_LABEL}**

在同一 13,557 次住院、1,524 次早期再入院上计算每次住院的净收益。概率 ≥ pt 时标记行动，
NB = TP/N − FP/N × pt/(1−pt)。Treat-all 等于事件率减非事件率乘阈值赔率，Treat-none 为零。
每个活动模型展示原始、Sigmoid 和 Isotonic，共九条模型曲线。完整网格为 1%–99%，以 1 个百分点步进。

{benefits}

{dominance}

在 10% 探索点，原始 XGBoost 的净收益为 {xgb_dca.loc['original',.10]:.6f}，
XGBoost Isotonic 为 {xgb_dca.loc['isotonic',.10]:.6f}，Treat-all 为 {refs.loc[.10,'treat_all']:.6f}，Treat-none 为 0。
到 15% 时，XGBoost Isotonic 的净收益略低于同模型原始概率。校准变化的方向可随阈值改变。

区间只表示上表网格点上的描述性结果。即使某个点相对两条参照净收益更高，真实干预效果、资源约束和可接受的风险范围仍待临床确认。校准前后的损失差也不构成这类证据。没有据此调整模型参数或选临床阈值。

## 0.50 技术参照

{tech}

分母为零的 Precision 记 N/A。其余阈值的敏感度和特异度全部为探索分析。
[完整净收益与分类指标](DCA_RESULTS.csv) · [参照公式](tables/DCA_REFERENCES.csv) · [决策曲线方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC6123195/)
""")
    missing = pd.DataFrame(optimization["missingness"]["labels"])
    lab_rows = []
    for lab, data in missing.groupby("lab",sort=False):
        for level in ["not recorded as measured","measured normal","measured abnormal"]:
            sample = data[data.measurement.eq(level)]
            n, events = int(sample.n.sum()),int(sample.events.sum())
            lab_rows.append((lab,level,f"{n:,}",f"{n/optimization['train_rows']:.2%}",events,f"{events/n:.2%}"))
    lab_table = md_table(("化验","记录状态","住院","占 Train","阳性","观察事件率"),lab_rows)
    p5_table = pd.read_csv(PHASE05/"FOUR_MODEL_COMPARISON.csv").set_index("model_id")
    rf=optimization["search"]["rf"]
    xgb=optimization["search"]["xgb"]
    risk=optimization["selected_lr_oof_high_risk_decile"]
    doc("04_MODEL_OPTIMIZATION_ASSESSMENT","建模性能瓶颈与优化机会",f"""
## 排序增量与成本

Phase 5 的 XGBoost 对 LR 的开发 Validation AP 增量为
{p5_table.loc[XGB,'validation_ap']-p5_table.loc[LR,'validation_ap']:+.6f}。
RF 增量为 {p5_table.loc[RF,'validation_ap']-p5_table.loc[LR,'validation_ap']:+.6f}。
Phase 5 全 Train 拟合耗时 LR {p5_table.loc[LR,'full_train_fit_seconds']:.2f} 秒、
RF {p5_table.loc[RF,'full_train_fit_seconds']:.2f} 秒、XGBoost {p5_table.loc[XGB,'full_train_fit_seconds']:.2f} 秒。
当前最重要的是检验有限的排序增量能否在严格嵌套和患者级比较下重现。
Train 上选定 LR 的 OOF 风险最高约十分位含 {risk['n']:,} 条记录，事件率 {risk['event_rate']:.2%}，仅覆盖 {risk['recall_at_decile']:.2%} 的阳性。
这项描述性集中度受到搜索依赖，提供了在固定资源预算下设计未来 Precision@K／Recall@K 的参考。
来源结局无法完整捕获跨系统住院、真实原因或计划性。受限评估与现有信息量为合理瓶颈解释，尚不能区分各原因的贡献。

## 搜索与加权

XGBoost 最佳 {xgb['phase05_trial']} 的 800 轮和 0.01 学习率在冻结网格边界。局部搜索建议保留已拟合参考，
探索 800/1000/1200 轮、0.005/0.01/0.02 学习率、深度 3/4/5、min_child_weight 1/3/5。
原搜索平均折 AP 范围 {xgb['cv_ap_min']:.6f}–{xgb['cv_ap_max']:.6f}，候选多参数协同变化，边界不足以证明扩域可改善表现。
RF 最佳 {rf['phase05_trial']} 使用深度 8 和最小叶 20，提示有约束的树值得保留。
RF 候选平均折 AP 范围 {rf['cv_ap_min']:.6f}–{rf['cv_ap_max']:.6f}。将浅树、大叶节点的局部候选视作较低优先级对照。
另行比较 LR/RF class_weight 和 XGBoost scale_pos_weight。固定负类 1，候选正类 1、1.5、2、3。各折使用相同自然分布的 held-out 记录。
预先关注 AP、给定资源份额的敏感度及 Precision、Brier 和校准。权重会影响预测概率，后续概率映射必须独立评价。

## 特征、缺失及表达

保留全部 38 个现用字段与 173 列全 Train 编码。年龄区间保持类别；任何有序编码只能使用其区间意义，不能虚构精确年龄。
归一化来自拟合分区，树模型保持原数值含义。全量 one-hot 无省略参考类，保留未知和缺失语义。
XGBoost 输入为显式 dense float32，0 表示真实计数零或类别未出现，NaN 按缺失处理。
优先审查既往住院次数非线性、急诊和住院利用交互、年龄与既往利用交互，以及用药表达的稀有状态重叠。
候选包括既往住院分段、临床可解释的用药变化组别和化验记录状态。
检查变量在完成出院时能否使用，禁止基于未来 encounter 或跨全数据累计得出特征。
每个新增派生项需要独立 Schema 和版本，保留原来 38 个字段的身份。

{lab_table}

未记录检测与年龄、性别、既往入院、既往急诊和用药状态的关系见分层统计。血糖和 HbA1c 的各组事件率方向不同，
检测和阳性结局可以共同受到病情、护理流程及编码影响，观察结果不足以辨别缺失机制。None 保留为未记录测量，与正常值分离。
单独的 missingness indicator 需在患者级嵌套实验中与当前已有的 None 独热列比较，以检验能否提供增量及跨分区稳定性。

[优化完整 JSON](MODEL_OPTIMIZATION_ASSESSMENT.json) · [化验分层表](tables/TRAIN_GLYCEMIC_BY_CONTEXT.csv) · [既往利用](tables/TRAIN_PRIOR_UTILIZATION.csv) · [冻结字段审查](tables/TRAIN_FROZEN_FEATURE_REVIEW.csv)
""")
    (OUT/"MODEL_OPTIMIZATION_ASSESSMENT.md").write_bytes((OUT/"04_MODEL_OPTIMIZATION_ASSESSMENT.md").read_bytes())
    doc("05_OPTIMIZATION_PROTOCOL_DRAFT","后续实验协议草案",f"""
状态为待审批。当前阶段只生成候选，草案设置 training_authorized=false。

1. 优先在 Train 内，以固定种子 42 进行 5×5 患者级嵌套检验。每内折独立拟合转换器，仅以平均 AP 排名。外折验证患者与拟合、预处理及选参分离。冻结并报告各外折的所选参数及表现。
2. 第一比较保留天然类比例的 LR C=0.01 与冻结的 XGBoost。单独提交 XGBoost 局部搜索预算，纳入已选参照加 15 个无重复种子候选。RF 局部搜索纳入参照加 11 个候选，在 XGBoost 和 LR 对照后考虑。先登记候选、预算、复杂度破同分与时间资源边界。
3. 类别加权作为独立实验臂。权重以 Train 内患者折选择，每次只改变批准的加权策略。固定外折对照，评价 AP、AUROC、Brier、Log Loss、校准诊断，以及经批准的 K 资源比例下 Precision 和 Recall。
4. 特征变体获得新的 Schema SHA-256、临床依据和出院时点审查。一次比较一个推理明确的变体。单独建立测量状态敏感性臂，保留临床结果类别，并寻找缺失假设下的稳定性。
5. 外折用成对患者聚类 2,000 次估计差值。锁定最终概率校准策略和经专家认可的干预场景后，再申请独立 Test。现有 Development Validation 只保留为阶段证据，无额外参数反复挑选。

[已登记 Phase 6 协议](../../{PROTOCOL.relative_to(ROOT).as_posix()}) · [非执行型候选配置](../../{DRAFT.relative_to(ROOT).as_posix()})
""")
    return {"table":calib,"notes":notes,"dca":benefits,"dominance":dominance}


def prepare():
    lock = checked_lock()
    result = checked_evaluation()
    optimization = audit_opportunities(result)
    figures = OUT/"figures"
    receipt = OUT/"FIGURE_MANIFEST.json"
    generator = sha256(ROOT/"src/medical_ai_lab/phase06_figures.py")
    existing = read_json(receipt) if receipt.is_file() else {}
    if existing.get("generator_sha256")!=generator or existing.get("files")!=fingerprints(figures):
        draw_all(figures,result,lock["config"])
        write_json(receipt,{"generator_sha256":generator,"files":fingerprints(figures)})
    summary = reports(lock,result,optimization)
    return lock,result,summary


def finish(lock,result,summary):
    suite = read_json(OUT/"test_evidence/pytest-summary.json")
    stdout = (OUT/"test_evidence/pytest.log").read_text(encoding="utf-8")
    total = re.search(r"^TOTAL\s+\d+\s+\d+\s+(\d+)%",stdout,re.MULTILINE)
    coverage = {m:int(v) for m,v in re.findall(r"medical_ai_lab[\\/]([\w]+)\.py\s+\d+\s+\d+\s+(\d+)%",stdout)}
    ui = read_json(OUT/"UI_PREVIEW/browser-check.json")
    if (suite["exit_code"] or suite["passed"]<132 or suite["skipped"] or not total
            or not ui["completed_after_reload"] or len(ui["pages"])!=13 or len(ui["screenshots"])<9):
        raise ValueError("Missing completed regression or workbench evidence")
    figures = OUT/"figures"
    pngs,svgs = sorted(figures.glob("*.png")),sorted(figures.glob("*.svg"))
    if len(pngs)!=10 or [p.stem for p in pngs]!=[p.stem for p in svgs]:
        raise ValueError("Figure set not complete")
    for path in pngs+[OUT/"UI_PREVIEW"/name for name in ui["screenshots"]]:
        with Image.open(path) as image:
            image.verify()
    for svg in svgs:
        if not ElementTree.parse(svg).getroot().tag.endswith("}svg"):
            raise ValueError("Invalid SVG")
    head = git("rev-parse","HEAD")
    if git("status","--porcelain") or git("ls-files","--","data","outputs"):
        raise ValueError("Uncommitted or private material in final source")
    doc("06_TEST_REPORT","自动化测试及工作站核验", f"""
{suite['passed']} 项通过，{suite['failures']} 项失败、{suite['errors']} 项错误、{suite['skipped']} 项跳过。
耗时 {suite['wall_seconds']:.3f} 秒，主进程覆盖率 {total[1]}%。保留历史 120 项。
实测读取六份校准器及其 Train OOF 训练身份，重放保存的 Validation 概率。验证全部参考策略的公式、0.50 平局、概率边界、缺失机制提案版本隔离和封存保护。
实际浏览器核验校准、DCA、技术阈值、优化提案与阶段报告。工作站保留原 13 个模块。
[测试日志](test_evidence/pytest.log) · [浏览器记录](UI_PREVIEW/browser-check.json)
""")
    overview = f"""
Phase 6 已完成。56 套历史候选 OOF 和四套 Validation 预测均通过对齐与身份核对。
六份校准器仅使用选定模型的 Train OOF，冻结后才评价同一批 **13,557 条 Validation 住院**。基础分类器拟合数为 0，Test 保持封存。

## {VALIDATION_LABEL}

{summary['table']}

{summary['notes']}

在本次 Validation 上，原始 XGBoost 的 Brier 和 Log Loss 仍是四个原始模型中最低。LR Isotonic 相对本模型的原始概率评分改善。两种 XGBoost 映射未同时降低这两项逐住院损失。研究解释须结合患者级区间与同批折选参依赖。正式校准方案和临床阈值仍待批准。

## 决策曲线与后续研究

{summary['dca']}

同一阈值的不同净收益属于开发阶段的探索性点估计。研究重点为 LR 与 XGBoost 的嵌套复核，以及临床可用的出院时特征表达与缺失机制，不据本次 Validation 再调参。优化草案、候选和特征变体均未执行。

## 验收

- 2,000 次患者级配对重采样完成。全部 10 张真实 Validation 图发布为 PNG 与 SVG。工作站记录 {len(ui['screenshots'])} 张实际浏览器截图。
- {suite['passed']} 项测试通过，0 失败、0 跳过。Phase 4 和 Phase 5 交付文件保持原字节。原始数据、cohort_v1、split_v1 与冻结特征规则通过指纹复核。
- 本地提交 {head}，配置锁 SHA-256 {sha256(LOCK)}。未开始第二轮拟合或 SHAP，未解封 Test。

Predictor availability at discharge was assumed based on the original dataset documentation. As individual medication and coding timestamps were unavailable, the temporal availability of all predictors could not be independently verified.
"""
    doc("01_PHASE06_REPORT","概率校准、决策曲线与优化机会",overview)
    report = OUTPUTS/"PHASE06_REPORT.md"
    links = ("[校准报告](phase06/02_CALIBRATION_REPORT.md) · [决策曲线报告](phase06/03_DCA_REPORT.md) · "
             "[优化机会](phase06/04_MODEL_OPTIMIZATION_ASSESSMENT.md) · [后续协议草案](phase06/05_OPTIMIZATION_PROTOCOL_DRAFT.md) · "
             "[测试](phase06/06_TEST_REPORT.md) · [验收](phase06/acceptance.json)")
    report.write_text("# Medical AI Lab · Baseline 001 · Phase 6\n"+overview+"\n"+links+"\n",encoding="utf-8")
    write_json(OUT/"acceptance.json",{"phase":6,"complete":True,"git_commit":head,"study_source_git":lock["git_source"],
        "phase05_integrity_verified":True,"historical_phase04_phase05_unchanged":True,
        "oof_candidate_files_verified":len(read_json(AUDIT)["all_oof"]),"calibration_fit_scope":"selected grouped Train OOF",
        "nested_cross_fitting":False,"validation_fit_used":False,"calibrators":6,"base_classifier_fits":0,
        "train_oof_rows_per_model":63303,"validation_counts":result["validation_counts"],
        "test_sealed":True,"test_decoded":False,"test_scored":False,"clinical_threshold_selected":False,
        "optimization_executed":False,"shap_executed":False,"next_phase_started":False,"git_pushed":False,
        "config_lock_sha256":sha256(LOCK),"calibrator_manifest_sha256":sha256(OUT/"CALIBRATOR_MANIFEST.json"),
        "private_mapping_checkpoint_sha256":sha256(MAPS/"COMPLETE.json"),
        "private_validation_checkpoint_sha256":sha256(EVAL/"COMPLETE.json"),"report_sha256":sha256(report),
        "calibration_summary":[{key:row[key] for key in ("model_id","method","brier","log_loss","ece",
            "intercept","slope","ap","auroc","effective_bins")} for row in result["results"]],
        "bootstrap_replicates":lock["config"]["bootstrap"]["replicates"],
        "dca_points_per_active_variant":len({row["threshold"] for row in result["dca"]}),
        "required_outputs_sha256":{path.name:sha256(path) for path in list(OUT.glob("0[1-6]_*.md"))+
            [OUT/name for name in ("CALIBRATION_RESULTS.csv","DCA_RESULTS.csv","MODEL_OPTIMIZATION_ASSESSMENT.json")]},
        "tests":suite|{"line_coverage":int(total[1]),"module_coverage":coverage},
        "figures":fingerprints(figures),"ui":ui | {"screenshot_sha256":fingerprints(OUT/"UI_PREVIEW")},
        "tables":fingerprints(OUT/"tables")})
    print(head,suite["passed"],len(pngs))
