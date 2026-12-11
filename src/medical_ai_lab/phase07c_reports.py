"""Phase 7C research reports and release checks."""
from pathlib import Path
import re
import shutil
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr

from .core import OUTPUTS, ROOT, write_json
from .partition import read_json
from .phase04_publish import git
from .phase07c_data import ASSOC, EXPLAIN, LOCK, OUT, PROTOCOL
from .phase07c_figures import draw, label
from .phase07c_publish import publish
from .publication import fingerprints
from .uci_reports import md_table
from .uci_source import sha256


TABLES = OUT/"tables"
GROUPS = {"A":"人口学","B":"既往医疗利用","C":"本次住院与入院信息","D":"检验信息","E":"用药及治疗"}
MODELS = {"lr":"Logistic Regression","rf":"Random Forest","xgb":"XGBoost"}


def fmt(number,digits=5):
    return "—" if pd.isna(number) else f"{number:.{digits}f}"


def share(number):
    return "—" if pd.isna(number) else f"{number:.2%}"


def pval(number):
    return "—" if pd.isna(number) else f"{number:.3g}"


def read(path):
    return pd.read_csv(path,keep_default_na=False,na_values=[""])


def doc(key,title,body):
    (OUT/(key+".md")).write_text(f"# {title}\n\nDevelopment Research Analysis · Baseline 001\n\n{body.strip()}\n",encoding="utf-8")


def or_table(selected):
    return md_table(("变量","比较水平","参考","OR","95% CI","原始 p","FDR q","住院"),[
        (r.variable,r.level,r.reference,fmt(r.odds_ratio,3),f"[{fmt(r.lower_95,3)}, {fmt(r.upper_95,3)}]",
         pval(r.p_value),pval(r.fdr_p),f"{r.n:,}") for r in selected.itertuples()])


def adjusted_summary(a):
    D = a.loc[a.model.eq("Model D")]
    focal = ["number_inpatient","number_emergency","number_outpatient","age","time_in_hospital",
             "A1Cresult","max_glu_serum","insulin","num_medications","diabetesMed","num_lab_procedures"]
    focus = D.loc[D.test.eq("contrast")&D.variable.isin(focal)]
    observed = D.loc[D.test.eq("omnibus")&D.fdr_p.lt(.05)]
    return D,focus,observed


def draft():
    bundle = publish()
    for source,name in ((ASSOC,"CLINICAL_ASSOCIATION_PLAN.yaml"),(EXPLAIN,"SHAP_ANALYSIS_PLAN.yaml"),
                        (PROTOCOL,"PHASE07C_ANALYSIS_PROTOCOL.md")):
        shutil.copyfile(source,OUT/name)
    figure_path = OUT/"figures"
    receipt = OUT/"FIGURE_MANIFEST.json"
    sig = sha256(ROOT/"src/medical_ai_lab/phase07c_figures.py")
    before = read_json(receipt) if receipt.exists() else {}
    if before.get("generator_sha256")!=sig or before.get("files")!=fingerprints(figure_path):
        draw(bundle)
        write_json(receipt,{"generator_sha256":sig,"files":fingerprints(figure_path)})
    return bundle,reports(bundle)


def reports(bundle):
    assoc = read(OUT/"UNIVARIABLE_OR_RESULTS.csv")
    mult = read(OUT/"MULTIVARIABLE_OR_RESULTS.csv")
    diagnostic = read(TABLES/"STATISTICAL_MODEL_DIAGNOSTICS.csv")
    lab = read(TABLES/"LABORATORY_OR_RESULTS.csv")
    count = read(TABLES/"NONLINEAR_AND_LAB_COUNTS.csv")
    nl = read(TABLES/"NONLINEAR_OR_RESULTS.csv")
    table2 = read(OUT/"TABLE_2_OUTCOME_STRATIFIED.csv")
    boot = read(OUT/"PAIRED_BOOTSTRAP_RESULTS.csv")
    ab = read(OUT/"FEATURE_GROUP_ABLATION_RESULTS.csv")
    runtime = bundle["runtime"]
    common = bundle["inference"]["adjusted_common_n"]
    D,focus,significant = adjusted_summary(mult)
    comparison = []
    for r in D.loc[D.test.eq("contrast")&D.variable.isin(["number_inpatient","number_emergency","number_outpatient",
                             "time_in_hospital","A1Cresult","max_glu_serum","insulin","num_medications"])].itertuples():
        old=assoc.loc[assoc.variable.eq(r.variable)&assoc.test.eq("contrast")&assoc.level.eq(r.level)]
        if len(old):
            o=old.iloc[0]
            comparison.append((r.variable,r.level,fmt(o.odds_ratio,3),fmt(r.odds_ratio,3),
                           f"[{fmt(r.lower_95,3)}, {fmt(r.upper_95,3)}]",pval(r.fdr_p)))
    contrast_table = md_table(("变量","对照","未调整 OR","Model D OR","聚类 95% CI","FDR q"),comparison)
    demo = table2.loc[table2.variable.isin(["time_in_hospital","number_inpatient","number_emergency","number_outpatient","num_medications"])]
    obs_table = md_table(("变量","是否早期再入院","n","中位数","Q1–Q3","Mean (SD)"),[
        (r.variable,"是" if r.early else "未记录",f"{r.n:,}",fmt(r.median,2),f"{fmt(r.q1,2)}–{fmt(r.q3,2)}",
         f"{fmt(r.mean,2)} ({fmt(r.sd,2)})") for r in demo.itertuples()])
    lab_rows = count.loc[count.variable.isin(["A1Cresult","max_glu_serum"])]
    lab_table = md_table(("化验","原始记录","住院","患者","事件","比例"),[
        (r.variable,r.level,f"{r.n:,}",f"{int(r.patients):,}",f"{r.events:,}",share(r.event_rate)) for r in lab_rows.itertuples()])
    add = bundle["checks"]
    err = md_table(("模型","输出","SHAP 批次","最大重构误差","最大的概率误差"),[
        (MODELS[f],add["definitions"][f]["output"],sum(r["family"]==f for r in add["batches"]),
         f"{max(r['errors']['original_max'] for r in add['batches'] if r['family']==f):.3g}",
         f"{max(r['errors']['probability_max'] for r in add['batches'] if r['family']==f):.3g}") for f in MODELS])
    imp = bundle["importance"]
    orig = imp.loc[imp.level.eq("original")]
    top = md_table(("模型","前五个原始变量"),[(MODELS[f],"、".join(orig.loc[orig.family.eq(f),"name"].head(5))) for f in MODELS])
    ranks = bundle["agreement"]
    cross = ranks.loc[ranks.kind.eq("between_families")]
    agree = md_table(("模型对","Spearman ρ","Top 10 重合","Top 20 重合"),
                     [(f"{r.left.upper()} / {r.right.upper()}",fmt(r.spearman,3),r.top10_overlap,r.top20_overlap)
                      for r in cross.itertuples()])
    agreement_stats = ranks.loc[ranks.kind.eq("within_family")].groupby("family").spearman.agg(["min","median","max"])
    stable = md_table(("模型","折间最小 ρ","中位 ρ","最大 ρ"),[(MODELS[k],*(fmt(v,3) for v in r))
                      for k,r in agreement_stats.iterrows()])
    perm = bundle["perm"]
    cross_metric = []
    for f in MODELS:
        s=orig.loc[orig.family.eq(f),["name","rank"]].merge(
            perm.loc[perm.family.eq(f)&perm.kind.eq("variable"),["name","rank"]],on="name",suffixes=("_shap","_perm"))
        cross_metric.append((MODELS[f],fmt(spearmanr(s.rank_shap,s.rank_perm).statistic,3),
                             int((s.rank_shap.le(10)&s.rank_perm.le(10)).sum())))
    shap_perm = md_table(("模型","SHAP 与排列的 ρ","Top 10 重合"),cross_metric)
    ab_rows=boot.loc[boot.metric.eq("ap")]
    ab_table = md_table(("模型","比较","AP Δ","配对 95% 区间","正向外折"),[
        (MODELS[r.family],f"{r.left} − {r.right}",fmt(r.value,6),f"[{fmt(r.lower_95,6)}, {fmt(r.upper_95,6)}]",
         f"{r.outer_positive}/5") for r in ab_rows.itertuples()])
    primary_ab = ab_rows.loc[ab_rows.left.eq("ADD_E")&ab_rows.right.str.startswith("DROP")]
    first_increment = ab_rows.loc[ab_rows.left.eq("ADD_B")&ab_rows.right.eq("ADD_A")]
    utilization = "。".join(f"{MODELS[r.family]} 增加 {r.value:+.5f}（95% 区间 [{r.lower_95:+.5f}, {r.upper_95:+.5f}]）"
                            for r in first_increment.itertuples())
    group_summary = md_table(("模型","去除内容","完整模型 AP 减去删组 AP","配对 95% CI"),[
        (MODELS[r.family],GROUPS[r.right[-1]],fmt(r.value,6),f"[{fmt(r.lower_95,6)}, {fmt(r.upper_95,6)}]")
        for r in primary_ab.itertuples()])
    perm_groups = perm.loc[perm.kind.eq("group")]
    p_tab=md_table(("模型","扰动组","平均 AP 降幅","折间 SD"),
                   [(MODELS[x.family],GROUPS[x.name[-1]],fmt(x.ap_mean,6),fmt(x.ap_std,6)) for x in perm_groups.itertuples()])
    with_outcomes=md_table(("案例","模型","分位区间","模型概率","记录事件","最主要正向贡献"),[
        (c["case"],MODELS[c["family"]],c["risk_band"],share(c["probability"]),c["outcome"],
         next((r["name"] for r in c["contributions"] if r["value"]>0),"—")) for c in bundle["cases"]])
    inference=bundle["inference"]
    rare = diagnostic.loc[diagnostic.status.ne("converged")]
    unsupported = md_table(("研究模型","原因"),[(x.model,x.limitation) for x in rare.itertuples()])
    stat_quality = diagnostic.loc[diagnostic.model.isin([f"Model {m}" for m in "ABCD"])]
    quality = md_table(("模型","住院","事件","患者","参数","秩","最大 VIF","收敛状态"),[
        (x.model,x.n,x.events,x.patients,fmt(x.parameters,0),fmt(x.rank,0),fmt(x.max_vif,2),x.status)
        for x in stat_quality.itertuples()])
    matrix=bundle["integrated"]
    class_counts = "、".join(f"{k}（{v}）" for k,v in matrix.evidence_class.value_counts().sort_index().items())
    categories = bundle["structures"]["DEPENDENCE_PATTERNS"]
    pick = categories.loc[categories.family.eq("xgb")&categories.name.eq("number_inpatient")]
    inpatient_direction=md_table(("既往住院档","公共样本 n","SHAP 中位数（log-odds）","完整 Train 事件率"),
                                 [(r.level,r.n,fmt(r.median),share(r.observed_train_rate)) for r in pick.itertuples()])
    age = focus.loc[focus.variable.eq("age")]
    age_supported = age.loc[age.fdr_p.lt(.05)]
    age_text = "、".join(f"{r.level} OR {r.odds_ratio:.3f}" for r in age_supported.itertuples()) or "无"
    lab_key = lab.loc[lab.test.eq("contrast")&lab.model.str.endswith("measurement adjusted")]
    medication = primary_ab.loc[primary_ab.right.eq("DROP_E")]
    medication_text = "。".join(f"{MODELS[r.family]} 的完整减删组 AP 为 {r.value:+.5f}"
                                + ("，区间包含零" if r.lower_95<=0<=r.upper_95 else
                                   "，区间高于零" if r.lower_95>0 else "，区间低于零") for r in medication.itertuples())
    directions = bundle["structures"]["SHAP_DIRECTION"]
    direction_summary = md_table(("对照变量","参考 → 对照","LR","RF","XGBoost"),[
        (name,f"{part.reference.iloc[0]} → {part.comparison.iloc[0]}",*(part.set_index("family").loc[f,"direction"] for f in MODELS))
        for name,part in directions.loc[directions.name.isin(["number_inpatient","number_emergency","number_outpatient",
            "A1Cresult","max_glu_serum","insulin"])].groupby("name",sort=False)])
    root = f"""
本阶段分析使用冻结 Train 的 63,303 条住院、45,249 位患者和 7,054 个早期事件。十五个历史外折估计器的固定预测经过逐条重放核对。
统计分析单位为住院，稳健协方差和配对 Bootstrap 按患者聚类。所有正式结果属于开发研究。

## 与早期再入院的临床统计关联

Model D 使用 {common:,} 条共同分析样本。整体变量检验经 FDR 校正后 q < 0.05 的变量为 **{"、".join(significant.variable) or "无"}**。
下表同列比较未调整与已调整结果。年龄是记录年龄组，OR 衡量 odds 的比例变化，不能按风险比例解读。

{contrast_table}

以 [60–70) 为参照，年龄水平校正后 q < 0.05 的对照为 {age_text}。年龄没有转换为连续值，组间差异不应被简化为固定的每十岁效应。

{lab_table}

检测/未检测整体对照及只在已检测人群中的各结果对照分别估计。检测结果受医嘱指征、检测选择、照护流程和信息记录影响，
缺乏医院级标识和精确时序，无法将组间差异归因于实施化验。未检测保持自己的类别。

{or_table(lab_key)}

## 三模型如何使用临床信息

比较样本为 {add['sample_patients']:,} 名外折患者及 {add['sample_rows']:,} 次住院，阳性 {add['sample_events']:,} 次。
以下排名基于每条记录内先合并同一原始变量的有符号贡献，再计算绝对值均值。LR 和 XGBoost 保留 log-odds，RF 保留正类概率。

{top}

{stable}

{agree}

{shap_perm}

{direction_summary}

{inpatient_direction}

统计关联与贡献曲线由不同量定义。分层贡献图描述可能的交互，未将其当作正式交互 Shapley 值或因果效应。
患者示例采用预设高低分位数与观察结局抽取。低风险早期再入院和高风险未记录再入院案例均保留，
可能反映测量选择、病例异质性、模型信号强度有限、以及院外或跨机构随访信息不足。无法推断个别患者的未记录情况。

## 临床信息组的预测增量

在预先规定的加组顺序中，既往医疗利用是两模型最大的增量来源。人口学模型加入既往利用后，{utilization}。

{group_summary}

用药及治疗组的检验结果如下。{medication_text}。组别增量与药物水平的临床关联分别估计。

配对区间使用相同病例和 2,000 次患者聚类抽样，条件于现有拟合。加组受顺序影响，删组受其余变量的替代信息影响。
本次数据可用于核验历史模型主要依赖的信息，后续应重视利用信息的时间锚定、站点间可移植性和独立验证。
保留预先冻结的三组主模型，须经研究负责人确认方可决定下一阶段。

## 研究完整性

完成 {runtime['tasks']} 项任务及 {runtime['new_ablation_fits']} 次新消融拟合，四批 × 五折 × 三模型的 SHAP 验证见附表。
有效运行首末任务间隔 {runtime['elapsed_seconds']/60:.2f} 分钟，峰值进程内存 {runtime['peak_rss_mib']:.1f} MiB。
首版稀有专科使部分模型无法估计，并触发空结果表导出错误。v1.1 仅对调整模型增加按专科边际频数合并的规则并修复结果表，失败记录已归档。
正式分析沿用原始特征、队列与患者分区。历史 Validation 只用于完整性核对，Test 继续封存。新正式校准器及最终模型锁定未执行。本阶段止于 Phase 7C。

[完整附件目录](phase07c/01_CLINICAL_ASSOCIATION_PROTOCOL.md) · [证据矩阵](phase07c/CLINICAL_EVIDENCE_MATRIX.csv) · [验收](phase07c/acceptance.json)
"""
    doc("01_CLINICAL_ASSOCIATION_PROTOCOL","研究协议与历史溯源",f"""
冻结协议、统计计划、SHAP计划及锁文件见下方。Phase 3–7B 报告和产物校验通过。
全 Train 预处理历史编码宽度为 173，解释依 Fold 真实映射。十五个保存估计器按相同外折重放。主模型无需复现拟合。
已批准的出院时点仍是研究假设，数据内缺乏字段级时间戳验证。历史主参数曾使用同一 Train 交叉验证，折外解释继承此选择依赖。
初版稀有专科导致调整模型不可估，v1.1 明确按边际频数进行调整模型合并并保留初版独立登记。

[协议](PHASE07C_ANALYSIS_PROTOCOL.md) · [关联计划](CLINICAL_ASSOCIATION_PLAN.yaml) · [SHAP 计划](SHAP_ANALYSIS_PLAN.yaml) · [冻结锁](PHASE07C_CONFIG_LOCK.json) · [历史核验](PHASE07C_INTEGRITY_AUDIT.json)
""")
    doc("02_OUTCOME_STRATIFIED_STATISTICS","按早期再入院结局分组的临床特征",f"""
Table 2 包含连续计数的均值、SD、中位数、IQR、范围，以及分类水平的频数、比例、缺失计数和分母。
效应量是早期组减未记录早期组的标准化差异。观察单位是住院，重复患者仍保留。

{obs_table}

[完整 Table 2](TABLE_2_OUTCOME_STRATIFIED.csv)
""")
    doc("03_UNIVARIABLE_ASSOCIATION_REPORT","单因素临床统计关联",f"""
38 个原始变量逐项审查。单因素整体 Wald 检验和类别对照分别经 Benjamini–Hochberg 校正。
可估计结果及状态见 CSV。样本同时有少数剂量状态极少或不变的药物。

{or_table(assoc.loc[assoc.test.eq('contrast')&assoc.variable.isin(['number_inpatient','number_emergency','number_outpatient','time_in_hospital'])])}

{unsupported}

[完整单因素 OR](UNIVARIABLE_OR_RESULTS.csv)
""")
    doc("04_MULTIVARIABLE_ASSOCIATION_REPORT","多因素临床统计关联",f"""
A 加入年龄与记录性别，B 增加既往医疗利用，C 增加本次住院及入院信息，D 增加检验与用药代表字段。
常见专科与缺失专科独立编码，低频已记录专科按出现频数合并。未知或无效性别仍在描述表，联合模型使用有效记录。
D 的整体和水平检验分别校正，A–C 作为附加家族。本组推断控制了预设可观察量与患者内相关性。

{quality}

{or_table(focus)}

[多因素完整 OR](MULTIVARIABLE_OR_RESULTS.csv) · [诊断](tables/STATISTICAL_MODEL_DIAGNOSTICS.csv)
""")
    doc("05_NONLINEAR_ASSOCIATION_REPORT","计数及年龄组的非线性关联",f"""
既往住院、急诊、门诊使用 0、1、2、3+。住院天数使用 1–3、4–7、8–10、11–14。
每个分组用原调整模型逐项替代，病例与聚类定义一致。离散区间用于解释高利用尾部，资料不足的高计数细分无法稳定估计。
年龄比较始终使用原区间参考 [60–70)，各组调整结果见 Model D。

{or_table(nl.loc[nl.test.eq('contrast')])}

[分组观察频数](tables/NONLINEAR_AND_LAB_COUNTS.csv) · [分组 OR](tables/NONLINEAR_OR_RESULTS.csv)
""")
    doc("06_LABORATORY_MEASUREMENT_ANALYSIS","HbA1c 与血清血糖检测机制",f"""
{lab_table}

患者计数可在各记录状态重复。测量行为的对照覆盖全部 Train，测量结果对照仅限已测者。
正常、异常和未检测保持登记意义。结果为分类区间，不用于推算实际连续测量值。医院级标识及可靠的具体医嘱时间缺失。

{or_table(lab.loc[lab.test.eq('contrast')])}

[化验专题 OR](tables/LABORATORY_OR_RESULTS.csv) · [检验组的性能增量](PAIRED_BOOTSTRAP_RESULTS.csv)
""")
    doc("07_SHAP_VALIDATION_REPORT","SHAP 检查与加法一致性",f"""
{err}

LR 以对应 Outer Training 16 条背景计算线性精确解释，RF 以同一背景作正类概率的 TreeExplainer interventional 解释。
XGBoost 3.1 的向量截距超出安装的第三方 TreeExplainer 解析范围，采用原生精确 TreeSHAP，以已保存的 Outer Training 树覆盖为背景分布。
每批验证编码级、原始变量级以及概率重构，保存独立基准、模型哈希、拟合和解释成员身份。

[加法检查](SHAP_ADDITIVITY_VALIDATION.json) · [编码映射](ORIGINAL_FEATURE_SHAP_MAPPING.csv)
""")
    doc("08_GLOBAL_SHAP_REPORT","全局 SHAP 与临床分组",f"""
{top}

Mean 和 Median Absolute SHAP 均保留。编码贡献先在单条记录内带符号求和。组内可正负抵消，该汇总没有重新计算原始组 Shapley 值。
单位在每个模型内定义。数字排名跨算法可比，绝对贡献量因输出空间与背景定义不同而须独立理解。

[全局重要性](SHAP_GLOBAL_IMPORTANCE.csv) · [科研图](figures/)
""")
    doc("09_SHAP_DEPENDENCE_AND_INTERACTION","SHAP 贡献方向、非线性与分层模式",f"""
{inpatient_direction}

八个预设变量的分位及类别贡献图包含公共外折样本量及完整 Train 观察事件率。
四对交互候选使用分层贡献均值。小样本单元仍保留计数，图中只绘制至少 20 条住院的单元。
数值型 beeswarm 的颜色来自真实变量值，分类变量使用独立类别贡献图。

[方向表](tables/SHAP_DIRECTION.csv) · [依赖图底表](tables/DEPENDENCE_PATTERNS.csv) · [分层底表](tables/INTERACTION_STRATA.csv)
""")
    doc("10_CROSS_MODEL_EXPLANATION_REPORT","折间稳定性与跨算法解释一致性",f"""
{stable}

{agree}

折间排名范围基于同一原始特征家族。各模型在同一个患者样本上的排名用于横向比较。
效应方向取预设数值范围或出现最多的非参考类别，与相同参考对照后只作描述。

[每折排名](SHAP_FOLD_STABILITY.csv) · [相似度](tables/SHAP_RANK_AGREEMENT.csv)
""")
    doc("11_GROUPED_PERMUTATION_REPORT","组合排列重要性",f"""
使用模型相同的外折解释样本。每原始变量和每预设组进行五次逐住院排列，组变量同序排列。
每个组的首个随机排列在原始表上单独重现并逐列核对编码。负降幅保留。重复患者保留于样本，这些是固定模型输入扰动结果。
相关特征可相互替代，SHAP 和排列的相对排名只供对照。

{p_tab}

{shap_perm}

[模型与变量汇总](GROUPED_PERMUTATION_IMPORTANCE.csv) · [全部排列](tables/PERMUTATION_REPEATS.csv)
""")
    doc("12_FEATURE_GROUP_ABLATION_REPORT","临床信息组增量与消融",f"""
A 人口学，B 既往利用，C 本次住院，D 检验，E 用药及治疗。保留原自然类别权重。
LR 和 XGBoost 共 90 次新拟合，完整组历史外折预测经复核复用。每折独立拟合预处理器。
配对患者 Bootstrap 以相同抽样并对每个估计量保留 2,000 次。差异区间条件于模型拟合结果。

{ab_table}

[合并与五折汇总](FEATURE_GROUP_ABLATION_RESULTS.csv) · [折指标](tables/ABLATION_FOLD_METRICS.csv) · [配对区间](PAIRED_BOOTSTRAP_RESULTS.csv)
""")
    doc("13_INDIVIDUAL_EXPLANATION_REPORT","示例住院的个体预测解释",f"""
在各模型完整外折概率分布的高低十分位内，按记录结局使用固定种子抽取公共样本患者及其合格住院。
每类两个预设示例。案例只标研究号，用同折基准进行瀑布解释，绝对风险仍是开发概率。
高分无记录事件和低分有记录事件揭示模型与资料局限。个体解释不推测家庭、依从性或临床行为。

{with_outcomes}

[不含患者标识的示例](INDIVIDUAL_EXPLANATIONS.json) · [三模型代表瀑布图](figures/FIG18_individual_waterfall.png)
""")
    doc("14_CLINICAL_EVIDENCE_INTEGRATION","临床关联、预测贡献与证据整理",f"""
{class_counts}

分类基于整体调整检验、主要类别对照、折间与跨模型排名、方向及可估计性进行描述性整理。
在 Model D 存在多水平对照时，优先展示与 SHAP 方向相同参考和类别的对照。缺少该对照时展示绝对系数最大的可估计对照。
整体检验与该对照的 FDR 值均保留。
分类支持继续研究与交叉核验，临床因果推断需要另行设计。

[综合证据矩阵](CLINICAL_EVIDENCE_MATRIX.csv)
""")
    doc("15_CHECKPOINT_AND_RESOURCE_REPORT","检查点、计算资源和运行记录",f"""
总计 {runtime['tasks']} 个有效任务、{runtime['attempts']} 次有效运行尝试及 {runtime['resumed']} 次正式重领。
CPU 进程合计 {runtime['cpu_seconds']:.1f} 秒，运行首末相距 {runtime['elapsed_seconds']:.1f} 秒，峰值 RSS {runtime['peak_rss_mib']:.1f} MiB。
运行类型秒数 {runtime['kinds']}。保存每个任务的开始、完成、身份、产物目录和校验清单。
旧 v1 回滚未触及任何历史模型，其统计产物因导出失败未提交检查点。v1.1 保留固定参考和样本。

[模型和检查点清单](MODEL_ARTIFACT_MANIFEST.json) · [资源](RUNTIME_SUMMARY.json)
""")
    report=OUTPUTS/"PHASE07C_REPORT.md"
    report.write_text("# Medical AI Lab · Baseline 001 · Phase 7C\n"+root+"\n",encoding="utf-8")
    return report


def finish(bundle, report):
    tested = read_json(OUT/"test_evidence/pytest-summary.json")
    log=(OUT/"test_evidence/pytest.log").read_text(encoding="utf-8")
    total=re.search(r"^TOTAL\s+\d+\s+\d+\s+(\d+)%",log,re.MULTILINE)
    modules={k:int(v) for k,v in re.findall(r"medical_ai_lab[\\/](phase07c_\w+)\.py\s+\d+\s+\d+\s+(\d+)%",log)}
    coverage = read_json(OUT/"test_evidence/coverage.json")["files"]
    model_cov = next(v for k,v in coverage.items() if Path(k).name=="phase07c_models.py")
    shap_fn = [model_cov["functions"][f]["summary"] for f in ("aggregate_signed","explain_values","explain_batch")]
    shap_pct = sum(x["covered_lines"] for x in shap_fn)/sum(x["num_statements"] for x in shap_fn)*100
    ui=read_json(OUT/"UI_PREVIEW/browser-check.json")
    if tested["exit_code"] or tested["passed"]<147 or tested["failures"] or tested["errors"] or tested["skipped"] or not total:
        raise ValueError("Full automated suite evidence is incomplete")
    if not ui.get("phase07c_verified") or len(ui["screenshots"])<7:
        raise ValueError("Browser evidence is incomplete")
    figures = OUT/"figures"
    png = {p.stem:p for p in figures.glob("*.png")}
    svg = {p.stem:p for p in figures.glob("*.svg")}
    if set(png)!=set(svg) or len(png)<20:
        raise ValueError("Scientific figures are incomplete")
    for f in [*png.values(),*(OUT/"UI_PREVIEW"/i for i in ui["screenshots"])]:
        with Image.open(f) as im:
            im.verify()
    for f in svg.values():
        if not ElementTree.parse(f).getroot().tag.endswith("}svg"):
            raise ValueError("Invalid SVG")
    if git("status","--porcelain") or git("ls-files","--","outputs","data") or git("remote"):
        raise ValueError("Working tree or private artifacts fail governance")
    head=git("rev-parse","HEAD")
    doc("16_TEST_REPORT","自动化测试与模块覆盖",f"""
全套测试通过 {tested['passed']}，失败 {tested['failures']}，错误 {tested['errors']}，跳过 {tested['skipped']}。
耗时 {tested['wall_seconds']:.2f} 秒。整体覆盖 {total[1]}%，统计模块 {modules.get('phase07c_association','—')}%，
SHAP 执行、正类分解和聚合函数 {shap_pct:.1f}%，SHAP、排列和消融所在模块 {modules.get('phase07c_models','—')}%。
实际产物另通过模型重放、样本身份、患者聚类、加法一致性和检查点校验。

[完整测试记录](test_evidence/pytest.log)
""")
    doc("17_UI_UPGRADE_REPORT","临床证据工作站验收",f"""
实际浏览器检查通过 Statistical Analysis、Explainable AI、Clinical Association、Experiment Management 和 Research Reports。
交互控件读取实际统计、模型与检查点数据，风险预测继续锁定。保存 {len(ui['screenshots'])} 张截图。

[浏览器记录](UI_PREVIEW/browser-check.json)
""")
    marker="## 交付验收"
    text=report.read_text(encoding="utf-8")
    text=text.split(marker,1)[0].rstrip()
    report.write_text(text+f"\n\n{marker}\n\n- {tested['passed']} 项测试通过。整体行覆盖 {total[1]}%。\n"
        f"- {len(png)} 幅科研图，每幅保留 PNG 和 SVG。实际工作站截图 {len(ui['screenshots'])} 张。\n"
        f"- 本地 Git `{head}`。冻结数据、先前模型和上一 Medical Imaging AI Lab 仓库均复核。\n",encoding="utf-8")
    write_json(OUT/"acceptance.json",{"complete":True,"phase":"7C","scope":"Development Research Analysis",
        "git_commit":head,"run":bundle["inference"]["run"],"historical_integrity":True,"reference_models_replayed":15,
        "new_ablation_fits":bundle["runtime"]["new_ablation_fits"],"inference":bundle["inference"],
        "bootstrap":bundle["aggregate"],"runtime":bundle["runtime"],"public_cases":len(bundle["cases"]),
        "shap":{"batches":len(bundle["checks"]["batches"]),"rows_each":bundle["checks"]["sample_rows"],
                "patients_each":bundle["checks"]["sample_patients"]},
        "test_sealed":True,"test_decoded":False,"validation_decoded":False,"new_formal_calibration":False,
        "final_deployment":False,"phase08_started":False,"git_pushed":False,
        "tests":tested|{"coverage":int(total[1]),"phase_module_coverage":modules,"shap_function_coverage":shap_pct},"figures":fingerprints(figures),
        "ui":ui,"report_sha256":sha256(report),"configuration_sha256":sha256(LOCK),
        "manifest_sha256":sha256(OUT/"MODEL_ARTIFACT_MANIFEST.json")})
    print(head,tested["passed"],bundle["runtime"]["new_ablation_fits"],len(png))
