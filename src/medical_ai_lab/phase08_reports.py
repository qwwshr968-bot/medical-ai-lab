"""Publish aggregate evidence, final figures and a verified internal holdout report."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import shutil
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from PIL import Image

from .core import OUTPUTS, ROOT, write_json
from .partition import read_json
from .phase08_access import (ARTIFACTS, AUDIT, CHECKPOINT_FILE, LOCK, MODEL_LOCK, MODES, OUT, PHASE06, PREDICTIONS,
                             checked_lock, checkpoint, git, historical_hashes, status_log)
from .phase08_evaluate import RESULTS, verified_results
from .phase08_figures import draw
from .phase07c_data import prior_files as verify_prior_projects
from .publication import fingerprints
from .uci_reports import md_table
from .uci_source import sha256


TABLES=OUT/"tables"
TITLE={"Dummy":"Dummy","LR":"Logistic Regression","RF":"Random Forest","XGBoost":"XGBoost","LR_Isotonic":"LR Isotonic"}
CSV={"scores":"TEST_MODEL_PERFORMANCE.csv","paired":"PAIRED_BOOTSTRAP_RESULTS.csv","calibration":"TEST_CALIBRATION_RESULTS.csv",
     "dca":"TEST_DCA_RESULTS.csv","fairness":"TEST_SUBGROUP_RESULTS.csv","development":"FINAL_MODEL_PERFORMANCE_TABLE.csv",
     "replication":"CLINICAL_FINDING_REPLICATION.csv"}
TABLE={"boot":"TEST_MODEL_BOOTSTRAP.csv","bins":"TEST_CALIBRATION_BINS.csv","thresholds":"TEST_THRESHOLDS.csv",
       "dca_ci":"TEST_DCA_BOOTSTRAP.csv","counts":"TEST_SUBGROUP_COUNTS.csv","age_levels":"TEST_ORIGINAL_AGE_COUNTS.csv"}
SCOPE="Internal Holdout Evaluation · Research Use Only · Not External Clinical Validation"


def fmt(value,digits=6):
    return "—" if pd.isna(value) else f"{value:.{digits}f}"


def pct(value):
    return "—" if pd.isna(value) else f"{value:.2%}"


def interval(row,digits=6):
    return "—" if pd.isna(row.lower_95) else f"[{fmt(row.lower_95,digits)}, {fmt(row.upper_95,digits)}]"


def doc(name,title,text):
    (OUT/(name+".md")).write_text(f"# {title}\n\n{SCOPE}\n\n{text.strip()}\n",encoding="utf-8")


def local_time(value):
    return datetime.fromisoformat(value).astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S.%f %z")


def current_history():
    actual=historical_hashes()
    # The legacy report glob also matches the new release. This one output did not exist at protocol lock.
    actual.pop("outputs/PHASE08_REPORT.md",None)
    return actual


def republish():
    locked=checked_lock()
    verified=verified_results()
    prediction=checkpoint()
    audit=read_json(AUDIT)
    if current_history()!=audit["historical_hashes"]:
        raise ValueError("Phase 0–7C publication fingerprints changed")
    verify_prior_projects()
    TABLES.mkdir(exist_ok=True,parents=True)
    for name in CSV.values():
        shutil.copyfile(RESULTS/name,OUT/name)
    for name in TABLE.values():
        shutil.copyfile(RESULTS/name,TABLES/name)
    for family in MODES:
        for kind in ("PR","ROC","RISK_DISTRIBUTION"):
            name=f"{family}_{kind}.csv"
            shutil.copyfile(RESULTS/name,TABLES/name)
    chronology=status_log()
    active=[r for r in chronology if r["attempt"]==prediction["attempt"]]
    decode=next(r for r in active if r["event"]=="authorized_decode_started")
    if (decode["utc"]<=locked["created_utc"] or decode["utc"]<=read_json(MODEL_LOCK)["utc"] or
            any(r["utc"]<=locked["created_utc"] for r in chronology)):
        raise ValueError("Recorded Test access did not follow the immutable lock")
    if sum(r["event"]=="decoded" for r in active)!=1:
        raise ValueError("The published inference checkpoint has ambiguous Test access")
    inference=read_json(PREDICTIONS/"THE_INFERENCE.json")
    recovery_path=OUT/"POST_ACCESS_EXECUTION_RECOVERY.json"
    recovery=read_json(recovery_path) if recovery_path.exists() else None
    if recovery and (recovery["original_lock_sha256"]!=sha256(LOCK) or recovery["test_decoded_again"]
            or recovery["prediction_sha256"]!=prediction["files"][CHECKPOINT_FILE]
            or recovery["implementation_sha256"]!=sha256(ROOT/"src/medical_ai_lab/phase08_recovery.py")):
        raise ValueError("Post-access statistics recovery provenance differs")
    receipt={"status":"accessed for Phase 8 internal holdout","first_access_utc":chronology[0]["utc"],
             "issued_utc":decode["utc"],"first_access_local":local_time(chronology[0]["utc"]),"events":chronology,
             "test_counts":inference["counts"],"predictions_sha256":prediction["files"][CHECKPOINT_FILE],
             "predictions_private_path":(PREDICTIONS/CHECKPOINT_FILE).relative_to(ROOT).as_posix(),
             "evaluation_sha256":sha256(RESULTS/"COMPLETE.json"),"test_payload_sha256":locked["test_sha256"],
             "protocol_locked_utc":locked["created_utc"],"model_locked_utc":read_json(MODEL_LOCK)["utc"],
             "policy":"Test opened only through locked evaluation; file bytes unchanged"}
    write_json(OUT/"TEST_ACCESS_LOG.json",receipt)
    report_data={k:pd.read_csv(OUT/v) for k,v in CSV.items()}|{k:pd.read_csv(TABLES/v) for k,v in TABLE.items()}
    report_data|={"audit":audit,"locked":locked,"receipt":receipt,"inference":inference,
                 "recovery":recovery,
                 "evaluation":read_json(RESULTS/"EVALUATION_SUMMARY.json"),
                 "bootstrap_private_sha256":verified["files"]["BOOTSTRAP_DRAWS.npz"]}
    fig_file=OUT/"FIGURE_MANIFEST.json"
    code=sha256(ROOT/"src/medical_ai_lab/phase08_figures.py")
    before=read_json(fig_file) if fig_file.exists() else {}
    if before.get("source_sha256")!=code or before.get("files")!=fingerprints(OUT/"figures"):
        draw(report_data)
        write_json(fig_file,{"source_sha256":code,"files":fingerprints(OUT/"figures")})
    draft=reports(report_data)
    write_json(OUT/"RESEARCH_PUBLICATION.json",{"prediction_sha256":receipt["predictions_sha256"],
               "evaluation_sha256":receipt["evaluation_sha256"],"stage":"aggregate evaluation and figures published"})
    return report_data,draft


def reports(d):
    audit,locked,log=d["audit"],d["locked"],d["receipt"]
    testing=log["test_counts"]
    scores=d["scores"].set_index("model")
    cal=d["calibration"].set_index("model")
    bootstrap=d["boot"].set_index(["model","metric"])
    pairs=d["paired"]
    primary=pairs.loc[pairs.inference.eq("primary")].iloc[0]
    others=pairs.loc[pairs.left.eq("XGBoost")&pairs.right.eq("LR")].set_index("metric")
    if primary.lower_95>0:
        conclusion="XGBoost 的 AP 差值区间位于零以上，支持在这个内部留出数据上的正向增量。临床意义仍需结合效应大小与实施条件。"
    elif primary.upper_95<0:
        conclusion="XGBoost 的 AP 差值区间位于零以下，当前内部留出结果支持 LR 有较高 AP。"
    else:
        conclusion="配对区间包含零，尚未建立 XGBoost 相对 LR 的明确 AP 增量优势。研究方案没有等效性界值。"
    summary=md_table(("输出","Test AP（95% CI）","Test AUROC（95% CI）","Brier（95% CI）","Log Loss（95% CI）"),[
        (TITLE[m],*(f"{fmt(scores.loc[m,k])} {interval(bootstrap.loc[m,k])}" for k in ("ap","auroc","brier","log_loss")))
        for m in MODES])
    pair_table=md_table(("模型差","指标","估计","95% CI","有效 / 计划"),[
        (f"{TITLE[r.left]} − {TITLE[r.right]}",r.metric,fmt(r.value),interval(r),
         f"{r.valid_replicates:,} / {locked['analysis']['bootstrap']['replicates']:,}") for r in pairs.itertuples()])
    cal_table=md_table(("模型","平均风险","观察事件率","斜率固定为 1 的截距","联合截距","校准斜率","Brier skill"),[
        (TITLE[m],pct(r.mean_risk),pct(r.event_rate),fmt(r.calibration_in_the_large,4),fmt(r.joint_calibration_intercept,4),
         fmt(r.calibration_slope,4),fmt(r.brier_skill_vs_dummy,5)) for m,r in cal.iterrows()])
    dev=d["development"]
    delta_rows=[]
    for m in MODES:
        there=dev.loc[dev.model.eq(m)&dev.partition.str.contains("Development Validation")].iloc[0]
        here=dev.loc[dev.model.eq(m)&dev.partition.eq("Phase 8 Internal Holdout Test")].iloc[0]
        delta_rows.append((TITLE[m],fmt(there.ap),fmt(here.ap),fmt(here.ap-there.ap),
                           fmt(there.auroc),fmt(here.auroc),fmt(here.auroc-there.auroc)))
    deltas=md_table(("模型","Validation AP","Test AP","AP 差","Validation AUROC","Test AUROC","AUROC 差"),delta_rows)
    fixed=d["thresholds"]
    operating=md_table(("模型","阈值","Sensitivity","Specificity","Precision","NPV","F1","标记比例"),[
        (TITLE[r.model],pct(r.threshold),pct(r.sensitivity),pct(r.specificity),pct(r.precision),pct(r.npv),
         fmt(r.f1,4),pct(r.action_fraction)) for r in fixed.loc[fixed.threshold.isin([.10,.15,.50])].itertuples()])
    selection=d["dca_ci"].loc[d["dca_ci"].threshold.isin([.05,.10,.15,.20])&
        d["dca_ci"].model.isin(["LR","XGBoost","LR_Isotonic"])]
    net=md_table(("模型","风险阈值","参照","净收益差","95% CI"),[
        (TITLE[r.model],pct(r.threshold),r.contrast,fmt(r.value),interval(r))
        for r in selection.itertuples()])
    net_summary=[]
    for model,group in d["dca"].groupby("model",sort=False):
        q=group.loc[group.threshold.le(.30)]
        pass_=q.loc[q.delta_all.gt(0)&q.delta_none.gt(0),"threshold"]
        if pass_.empty:
            span="无"
        else:
            cuts=np.r_[0,np.flatnonzero(np.diff(pass_.to_numpy())>.01001)+1,len(pass_)]
            span="、".join(f"{pct(pass_.iloc[a])}–{pct(pass_.iloc[b-1])}" if b-a>1 else pct(pass_.iloc[a])
                           for a,b in zip(cuts[:-1],cuts[1:]))
        net_summary.append((TITLE[model],span))
    net_regions=md_table(("模型","在 1%–30% 网格上同时超过两个默认策略的点估计范围"),net_summary)
    sub=d["counts"]
    fair=d["fairness"]
    fair_short=md_table(("维度","水平","住院","患者","事件","事件率","XGBoost AP（95% CI）","XGBoost AUROC（95% CI）"),[
        (r.factor,r.subgroup,f"{r.n:,}",f"{r.patients:,}",f"{r.events:,}",pct(r.event_rate),
         *(f"{fmt(v.iloc[0].value,4)} {interval(v.iloc[0],4)}" if not v.empty else r.status
           for v in [fair.loc[fair.factor.eq(r.factor)&fair.subgroup.eq(r.subgroup)&fair.model.eq("XGBoost")&
                             fair.metric.eq(metric)] for metric in ("ap","auroc")]))
        for r in sub.itertuples()])
    counts_table=md_table(("变量","记录水平","Test 住院","患者","事件","Train 观察率","Test 观察率","患者聚类 95% CI"),[
        (r.variable,r.level,r.n,r.patients,r.events,pct(r.train_observed_rate),pct(r.value),interval(r,5))
        for r in d["replication"].itertuples()])
    h=d["replication"].loc[d["replication"].variable.eq("number_inpatient")&d["replication"].n.gt(0)]
    gradient="、".join(pct(v) for v in h.value)
    ordered=bool(h.value.is_monotonic_increasing)
    title=("各档观察事件率递增，与 Phase 7C 的方向一致。" if ordered else "Test 的各档观察事件率未逐档递增。")
    iso_pair=pairs.loc[pairs.left.eq("LR_Isotonic")&pairs.right.eq("LR")].set_index("metric")
    iso_val=dev.loc[dev.model.eq("LR_Isotonic")&dev.partition.eq("Phase 6 Development Validation")].iloc[0]
    lr_val=dev.loc[dev.model.eq("LR")&dev.partition.eq("Phase 5 Development Validation")].iloc[0]
    same_dir=("与开发 Validation 方向一致" if np.sign(iso_val.brier-lr_val.brier)==np.sign(iso_pair.loc["brier","value"])
              else "与开发 Validation 方向不同")
    phase6_dca=pd.read_csv(PHASE06/"DCA_RESULTS.csv")
    lookup={"LR":("M01_LR_L2","original"),"RF":("M02_RandomForest","original"),
            "XGBoost":("M03_XGBoost","original"),"LR_Isotonic":("M01_LR_L2","isotonic")}
    dca_trend=[]
    for m,(mid,method) in lookup.items():
        a=phase6_dca.loc[phase6_dca.model_id.eq(mid)&phase6_dca.method.eq(method)].set_index("threshold")
        b=d["dca"].loc[d["dca"].model.eq(m)].set_index("threshold")
        for threshold in (.05,.10,.15,.20):
            dca_trend.append((TITLE[m],pct(threshold),fmt(a.loc[threshold,"net_benefit"]),fmt(b.loc[threshold,"net_benefit"]),
                              fmt(b.loc[threshold,"net_benefit"]-a.loc[threshold,"net_benefit"])))
    dca_history=md_table(("模型","阈值","Validation 净收益","Test 净收益","Test 减 Validation"),dca_trend)
    costs=md_table(("输出","训练设备 / 推理设备","模型字节","本次转换秒","本次预测秒"),[
        (TITLE[m],f"{read_json(ARTIFACTS)['models'][k]['training_device']} / {v['device']}" if m!="LR_Isotonic" else "CPU / CPU",
         f"{v['model_bytes']:,}",fmt(v.get("transform_seconds",np.nan),4),fmt(v["inference_seconds"],4))
        for m,v in d["inference"]["models"].items() for k in [next((k for k,row in read_json(ARTIFACTS)["models"].items()
                                                                  if row["alias"]==m),"")]])
    main=f"""
**Test 在最终模型与统计方案锁定后正式访问。** 本次使用了 {testing['records']:,} 条住院、{testing['patients']:,} 名患者和 {testing['positive']:,} 个记录结局。事件率为 {pct(testing['event_rate'])}。
患者和住院级跨集交集均为零。固定 Test 只进行了转换、预测及预设评价。Phase 3 曾查看过分区完整性所需的标识与结局计数，当前是首次正式 Test 模型评价。

{summary}

XGBoost 减 LR 的主要 AP 差为 **{fmt(primary.value)}**，95% CI 为 **{interval(primary)}**。{conclusion}
同一比较的 AUROC 差为 {fmt(others.loc['auroc','value'])}、Brier 差为 {fmt(others.loc['brier','value'])}。Brier 差的负值表示 XGBoost 损失较小。
这些区间以冻结模型为条件，反映内部留出患者抽样不确定性。

## 校准、阈值与决策曲线

{cal_table}

LR Isotonic 相对原始 LR 的 Test Brier 差为 **{fmt(iso_pair.loc['brier','value'])}**，95% CI {interval(iso_pair.loc['brier'])}，{same_dir}。
AP 和 AUROC 差分别为 {fmt(iso_pair.loc['ap','value'])} 和 {fmt(iso_pair.loc['auroc','value'])}。阶梯映射可能产生同分并影响排序指标。
校准回归只诊断原始或已经冻结的概率。

{net_regions}

区间按相同患者抽样估计。净收益与阈值、比较默认策略和潜在干预代价相关，当前属于潜在决策价值。0.50 仅作技术参考，未选择临床干预阈值。

{operating}

## 公平性与临床复核

{fair_short}

亚组 AP 的无信息参照是各组自身事件率。表中各区间为边际区间。未知、未记录及空组保留，样本不足的类别报告描述数据。
当前证据无法单独识别算法、病例组合、记录选择和医院流程的影响。

既往住院 0、1、2、3 次及以上的 Test 观察事件率依次为 **{gradient}**。{title} 两项化验采用预设记录分类做描述性复核。

## 开发和 Test 的分区对照

{deltas}

三种评价用途各有独立分母，固定外折结果还受到训练折规模和历史候选选择的影响。已保留性能下降和区间不明确的结果。
历史资料来自 1999–2008 年美国医院，缺乏可靠日期、医院标识、充分跨机构结局追踪及可核验的用药和编码时点。
当前证据支持考虑受控的数字医疗研究原型，正式使用仍需要时间外和外部验证、临床流程及干预评估。
研究只预测数据库记录的早期再入院。当前阶段结束于 Phase 8。

[配对统计](phase08/PAIRED_BOOTSTRAP_RESULTS.csv) · [患者级临床复核汇总](phase08/CLINICAL_FINDING_REPLICATION.csv) · [验收](phase08/acceptance.json)
"""
    doc("01_PRE_UNSEAL_INTEGRITY_AUDIT","解封前独立完整性审计",f"""
审计在读取 Test 临床特征和患者级结局之前通过。复核官方文件、队列、分区及五折哈希，患者及住院跨集交集均为零。
完整训练预处理器的数值中位数、LR 标准化、类别词表和 38 个原始预测变量均追溯至冻结 Train。
Cursor 的出院时点条件已获负责人批准，个体级时点仍无法实证。历史审计仅核对 Test 标识与二分类汇总，开发流程没有正式 Test 推理。
Phase 7C Model D 在完整 Train 中的两个性别记录为 {audit['phase07c_excluded_gender']}，共同样本 {audit['phase07c_adjusted_n']:,}。
低频专科按锁定边际频数规则合并，聚类稳健协方差与 SHAP 输出空间和配对 Bootstrap 记录均已核对。
上一影像仓库通过继承的独立快照复核。

[审计证据与数据哈希](PRE_UNSEAL_INTEGRITY.json) · [专科映射](PHASE07C_SPECIALTY_MAPPING.csv)
""")
    doc("02_STATISTICAL_ANALYSIS_PLAN","在 Test 访问前冻结的分析方案",f"""
统计计划于 {local_time(locked['created_utc'])} 冻结。主要指标 AP，主要比较原始 XGBoost 减原始 LR。
其余区间为边际描述性分析，不进行亚组优胜排名或等效性推断。分箱、阈值、亚组保护规则和所有文件的身份已预设。

[完整计划](PHASE08_STATISTICAL_ANALYSIS_PLAN.md) · [配置锁](PHASE08_CONFIG_LOCK.json)
""")
    doc("03_FINAL_MODEL_LOCK_REPORT","最终模型、预处理器及校准器身份",f"""
沿用已有两项正式基线和两项正式集成模型，主要概率为原始概率。LR Isotonic 是唯一预设次要方案，对应全 Train LR 的 SHA-256。
校准器拟合仅使用患者分折 Train OOF，Validation 用于开发比较。既有 OOF 选参具有依赖。
历史 Validation 技术重放 {audit['development_replay']}。XGBoost 使用冻结的显式 dense float32 输入和 CUDA 路径。

{costs}

计时用于同一机器上的实际路径说明。设备和转换不同，时间不作为跨设备基准。

[模型锁](FINAL_MODEL_LOCK.json) · [可追溯清单](FINAL_MODEL_ARTIFACT_MANIFEST.json)
""")
    doc("04_TEST_UNSEAL_REPORT","正式 Test 访问及不可变预测",f"""
模型锁定于 {local_time(log['model_locked_utc'])}，统计方案冻结于 {local_time(log['protocol_locked_utc'])}。
正式首次访问于 {log['first_access_local']}。预设 {testing['records']:,} 条住院、{testing['patients']:,} 名患者及
{testing['positive']:,} 个事件与实际读取一致。输入仅通过冻结变换和推理。正式概率先原子写入本地研究目录，再进行聚合评价。
原始文件哈希与历史冻结一致。此 Test 已于 Phase 8 访问。

[访问记录](TEST_ACCESS_LOG.json) · [解封协议](TEST_UNSEAL_PROTOCOL.md)
""")
    doc("05_TEST_DISCRIMINATION_REPORT","内部 Test 区分度及概率损失",f"""
{summary}

Dummy AP {fmt(scores.loc['Dummy','ap'])} 等于实际事件率，AUROC 为 0.5。AP 是精准率–召回率曲线的阶梯汇总，不能按分类准确率解释。

[模型指标](TEST_MODEL_PERFORMANCE.csv) · [患者聚类区间](tables/TEST_MODEL_BOOTSTRAP.csv) · [PR 图](figures/FIG02_precision_recall.png)
""")
    doc("06_PAIRED_BOOTSTRAP_REPORT","患者级配对 Bootstrap",f"""
每次从 {testing['patients']:,} 名患者中有放回抽样，保留各患者所有住院及重复抽中权重。共同 5,000 组抽样用于所有比较。
没有事件或非事件的样本不估排名指标，结果表记录有效和无效次数。固定模型及配置的不确定性未包含在这些区间内。

{('首次统计进程在亚组结果原子发布前结束。恢复使用同一预测检查点与抽样方案。' if d['recovery'] else '')}

{pair_table}

[配对差与区间](PAIRED_BOOTSTRAP_RESULTS.csv)
""")
    doc("07_TEST_CALIBRATION_REPORT","概率校准及 LR Isotonic 对照",f"""
{cal_table}

斜率固定为 1 的诊断截距与同时估计截距和斜率的回归不同。常数 Dummy 的联合斜率不可识别。
沿用 Phase 6 概率分位分箱规则并报告箱内事件。用于检验诊断的回归没有写回任何模型。

LR Isotonic 的 Brier 差 {fmt(iso_pair.loc['brier','value'])}，95% CI {interval(iso_pair.loc['brier'])}，{same_dir}。
AP 差 {fmt(iso_pair.loc['ap','value'])}，AUROC 差 {fmt(iso_pair.loc['auroc','value'])}。映射造成的同分计入排序。

[校准结果](TEST_CALIBRATION_RESULTS.csv) · [校准分箱](tables/TEST_CALIBRATION_BINS.csv)
""")
    doc("08_TEST_DCA_REPORT","探索性风险阈值与净收益",f"""
完整阈值网格为 1%–99%，图展示 1%–30%。相同患者重采样用于与 Treat all 和 Treat none 的差值。
Phase 6 比较使用相同阈值网格。分区间净收益差为描述性变化，受病例组合和事件率影响。

{net_regions}

{net}

{dca_history}

这里的净收益是固定阈值下对真阳性及加权假阳性的计算，不是临床干预效果。
[全阈值曲线](TEST_DCA_RESULTS.csv) · [每个指定阈值的配对区间](tables/TEST_DCA_BOOTSTRAP.csv)
""")
    doc("09_THRESHOLD_ANALYSIS","预设阈值的分类表现",f"""
{operating}

其他固定阈值及 TP、FP、TN、FN、NPV 见完整表。没有被标为阳性时 Precision 不可估。0.50 是技术参考。
[分类及混淆计数](tables/TEST_THRESHOLDS.csv)
""")
    doc("10_SUBGROUP_FAIRNESS_REPORT","年龄、记录性别与记录种族亚组",f"""
{fair_short}

样本门槛包括两种记录结局的数量、总独立患者数及分结局患者簇数。达到门槛仍可能出现宽区间。
完整表含全部模型、AP 相对无信息参照、Brier、平均概率、校准及六个固定阈值指标。种族只用于公平性描述。
没有进行亚组间显著性筛选。事件率影响 AP，多个指标的差异不能作单一公平性结论。

[所有亚组结果](TEST_SUBGROUP_RESULTS.csv) · [原始年龄组](tables/TEST_ORIGINAL_AGE_COUNTS.csv) · [计数及估计状态](tables/TEST_SUBGROUP_COUNTS.csv)
""")
    doc("11_CLINICAL_FINDING_REPLICATION_REPORT","预设临床观察的 Test 描述性复核",f"""
{counts_table}

{title} 原始用法、近似或缺失类别进入相应预设组。化验记录反映检测选择及资料可用性。
本次没有在 Test 上拟合多因素关联回归。

[临床复核与各模型均值](CLINICAL_FINDING_REPLICATION.csv)
""")
    doc("12_DEVELOPMENT_TEST_COMPARISON","按评价分区对照模型",f"""
{deltas}

Phase 7B 外折模型以部分 Train 拟合，另有历史模型选择依赖。可比表将 Phase 5/6 Validation、Phase 7B 固定 Outer OOF 和
Phase 8 Test 分开显示。

[分区对照全表](FINAL_MODEL_PERFORMANCE_TABLE.csv)
""")
    doc("13_FINAL_CLINICAL_INTERPRETATION","临床解释与研究边界",f"""
{conclusion}

比较包含区分度、概率可靠性、潜在净收益和实际计算成本。XGBoost 和 LR 均保持预设研究角色。
内部留出按患者划分，仍源自历史美国多院数据库且无法证明按时点或按医院的迁移。
下一阶段可讨论受控的研究原型。新的目标机构和时期需复核出院时数据可用性、校准、干预代价、亚组精度及临床安全性。

[模型与推理成本](03_FINAL_MODEL_LOCK_REPORT.md) · [主要配对效应](06_PAIRED_BOOTSTRAP_REPORT.md)
""")
    path=OUTPUTS/"PHASE08_REPORT.md"
    path.write_text("# Medical AI Lab · Baseline 001 · Phase 8\n\n"+SCOPE+"\n"+main+"\n",encoding="utf-8")
    return path


def finish(data, root_doc):
    results=read_json(OUT/"test_evidence/pytest-summary.json")
    raw=(OUT/"test_evidence/pytest.log").read_text(encoding="utf-8")
    total=re.search(r"^TOTAL\s+\d+\s+\d+\s+(\d+)%",raw,re.MULTILINE)
    covered={n:int(p) for n,p in re.findall(r"medical_ai_lab[\\/](phase08_\w+)\.py\s+\d+\s+\d+\s+(\d+)%",raw)}
    ui=read_json(OUT/"UI_PREVIEW/browser-check.json")
    if (results["exit_code"] or results["passed"]<160 or any(results[k] for k in ("failures","errors","skipped"))
            or not total or not ui.get("phase08_verified") or len(ui["screenshots"])<7):
        raise ValueError("Complete test and browser evidence required")
    files=OUT/"figures"
    png={p.stem:p for p in files.glob("*.png")}
    svg={p.stem:p for p in files.glob("*.svg")}
    if len(png)!=18 or png.keys()!=svg.keys():
        raise ValueError("The eighteen PNG/SVG figure pairs are required")
    for p in [*png.values(),*(OUT/"UI_PREVIEW"/x for x in ui["screenshots"])]:
        with Image.open(p) as image:
            image.verify()
    for p in svg.values():
        if not ElementTree.parse(p).getroot().tag.endswith("}svg"):
            raise ValueError("Invalid SVG")
    head=git("rev-parse","HEAD")
    if git("status","--porcelain") or git("remote") or git("ls-files","--","data","outputs"):
        raise ValueError("Local Git or privacy governance check did not pass")
    doc("14_TEST_REPORT","自动化测试与分析代码覆盖",f"""
全部测试通过 {results['passed']}，失败 {results['failures']}，跳过 {results['skipped']}，用时 {results['wall_seconds']:.2f} 秒。
整体行覆盖率 {total[1]}%。模块覆盖率 {covered}。
正式 Test 哈希、病例对齐、概率属性及历史哈希另经验收。

[完整 pytest 记录](test_evidence/pytest.log)
""")
    doc("15_UI_UPGRADE_REPORT","最终留出评价工作站验收",f"""
真实浏览器验收最终模型锁、访问状态、指标、校准、决策曲线、公平性、检查点与科研报告。
留出视图不包含临床部署、训练或阈值搜索控件。保存 {len(ui['screenshots'])} 张浏览器截图。

[浏览器验收记录](UI_PREVIEW/browser-check.json)
""")
    prior=root_doc.read_text(encoding="utf-8").split("## 交付验收",1)[0].rstrip()
    root_doc.write_text(prior+f"\n\n## 交付验收\n\n- {results['passed']} 项测试通过，整体行覆盖 {total[1]}%。\n"
                       f"- 18 幅图保留 PNG 和 SVG。Git 本地提交 `{head}`。\n",encoding="utf-8")
    write_json(OUT/"acceptance.json",{"complete":True,"phase":"8","scope":SCOPE,"git_commit":head,"test_accessed":True,
              "test_first_access":data["receipt"]["first_access_utc"],"test_counts":data["inference"]["counts"],
              "test_payload_sha256":data["receipt"]["test_payload_sha256"],"prediction_checkpoint_sha256":data["receipt"]["predictions_sha256"],
              "test_access_log_sha256":sha256(OUT/"TEST_ACCESS_LOG.json"),
              "evaluation_checkpoint_sha256":data["receipt"]["evaluation_sha256"],"boot_draw_sha256":data["bootstrap_private_sha256"],
              "model_lock_sha256":sha256(MODEL_LOCK),"config_lock_sha256":sha256(LOCK),"report_sha256":sha256(root_doc),
              "historical_artifacts_unchanged":True,"training_performed":False,"threshold_search_performed":False,
              "holdout_recalibration_performed":False,"external_validation":False,"phase09_started":False,"git_pushed":False,
              "results":data["scores"].astype(object).where(data["scores"].notna(),None).to_dict("records"),
              "primary_comparison":data["paired"].loc[data["paired"].inference.eq("primary")].iloc[0].to_dict(),
              "evaluation":data["evaluation"],"statistics_recovery":data["recovery"],
              "tests":results|{"coverage":int(total[1]),"phase_coverage":covered},
              "figures":fingerprints(files),"ui":ui})
    print(head,results["passed"],data["evaluation"]["bootstrap_replicates"])
