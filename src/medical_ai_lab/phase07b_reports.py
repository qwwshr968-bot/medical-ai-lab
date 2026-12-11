"""Publish Phase 7B research analyses and verify the signed delivery."""
from collections import Counter
from pathlib import Path
import re
from xml.etree import ElementTree

import pandas as pd
from PIL import Image

from .core import OUTPUTS,ROOT,write_json
from .partition import read_json
from .phase04_publish import git
from .phase07b_data import LOCK,MANIFEST,OUT,PHASE05
from .phase07b_figures import draw_all
from .phase07b_publish import publish
from .publication import fingerprints
from .uci_reports import md_table
from .uci_source import sha256

PAIRS = {"A_XGB":"REF_XGB","B_LR":"REF_LR","B_XGB":"REF_XGB","C_LR":"REF_LR","C_XGB":"REF_XGB"}


def fmt(number):
    return "N/A" if pd.isna(number) else f"{number:.6f}"


def doc(name,title,body):
    (OUT/f"{name}.md").write_text(f"# {title}\n\nBaseline 001 · Phase 7B\n\n{body.strip()}\n",encoding="utf-8")


def threshold_at(item,cutoff):
    return next(row for row in item["thresholds"] if row["threshold"]==cutoff)


def summarize(bundle):
    study,design,runtime = bundle["study"],bundle["design"],bundle["runtime"]
    pooled = study["pooled"]
    all_folds = study["folds"]
    choices = {arm:sorted([r for r in study["choices"] if r["arm"]==arm],key=lambda r:r["outer"])
               for arm in PAIRS}
    bootstrap = {(r["arm"],r["reference"],r["metric"]):r for r in study["intervals"]}
    selected = md_table(("实验","Outer 1","Outer 2","Outer 3","Outer 4","Outer 5"),[
        (arm,*(r["choice"]["id"] for r in rows)) for arm,rows in choices.items()])
    comparison = md_table(("组别","五折平均 AP","AP SD","合并 AP","合并 AUROC","Brier","Log Loss","平均概率"),[
        (arm,fmt(item["mean_ap"]),fmt(item["sd_ap"]),*(fmt(item["pooled"][k]) for k in
            ("ap","auroc","brier","log_loss","mean_risk"))) for arm,item in pooled.items()])
    prior = pd.read_csv(PHASE05/"FOUR_MODEL_COMPARISON.csv")
    historical = md_table(("历史模型","Validation AP","AUROC","Brier"),[
        (r.model_id,fmt(r.validation_ap),fmt(r.validation_auroc),fmt(r.validation_brier)) for r in prior.itertuples()])
    folds_positive = {}
    for arm,ref in PAIRS.items():
        observed={r["outer"]:r["metrics"]["ap"] for r in all_folds if r["arm"]==arm}
        baseline={r["outer"]:r["metrics"]["ap"] for r in all_folds if r["arm"]==ref}
        folds_positive[arm] = sum(observed[k]>baseline[k] for k in observed)
    delta_table = md_table(("实验","同族参考","AP 差值","95% 区间","AUROC 差值","AP 提升 Outer 折"),[
        (arm,ref,fmt(bootstrap[arm,ref,"ap"]["value"]),
         f"[{fmt(bootstrap[arm,ref,'ap']['lower_95'])}, {fmt(bootstrap[arm,ref,'ap']['upper_95'])}]",
         fmt(bootstrap[arm,ref,"auroc"]["value"]),f"{folds_positive[arm]}/5") for arm,ref in PAIRS.items()])
    boundary = read_json(PHASE05/"XGB_MODEL_SELECTION.json")
    search = pd.read_csv(OUT/"XGB_LOCAL_SEARCH_RESULTS.csv")
    ap = search.groupby(["outer","candidate"]).metrics_ap.mean().unstack()
    xgb_table = md_table(("候选",*(f"Outer {i} 的 Inner AP" for i in range(1,6))),
                         [(c,*(fmt(ap.loc[i,c]) for i in range(1,6))) for c in ap.columns])
    a = bootstrap["A_XGB","REF_XGB","ap"]
    a_selected = Counter(row["choice"]["id"] for row in choices["A_XGB"])
    a_text = f"五个外折中 {folds_positive['A_XGB']} 个的 AP 提高"
    doc("02_XGBOOST_LOCAL_SEARCH_REPORT","XGBoost 局部搜索",f"""
历史参照为 {boundary['trial']}。其 800 棵树与 0.01 学习率曾位于 Phase 5 候选边界。
本次以 A0 保留该配置，另外从锁定网格中以种子 42 无重复抽五组。每个外折独立比较 6×3 个内折。
实际 Outer 选择计数 {dict(a_selected)}。每个 Outer 的已选配置见选择表，搜索仍有边界时保持原预算。
本次未锁定一个全 Train 优化模型。

{xgb_table}

A 对固定 XGBoost 的合并 AP 差为 {a['value']:+.6f}，配对 95% 区间为 [{a['lower_95']:+.6f}, {a['upper_95']:+.6f}]。
{a_text}。模型精度与资源比较均用同一外折病例；Phase 5 Validation 只用于交代参考设计。

[内折指标与参数](XGB_LOCAL_SEARCH_RESULTS.csv) · [冻结候选及内折汇总](EXPERIMENT_MANIFEST.json)
""")
    weights = pd.read_csv(OUT/"tables/WEIGHT_INNER_THRESHOLDS.csv")
    innerw = weights.groupby(["arm","weight","threshold"],sort=True)[
              ["ap","brier","sensitivity","precision","specificity","mean_risk"]].mean()
    weight_table = md_table(("组别","权重","阈值","Inner AP","Brier","Sensitivity","Precision","平均概率"),[
        (arm,w,cut,*(fmt(row[k]) for k in ("ap","brier","sensitivity","precision","mean_risk")))
        for (arm,w,cut),row in innerw.iterrows()
    ])
    b_notes=[]
    b_thresholds=[]
    for arm in ("B_LR","B_XGB"):
        ref=PAIRS[arm]
        current,baseline=threshold_at(pooled[arm],.5),threshold_at(pooled[ref],.5)
        ap_change=pooled[arm]["pooled"]["ap"]-pooled[ref]["pooled"]["ap"]
        brier_change=pooled[arm]["pooled"]["brier"]-pooled[ref]["pooled"]["brier"]
        b_notes.append(f"- {arm} 选择权重 {list(r['choice']['weight'] for r in choices[arm])}。"
                       f"外折 AP 差 {ap_change:+.6f}，Brier 差 {brier_change:+.6f}。"
                       f"0.50 下 Recall {current['sensitivity']:.2%} 对 {baseline['sensitivity']:.2%}，"
                       f"Precision {fmt(current['precision'])} 对 {fmt(baseline['precision'])}，"
                       f"假阳性 {current['fp']:,} 对 {baseline['fp']:,}。")
        for cutoff in (.10,.15,.50):
            current,baseline=threshold_at(pooled[arm],cutoff),threshold_at(pooled[ref],cutoff)
            changes = [fmt(current[k]-baseline[k]) if None not in (current[k],baseline[k]) else "N/A"
                       for k in ("sensitivity","specificity","precision")]
            b_thresholds.append((arm,f"{cutoff:.2f}",*changes,f"{current['fp']-baseline['fp']:+,}"))
    threshold_changes = md_table(("实验","阈值","Recall 差","Specificity 差","Precision 差","假阳性数差"),
                                 b_thresholds)
    doc("03_CLASS_WEIGHT_ANALYSIS","类别权重与识别权衡",f"""
正类倍数 1、1.5、2、3 分别在 LR 和 XGBoost 固定基线参数下评价。内折选择依据 AP，同分容差 1e-8 优先较低权重。
所有报告阈值均在原始概率上使用，0.50 为技术参考，0.10/0.15 为探索性描述。内折表说明权重如何改变同一阈值下的指标，外折比较评价按内折选权的整个策略。

{chr(10).join(b_notes)}

{threshold_changes}

B_LR 四个外折与参考概率逐条一致。第 4 外折权重 2 的 AP 差为 −0.000063，平均概率增加 8.59 个百分点，
相对于其余四折改变了合并排序。因此 B_LR 的五折平均 AP 与参考接近，合并 AP 降幅较大。
B_XGB 四折采用 1.5，逐折 AP 有升有降。两个模型的合并 Brier 均变差，0.10、0.15、0.50 的 Recall 均提高、Precision 均下降。
自然权重 1.0 更符合本次同时重视合并 AP 和概率可靠性的目标。

{weight_table}

[权重候选全部内折](CLASS_WEIGHT_RESULTS.csv) · [外折阈值与混淆矩阵](tables/OUTER_THRESHOLDS.csv) · [阈值指标五折均值和 SD](tables/OUTER_THRESHOLD_MEAN_SD.csv)
""")
    feature = pd.read_csv(OUT/"FEATURE_ENGINEERING_RESULTS.csv")
    tab = feature.groupby(["arm","candidate"]).metrics_ap.agg(["mean","std"])
    feature_table = md_table(("实验","特征版本","描述性 Inner AP 平均","Inner AP SD"),[
        (arm,candidate,fmt(row["mean"]),fmt(row["std"])) for (arm,candidate),row in tab.iterrows()])
    c_text = "\n".join(f"- {key} 五折选择 {dict(Counter(r['choice']['feature'] for r in choices[key]))}；"
                        f"对固定参考的 AP 差 {bootstrap[key,PAIRS[key],'ap']['value']:+.6f}，"
                        f"{folds_positive[key]}/5 个外折高于参考。" for key in ("C_LR","C_XGB"))
    doc("04_CLINICAL_FEATURE_ENGINEERING_REPORT","临床特征表达与版本对照",f"""
F0 保留锁定 38 字段。F1 增加既往住院和既往急诊计数的 log1p 两项，保护 0、非负整数语义及未记录状态。
该变换允许在 LR 中表达增加一次就诊的边际效应递减；对已能拟合阈值的树模型，效果仍依赖学习和抽样设计。
F2 在原始类别意义下表达年龄区间与既往住院、既往急诊与既往住院、糖尿病用药与既往住院的交互。
年龄保留源区间标签。未把行政编码作为计数，也未将化验状态与结果重复编码。
临床理由分别是年龄区间可能修饰再住院模式、两类既往服务可能反映不同照护路径、用药记录可能与既往利用共同反映照护路径差异。
各交互只使用获批原始字段与已批准的出院时点假设。缺乏个体时间戳，仍需后续独立确认。

{feature_table}

{c_text}

候选比较测试的是特征组合。F1 中两个计数变换的单独贡献与 F2 内各交互的单独贡献无法从本次结果拆分。
只将有临床依据且在 Outer 结果能重现的方案列为后续候选，维持 F0 为当前参考。
[派生版本](FEATURE_VARIANTS.json) · [38 个原始字段审计](FEATURE_IDENTITY_AUDIT.csv) · [原 173 列](ORIGINAL_173_FEATURES.csv)
""")
    miss = bundle["missingness"]
    lab = md_table(("化验","记录状态","住院","占 Train","事件率"), [
        (r["lab"],r["measurement"],f"{r['n']:,}",f"{r['share']:.2%}",f"{r['rate']:.2%}") for r in miss["counts"]
    ])
    use = md_table(("化验","独热列","历史 LR 系数","历史 RF MDI","历史 XGB Gain"),[
        (r["lab"],r["none_encoded_name"],*(fmt(r[k]) for k in
            ("historical_LR_coefficient","historical_RF_MDI","historical_XGB_gain"))) for r in miss["encoding_and_model_evidence"]
    ])
    strata = pd.DataFrame(miss["strata"])
    checks = strata.loc[strata.measurement.eq("Unmeasured")&strata.variable.eq("prior_inpatient")]
    util = md_table(("化验","既往住院档","未记录检测比例","该组观察事件率"),[
        (r.lab,r.level,f"{r.share_in_stratum:.2%}",f"{r.events/r.n:.2%}") for r in checks.itertuples()
    ])
    doc("05_MISSINGNESS_ANALYSIS","HbA1c 与血清血糖检测状态",f"""
{lab}

{util}

{use}

None 在两项化验中均为独立类别，正常和异常另有编码。历史模型已使用这些列；内部参数仅说明模型路径涉及该状态，
三类内部量各有不同尺度，无法解释为可比重要性或因果效应。年龄、性别、既往住院和用药分层的结果见随附数据。
缺乏可用于核验的机构与分时服务流程字段，无法识别是医嘱决策、记录缺漏、病情或机构工作流程造成的差异。存在机构和照护强度混杂的可能。
增添与 None 独热列完全重复的指示变量不提供新的记录信息，因此未增加重复列或开展该敏感性拟合。
如果后续取得可靠机构或测量时间信息，可在新的外折敏感性研究中核验检测状态的稳定性。
[分层数据](tables/LAB_MEASUREMENT_STRATA.csv) · [模型使用证据](tables/HISTORICAL_LAB_ENCODING_USAGE.csv)
""")
    first = bundle["lock"]["config"]
    fold_table = md_table(("Outer","Inner","拟合记录","held 记录","拟合患者","held 患者","拟合阳性","held 阳性"),[
        tuple(r[k] for k in ("outer","inner","fit","held","fit_patients","held_patients","fit_events","held_events"))
        for r in design["inner_membership"]
    ])
    doc("06_NESTED_CV_VALIDATION_REPORT","嵌套交叉验证和数据隔离",f"""
复用冻结 Train 五个患者外折，在各 Outer Training 内用种子 42 重新生成三个 StratifiedGroupKFold 分区。
内折清单 SHA-256 {first['inner_manifest_sha256']}，上游外折清单 {first['outer_manifest_sha256']}。
每份转换器记录拟合行及 held 行序列的 SHA-256。内折拟合只用本 Inner Training，外折重拟合只用完整 Outer Training。
各模型同一 Outer 的 held 行完全相同；八套合并预测各覆盖 63,303 条记录及 45,249 位患者、7,054 个阳性。
没有把 Phase 3 全 Train 转换器或 Phase 5 完整训练矩阵用于嵌套拟合。
Phase 4/5 已在同一 Train 患者分区上选过历史参数。固定参考、A 的局部边界以及 B/C 锁定参数以这一历史研究为起点。
因此本阶段的折内选择隔离适用于已登记的候选计划，外折结果仍条件于此前的候选设计与历史参数选择。独立泛化须由后续批准的封存 Test 评价。

{fold_table}

{selected}

[私有预测地址与哈希](OUTER_OOF_PREDICTIONS.LOCATION.json) · [外折预处理器与模型](MODEL_ARTIFACT_MANIFEST.json)
""")
    doc("07_BOOTSTRAP_COMPARISON_REPORT","配对患者级 Bootstrap",f"""
在选择后保存的完整 outer OOF 上执行 2,000 次同一患者层级抽样，种子 42。重复抽到的患者的全部住院都以相同权重计入，
每次抽样在所有模型上共享。AP 使用累计召回增量，AUROC 对平局贡献半分。下表显示同族参考的成对差值，
完整表还包含八组模型本身的区间以及 A 相对 LR、RF 参考的差值。
区间条件于已拟合的外折模型和当前队列，重采样过程中未重新拟合或重新搜索。选择总体更好的优化臂仍使用这批 Outer 结果。区间属于开发评价，重复搜索和跨医院表现的不确定性另需研究。

{delta_table}

[预定 AP、AUROC 与区间](PAIRED_BOOTSTRAP_RESULTS.csv) · [全部成对探索性比较](tables/EXPLORATORY_ALL_PAIRED_CONTRASTS.csv)
""")
    resource_table = md_table(("实验","层级","拟合","拟合秒","设备","峰值 RSS MiB","最大模型字节"),[
        (r["arm"],r["kind"],r["fits"],f"{r['fit_seconds']:.2f}",r["device"],f"{r['peak_rss_bytes']/2**20:.1f}",
         f"{r['max_model_bytes']:,}") for r in runtime["by_arm"]
    ])
    dev = read_json(OUT/"DEVICE_PROBE.json")
    times = dev["device_results"]
    doc("08_RESOURCE_AND_RUNTIME_REPORT","运行资源与检查点",f"""
正式运行完成 {runtime['fits']} 次基础分类拟合，300 次内折、40 次外折，另有 25 项选择及 1 项导出。
拟合合计 {runtime['fit_seconds']:.2f} 秒，首个正式任务至最后提交 {runtime['wall_seconds']:.1f} 秒，
进程 CPU 合计 {runtime['cpu_seconds']:.2f} 秒，峰值 RSS {runtime['peak_rss_bytes']/2**20:.1f} MiB。
动作的模型大小只含估计器，独立转换器见清单。

RTX 4060 CUDA 先在合成工作负载验证设备与重载一致性。当前同一合成基准 CPU／CUDA 中位拟合分别为
{times['cpu']['median']:.3f}／{times['cuda']['median']:.3f} 秒，设备策略因此锁定 {first['device'].upper()}。
正式作业未切换设备。CPU 正式作业未分配 GPU 拟合显存；驱动与 GPU 设备占用见预检报告。

{resource_table}

有效运行 ledger {runtime['attempt_states']}，重领任务 {runtime['resumed_tasks']} 个，恢复完整发布 {len(runtime['recovered_complete'])} 个。
初始 v1 的 F0 空派生项在组装阶段触发类型错误，发生在转换器和分类器拟合前。
v1.1 使用完全相同的成员与候选清单，旧失败、旧锁及独立 Run 保留。计算过程中每折写入安全目录并经哈希验证。

[运行 JSON](RUNTIME_SUMMARY.json) · [设备实测](DEVICE_PROBE.json) · [包括初始失败和当前产物的清单](MODEL_ARTIFACT_MANIFEST.json)
""")
    assessment = []
    for arm,ref in PAIRS.items():
        lo,hi=(bootstrap[arm,ref,"ap"][key] for key in ("lower_95","upper_95"))
        if lo==hi==0:
            verdict = "配对 AP 差在全部重采样中为零"
        elif lo<=0<=hi:
            verdict = "区间包含零，保留原方案作为参考"
        else:
            verdict = "取得同一批开发病例上的正向估计，纳入后续复核" if lo>0 else "开发区间完全低于零，降低该方案优先级"
        brier=pooled[arm]["pooled"]["brier"]-pooled[ref]["pooled"]["brier"]
        estimate = bootstrap[arm,ref,"ap"]["value"]
        t_arm = sum(r["fit_seconds"] for r in runtime["by_arm"] if r["arm"]==arm)
        t_ref = sum(r["fit_seconds"] for r in runtime["by_arm"] if r["arm"]==ref)
        assessment.append(f"- {arm} 对 {ref} 合并 AP {estimate:+.6f}，Brier {brier:+.6f}。{verdict}。"
                          f"含搜索拟合预算 {t_arm:.1f} 秒，对照 {t_ref:.1f} 秒。")
    return {"comparison":comparison,"historical":historical,"selected":selected,"delta":delta_table,
            "assessment":"\n".join(assessment),"weights":"\n".join(b_notes),"lab":lab,
            "a_text":a_text,"a_distribution":dict(a_selected),"positive_folds":folds_positive}


def prepare():
    bundle = publish()
    tables = OUT/"tables"
    figures = OUT/"figures"
    receipt=OUT/"FIGURE_MANIFEST.json"
    generator=sha256(ROOT/"src/medical_ai_lab/phase07b_figures.py")
    older=read_json(receipt) if receipt.exists() else {}
    if older.get("generator_sha256")!=generator or older.get("files")!=fingerprints(figures):
        nested=pd.concat([pd.read_csv(OUT/name) for name in ("XGB_LOCAL_SEARCH_RESULTS.csv","CLASS_WEIGHT_RESULTS.csv",
                                                            "FEATURE_ENGINEERING_RESULTS.csv")],ignore_index=True)
        held=pd.read_parquet(ROOT/bundle["manifest"]["oof_artifact"],columns=["arm","label","probability"])
        draw_all(figures,nested,held,bundle["study"],bundle["runtime"],bundle["missingness"],tables)
        write_json(receipt,{"generator_sha256":generator,"files":fingerprints(figures)})
    return bundle,summarize(bundle)


def finish(bundle,summary):
    tests = read_json(OUT/"test_evidence/pytest-summary.json")
    log = (OUT/"test_evidence/pytest.log").read_text(encoding="utf-8")
    combined = re.search(r"^TOTAL\s+\d+\s+\d+\s+(\d+)%",log,re.MULTILINE)
    per_module = {m:int(v) for m,v in re.findall(r"medical_ai_lab[\\/]([\w]+)\.py\s+\d+\s+\d+\s+(\d+)%",log)}
    ui=read_json(OUT/"UI_PREVIEW/browser-check.json")
    if (tests["exit_code"] or tests["passed"]<142 or tests["skipped"] or not combined
            or len(ui["screenshots"])<8 or not ui["completed_after_reload"]):
        raise ValueError("Incomplete pytest or UI proof")
    pngs,svgs=(sorted((OUT/"figures").glob(x)) for x in ("*.png","*.svg"))
    if len(pngs)!=12 or [x.stem for x in pngs]!=[x.stem for x in svgs]:
        raise ValueError("Missing matched scientific figures")
    for file in pngs+[OUT/"UI_PREVIEW"/name for name in ui["screenshots"]]:
        with Image.open(file) as image:
            image.verify()
    for file in svgs:
        if not ElementTree.parse(file).getroot().tag.endswith("}svg"):
            raise ValueError("Malformed SVG")
    head=git("rev-parse","HEAD")
    if git("status","--porcelain") or git("ls-files","--","data","outputs"):
        raise ValueError("Working tree or private file index failed")
    doc("09_TEST_REPORT","自动化测试与验证",f"""
保留历史 132 项。最终通过 {tests['passed']} 项，失败 {tests['failures']}、错误 {tests['errors']}、跳过 {tests['skipped']}。
耗时 {tests['wall_seconds']:.3f} 秒，pytest 主进程覆盖 {combined[1]}%。
真实后台路径另以 366 项完整检查点、产物哈希、变换器成员、预测读取及独立选择规则核验。
[完整日志](test_evidence/pytest.log)
""")
    doc("10_UI_UPGRADE_REPORT","工作站升级验收",f"""
实际浏览器复核 7B 实验控制、冻结候选、内外折状态、资源与最近结果。冻结计划绑定后台控制，具备真实暂停、取消、恢复和状态刷新能力。
对比页区分 Historical Validation Results、Nested Development CV Results 及 Not Independent Test Results。
报告页展示科研图和实际结果，患者风险功能保持锁定。重新加载后读回 340/340，保存 {len(ui['screenshots'])} 张截图。
[浏览器证据](UI_PREVIEW/browser-check.json)
""")
    reload_max = max(t["reload_max_abs_difference"] for t in bundle["manifest"]["tasks"]
                     if "reload_max_abs_difference" in t)
    transforms = len(bundle["manifest"]["fold_preprocessors"])
    report = f"""
Phase 7B 完成 300 次 Inner 和 40 次 Outer 分类器拟合。八组 Outer OOF 各覆盖 63,303 条 Train 住院，
患者及标签逐条对齐。完成 2,000 次配对患者聚类 Bootstrap、12 张 PNG/SVG 图和工作站升级。

## Nested Development CV Results

**Not Independent Test Results**

{summary['comparison']}

{summary['delta']}

{summary['assessment']}

A 的选择计数为 {summary['a_distribution']}。{summary['a_text']}。
A 局部搜索用时约为固定 XGBoost 的 9.1 倍，合并 AP 与 AUROC 均下降。两种加权策略均降低合并 AP、升高 Brier。
后续优先保留自然权重下的固定 XGBoost 与 LR，RF 可继续作固定参考。当前证据支持暂停 A 搜索、B 加权和 F2 交互方案。
[运行资源](phase07b/08_RESOURCE_AND_RUNTIME_REPORT.md)

## 类别权重、特征及缺失

{summary['selected']}

{summary['weights']}

{summary['lab']}

F1 在 LR 的五折中获选三次，合并 AP 增幅很小且配对区间跨零，可保留为低成本复核候选。
XGBoost 五折均选择 F0，与固定参考的 63,303 个预测逐条一致。F2 在 10 次特征选择中均未获选。
F1 的两个计数变换和 F2 的三个交互均以组合评价，当前结果无法拆分单项贡献。
两项未检测状态各有显式独热列，工作流程信息有限。患者级折隔离与冻结分区核验均通过。
外层训练缩小、历史候选先验和比较多个 Outer 策略产生的选择依赖限制最终推断。

## Historical Validation Results

{summary['historical']}

这些既有数字来自不同评价用途，作为背景保留。7B 的所有新参数均由内折选择。

## 验收

- 有效运行完成 366 项任务。拟合合计 {bundle['runtime']['fit_seconds']:.1f} 秒，峰值 RSS {bundle['runtime']['peak_rss_bytes']/2**20:.1f} MiB。
- 340 个估计器逐一验证重载，最大概率差 {reload_max:.3g}。{transforms} 个独立转换器经成员身份和 SHA-256 核验。
- 固定设备 {bundle['lock']['config']['device'].upper()}。初始 F0 组装错误发生在首个分类器拟合前，旧运行已归档。
- {tests['passed']} 项测试通过。Phase 4–6 文件与冻结数据保持原字节。本阶段基础模型只拟合到各 Outer Training。Test 继续封存，正式校准与 SHAP 未执行，Phase 8 未启动。
- 本地 Git {head}。配置锁 SHA-256 {sha256(LOCK)}。患者级数据、概率和模型仅保存于受限本地目录。

[所有拟合与模型](phase07b/MODEL_ARTIFACT_MANIFEST.json) · [患者级预测位置](phase07b/OUTER_OOF_PREDICTIONS.LOCATION.json) · [区间](phase07b/PAIRED_BOOTSTRAP_RESULTS.csv) · [验收](phase07b/acceptance.json)
"""
    doc("01_PHASE07B_REPORT","针对性模型优化与临床特征研究",
        report.replace("(phase07b/","("))
    full=OUTPUTS/"PHASE07B_REPORT.md"
    full.write_text("# Medical AI Lab · Baseline 001 · Phase 7B\n"+report+"\n",encoding="utf-8")
    write_json(OUT/"acceptance.json",{"complete":True,"phase":"7B","git_commit":head,
        "source_git":bundle["lock"]["study_git"],"run":bundle["run"]["id"],"actual_fits":340,
        "inner_fits":300,"outer_fits":40,"validation_decoded":False,"test_decoded":False,"test_sealed":True,
        "formal_calibration":False,"shap_run":False,"full_train_model_locked":False,"phase08_started":False,
        "oof_rows_each":63303,"bootstrap_replicates":2000,"scope":"Nested Development CV Results",
        "runtime":bundle["runtime"],"governance":bundle["governance"],"model_comparison":bundle["study"]["pooled"],
        "selection":bundle["study"]["choices"],"paired_intervals":bundle["study"]["intervals"],
        "tests":tests|{"coverage":int(combined[1]),"modules":per_module},
        "max_model_reload_probability_difference":reload_max,"fold_preprocessors":transforms,
        "figures":fingerprints(OUT/"figures"),"ui":ui,"report_sha256":sha256(full),
        "oof_sha256":bundle["manifest"]["oof_sha256"],"config_lock_sha256":sha256(LOCK),
        "artifact_manifest_sha256":sha256(OUT/"MODEL_ARTIFACT_MANIFEST.json"),"git_pushed":False})
    print(head,tests["passed"],340)
