"""Bilingual decision record and Phase 2 reports generated from the cohort outputs."""
from __future__ import annotations

from .cohort import CONFIG
from .cohort_figures import DISPLAY
from .cohort_stats import CDC_README, CDC_TABULAR, CMS_V26
from .uci_reports import local_time, md_table
from .uci_source import PAGE, PAPER


def write(output, filename, title, scope, body):
    (output / f"{filename}.md").write_text(
        f"# {title}\n\nBaseline 001 · Phase 2 · {scope}\n\n{body.strip()}\n", encoding="utf-8")


def table1_markdown(output, table, n, scope):
    body = []
    for row in table.itertuples():
        if row.type == "numeric":
            value = (f"{row.mean:.2f} ± {row.sd:.2f}; {row.median:g} "
                     f"[{row.q1:g}, {row.q3:g}]; {row.minimum:g}–{row.maximum:g}")
            body.append((row.domain, row.field, "Numeric", value, f"{row.valid_records:,}",
                         f"{row.missing_records:,}"))
        else:
            label = row.category if not row.official_description or isinstance(
                row.official_description, float) else f"{row.category} · {row.official_description}"
            body.append((row.domain, row.field, label, f"{int(row.n):,} ({row.percent:.2f}%)",
                         f"{row.valid_records:,}", f"{row.missing_records:,}"))
    write(output, "TABLE_1_OVERALL", "Table 1 — Baseline Characteristics of the Overall Study Cohort",
          scope, f"""
统计单位为单次住院记录，共 **{n:,}** 条。分类百分比的分母是全部 {n:,} 条住院记录，包含词法缺失类别；缺失和有效数为字段级数量。数值统计仅使用成功解析的观测，表中依次为均值 ± 样本标准差、中位数 [Q1, Q3]、最小–最大。医疗利用次数优先读中位数与四分位区间。年龄保留官方区间。表格按总体汇总。

{md_table(("Domain", "Field", "Category", "Overall", "Valid", "Missing"), body)}
""")


def render(summary, tables, manifest, config, output):
    frozen = manifest["status"] == "frozen"
    scope = f"Frozen {manifest['version']}" if frozen else "Draft candidate · awaiting disposition review"
    n, p = summary["records"], summary["patients"]
    patients = p["unique_patients"]
    outcome = summary["outcome"]
    status = "正式冻结" if frozen else "候选，等待出院去向审阅"
    cohort_s = summary["source_outcome"]
    common_sources = f"[UCI 数据说明]({PAGE}) · [Strack et al., Table 1–2]({PAPER})"
    def report(filename, title, body):
        write(output, filename, title, scope, body)

    decisions = md_table(("Decision", "生效日期", "获批规则与实现"), (
        (code, config["effective_date"], decision) for code, decision in config["decisions"].items()
    ))
    clarification = ", ".join(config["review_resolution"])
    report("01_COHORT_DECISION_RECORD", "队列决策记录", f"""
{decisions}

统一以原始年龄区间下界判断，保留原始字符串。以官方释义实施死亡、临终关怀、急性转院与护理层级的判断。保持记录层级筛选，患者分组用于后续治理。结局从合法原始标签确定，出院去向及其衍生或代理形式禁止进入主模型。

- 批准证据为研究负责人在本次 Phase 2 授权中的八项临床决策。
- 具体编码追加决策为 `{clarification or "未批准"}`。{config.get('review_approval_source') or '保持候选状态等待复核。'}
- 实际配置文件为 `{CONFIG.name}`，SHA-256 `{manifest['config_sha256']}`。状态为**{status}**。
- 合法原始标签保留。新二分类字段为 `readmission_early_binary`，映射 <30 → 1，>30 / NO → 0。

[配置快照](cohort_decisions.yaml) · [代码政策表](DISCHARGE_DISPOSITION_POLICY.csv)
""")
    (output / "COHORT_DECISION_RECORD.md").write_bytes((output / "01_COHORT_DECISION_RECORD.md").read_bytes())
    (output / "cohort_decisions.yaml").write_bytes(CONFIG.read_bytes())
    policy = tables["DISCHARGE_DISPOSITION_POLICY"]
    report("02_DISCHARGE_MAPPING_REPORT", "官方出院编码复核", f"""
逐一对照官方 `IDS_mapping.csv`。映射文件 SHA-256 为 `{manifest['mapping_sha256']}`。死亡 11、19–21，临终关怀 13、14，并将带临终关怀注记的 19–21 记为重叠条件。急性转院 2、10、29。正常及支持性居家、康复 22、长期照护医院 23、护理机构 3/4/24 均按官方释义处理。15 对应 Medicare 批准的急性期出院后专业护理 swing-bed；依据 CMS 的用途说明，作为出院后的护理转衔保留。7 记录 AMA 离院，16/17 释义为门诊转介，按记录离院的目标保留。

5、9、12、27、28 临床去向曾需人工确认。研究负责人随后明确批准两队列均排除这些编码，仍标记释义不确定，避免将它们重命名为急性转院。30 为未明确层级的其他机构，官方有码，源数据观察数为 0，无须改变当前冻结结果。如今后观察到 30 或真正无官方映射的代码，防误纳入并进入人工核对。

{md_table(("代码", "官方释义", "中文", "记录", "规则", "S1"), (
    (r.code, r.official_english_description, r.chinese_clinical_interpretation, r.observed_records,
     r.rule, "Eligible" if r.s1_eligible else "Excluded")
    for r in policy.itertuples(index=False)
))}

[完整政策表](DISCHARGE_DISPOSITION_POLICY.csv) · [CMS swing-bed](https://www.cms.gov/medicare/payment/prospective-payment-systems/skilled-nursing-facility-snf/swing-bed-providers)
""")
    flow = tables["COHORT_FLOW_COUNTS"]
    flow_md = md_table(("步骤", "逐步首次排除", "独立命中", "同时命中其他条件", "剩余记录", "剩余患者"), (
        (DISPLAY[row.step], row.sequential_excluded_records, row.nonexclusive_excluded_records,
         row.overlapping_records, row.remaining_records, row.remaining_patients)
        for row in flow.itertuples(index=False)
    ))
    age_md = md_table(("原始年龄段", "源记录", "最终排除", "留存"), (
        (age, row["source"], row["excluded"], row["retained"])
        for age, row in summary["age_counts"].items()
    ))
    report("03_COHORT_CONSTRUCTION_REPORT", "队列构建与冻结", f"""
**{status}** · `{manifest['version']}`

先验证列结构及关键标识符，再按年龄、死亡、临终关怀、急性转院、未知去向、专项裁决、合法结局顺序归因。所有规则均独立判定并保留，首次原因只用于流程加总。患者人数根据各步存留住院重新去重。

{flow_md}

源 {summary['source_records']:,} = 保留 {n:,} + 唯一排除 {summary['unique_excluded_records']:,}。剩余 {patients:,} 个独立患者编号。{summary['patients_with_both']:,} 位患者同时存在纳入和排除记录，其合格住院全部保留。最终临床与数据有效性判定不根据结局预测表现调整。

{age_md}

- 配置 `{manifest['config_sha256']}`
- 主队列 Parquet `{manifest['cohort_sha256']}`
- 映射 `{manifest['mapping_sha256']}`
- 源代码 `{manifest['git_source_version']}`

建立时间 {local_time(manifest['created_utc'])}（Asia/Taipei）。锁定文件随正式版本原子发布并保存状态、版本、配置和原始数据指纹。既有同版本校验后复用，内容不覆盖。

[流程表](COHORT_FLOW_COUNTS.csv) · [年龄表](tables/age_flow.csv) · [流程图](figures/01_cohort_flow.png)
""")
    report("04_PATIENT_LEVEL_SUMMARY", "患者层级与总体结局汇总", f"""
最终 {n:,} 条住院记录对应 {patients:,} 个独立患者编号。单次住院 {p['one_encounter']:,} 人，两次 {p['two_encounters']:,} 人，三次及以上 {p['three_or_more']:,} 人。重复住院 {p['repeat_patients']:,} 人（{p['repeat_patient_fraction']:.2%}），贡献 {p['repeat_encounters']:,} 条记录。每位患者平均 {p['mean_encounters']:.3f} 次，中位 {p['median_encounters']:g}，Q1–Q3 {p['q1_encounters']:g}–{p['q3_encounters']:g}，最大 {p['max_encounters']}。患者层级统计对所有合格记录进行计数，不人为选择代表住院。

{md_table(("原始标签", "源记录", "主队列记录"), ((key, cohort_s["counts"].get(key, 0), outcome["counts"].get(key, 0)) for key in ("<30", ">30", "NO")))}

主队列早期结局 {outcome['positive']:,} 条（{outcome['positive_fraction_full_source']:.4%}），源库 {cohort_s['positive']:,} 条（{cohort_s['positive_fraction_full_source']:.4%}）。该总体分布不用于逐变量关联或修改队列。恰好第 30 天不可独立复核；NO 表示来源内没有相应住院记录，计划性、糖尿病归因与跨系统捕获无法确定。后续所有分区、交叉验证与 Bootstrap 以患者为单位，评价单位为单次住院。

[患者计数](tables/patient_encounter_frequency.csv) · [总体结局图](figures/04_outcome.png)
""")
    table1_markdown(output, tables["TABLE_1_OVERALL"], n, scope)
    report("05_DESCRIPTIVE_STATISTICS_REPORT", "总体描述性统计", f"""
Table 1 使用 {n:,} 条住院记录，计数和分类频数按全队列。有效数及词法缺失数随字段给出。均值及样本标准差、Median 与 IQR、范围按记录测量。先看偏态医疗利用指标的中位数及 IQR。患者层级的描述汇总另列。年龄保留原始分组，化验保留原始类别。行政出院状态只用作描述。正式分区后方可按批准规则进行开发数据比较性统计，本阶段没有假设检验、P 值或 OR。

[总体 Table 1](TABLE_1_OVERALL.md) · [结构化 CSV](TABLE_1_OVERALL.csv) · [图表目录](figures/)
""")
    m = tables["missingness_comparison"]
    lab = tables["lab_states"]
    report("06_MISSINGNESS_REPORT", "临床数据完整性与化验状态", f"""
词法缺失定义沿用 Phase 1，`?`、空字符串与字面 NaN 单列。下表的变化单位为百分点，每列比例的分母为各自数据集的住院记录总数。

{md_table(("字段", "原始缺失率 %", "主队列缺失率 %", "变化 pp", "主队列缺失数"), (
    (r.field, f"{r.source_missing_percentage:.2f}", f"{r.cohort_missing_percentage:.2f}",
     f"{r.change_percentage_points:+.2f}", r.cohort_missing_records)
    for r in m[m.focus].itertuples(index=False)
))}

{md_table(("化验", "状态", "记录", "%"), (
    (r.field, r.state, r.records, f"{r.percent:.2f}") for r in lab.itertuples(index=False)
))}

None 表示未检测，Norm 表示已测正常；其余合法异常档位保留原值。候选建议为体重高缺失可考虑排除，化验保留原始分类，接诊专科及支付方等待适用性与公平性审查。没有删除字段、填补、编码或标准化拟合。

[各列缺失变化](tables/missingness_comparison.csv) · [化验状态](tables/lab_states.csv)
""")
    grouped = tables["ICD_MAPPING_PROPOSAL"].groupby(["field", "status"], as_index=False).records.sum()
    report("07_ICD_MAPPING_VALIDATION_REPORT", "ICD-9-CM 候选分组技术验证", f"""
根据 CDC/NCHS 2008-10-01 版（FY2009）历史术语说明、CMS v26 索引和原论文 Table 2。公开 UCI 数据无可核对的住院日期，因此即便可以匹配单个词表，也不能证实覆盖实际 1999–2008 每个年份的编码定义。CMS v26 和 CDC 诊断 Tabular List 二进制下载在本机出现 TLS/网关错误；已查阅官方版本说明及论文的分组范围。当前验证是原始字符串形态和候选区间层级，没有逐码目录验证。

{md_table(("诊断字段", "验证状态", "位置数"), ((r.field, r.status, r.records) for r in grouped.itertuples(index=False)))}

保留所有诊断原始字符，V/E 单列。形态兼容的数字代码可按论文范围做描述性分组，其他形态兼容代码记为待语义验证。短数字码可能丢失前导零，不补零、不按数值输入、不强行归入疾病。本次仍有 {int(tables['ICD_UNRESOLVED_SUMMARY'].records.sum()):,} 个诊断位置存在形态未解；词法缺失另计。没有将候选分组写入队列模型输入。

[候选字典](ICD_MAPPING_PROPOSAL.csv) · [未解原码与频数](ICD_UNRESOLVED_SUMMARY.csv) · [CDC 版本说明]({CDC_README}) · [CDC 档案]({CDC_TABULAR}) · [CMS 归档]({CMS_V26}) · [论文 Table 2]({PAPER}#tab2)
""")
    report("08_FEATURE_ELIGIBILITY_REVIEW", "特征资格与数据泄漏", f"""
patient_nbr 仅分组，encounter_id 仅追踪。readmitted 和 readmission_early_binary 均为结局，出院去向及其独热、代理和派生形式禁止进入主模型。成员资格、排除原因及完整数据中的患者累计住院数皆为治理信息，未来记录可能进入完整数据窗口，故不能冒用为此前次数。保留来源论文定义的既往一年医疗利用字段为候选，仍需核实出院时可获得性。住院诊断、治疗、用药调整及实验结果等保留条件审查。没有拟合、筛选、编码或冻结特征集。

[结构化矩阵](FEATURE_ELIGIBILITY_MATRIX.csv)

{common_sources}
""")
    report("09_SENSITIVITY_COHORT_PLAN", "S1 敏感性候选", f"""
S1 仅放宽官方释义明确为 Unknown 或 Not Available 的去向，年龄、死亡、临终关怀、急性医院转院、追加批准排除的五个编码、标识符和结局规则一致。18 为 NULL，25 为 Not Mapped，26 为 Unknown/Invalid 的混合含义（观测数为 0）。不能从这些标签识别明确的普通 Unknown 或 Not Available。S1 有 {summary['s1_records']:,} 条记录、{summary['s1_patients']:,} 个患者、{summary['s1_outcome']['positive']:,} 条早期结局。相较主队列增加 {summary['s1_additional_records']:,} 条记录与 {summary['s1_additional_patients']:,} 名独立患者。S1 候选成员清单保存在受控本地队列目录，无独立正式分区。

未来应先在主队列和 S1 患者并集确定统一分区映射，同一患者跨队列仍保持同一分区。如 S1 后续引入额外患者，先批准总体分配规则。当前 S1 两队列成员相同，无法开展有区分度的敏感性比较。
""")
    report("10_PROTOCOL_UPDATE_REPORT", "研究协议更新与待核事项", f"""
研究协议 v0.2 将已经获批的人群、年龄、排除顺序、预测时点、标签、预测单位、患者分组、重复住院、去向禁用和 S1 规则与其余仍待审批的工作区分。主队列状态为 **{status}**。追加五个编码的排除保留决策证据，无法确认的 30 号编码没有观察记录。

Phase 3 待确定特征资格、短码与 ICD 候选分组、缺失与类别策略、患者级分区比例及共同分组规则、交叉验证折数、候选模型超参数与选择标准、主要指标、概率校准、临床阈值及 DCA、患者层级 Bootstrap、亚组与公平性。全队列总体结局已审阅，未来内部留出必须独立于模型开发及选择。

[研究协议 v0.2](../../docs/RESEARCH_PROTOCOL_DRAFT.md)
""")
