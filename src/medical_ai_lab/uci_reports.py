"""Render audit narratives and dictionaries from the computed evidence."""
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .uci_audit import PHASE01
from .uci_schema import DISCHARGE
from .uci_source import PAGE, PAPER

SOURCES = f"[UCI release]({PAGE}) · [Strack et al., 2014, full text and tables]({PAPER})"


def md_table(head, rows):
    def text(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(head) + " |",
                      "| " + " | ".join("---" for _ in head) + " |",
                      *("| " + " | ".join(text(value) for value in row) + " |" for row in rows)])


def local_time(value):
    return datetime.fromisoformat(value).astimezone(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")


def write(output: Path, filename: str, title: str, content: str):
    (output / f"{filename}.md").write_text(
        f"# {title}\n\nFull-source descriptive audit · Baseline 001 · Phase 1\n\n"
        f"{content.strip()}\n", encoding="utf-8",
    )


def render_reports(s: dict, output: Path = PHASE01):
    source, p, outcome = s["source"], s["patients"], s["outcome"]
    n = s["records"]
    files = md_table(("文件", "字节", "SHA-256"), (
        (name, f"{row['bytes']:,}", row["sha256"]) for name, row in source["files"].items()
    ))
    write(output, "01_DATA_SOURCE_REPORT", "官方数据来源", f"""
UCI 发布名为 **Diabetes 130-US Hospitals for Years 1999–2008**，数据由 130 家美国医院及综合医疗网络在 1999–2008 年记录。UCI 标注入库日期为 2014 年 5 月 2 日、101,766 个住院实例及 47 个 Feature。官方特征数排除两个 ID 和一个目标。下载和解压均直接使用 UCI 归档，实际下载时间为 {local_time(source['downloaded_at_utc'])}。

- 推荐数据引用为 Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999–2008* [Dataset]. UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C5230J)
- 原始研究为 Strack B, DeShazo JP, Gennings C, Olmo JL, Ventura S, Cios KJ, Clore JN. *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records*. BioMed Research International. 2014, 781670。变量参考原文 Table 1，诊断分组参考其 Table 2。论文的分析子集及变量目录口径与 UCI 发布文件有差异。 [原文及表格]({PAPER}) · [论文 DOI](https://doi.org/10.1155/2014/781670)
- 许可为 CC BY 4.0，保留作者与来源，说明任何后续改动。 [许可](https://creativecommons.org/licenses/by/4.0/)
- 实际下载地址及文件为 [UCI 官方归档]({source['actual_url']})。官方压缩包内文件名为 {', '.join(source['original_member_names'].values())}。

{files}

{SOURCES}
""")
    write(output, "02_DATA_INTEGRITY_REPORT", "原始数据结构与完整性", f"""
严格 UTF-8 读取并保留原始字符串。表头为 {s['fields']} 个唯一名称，逐行列宽一致，解析成功 {n:,} 条。UCI 元数据报告 {s['official_records']:,} 个实例和 {s['official_features']} 个 Feature。CSV 由 47 个普通字段、`patient_nbr`、`encounter_id` 和 `readmitted` 构成。普通字段是否适合建模仍按资格矩阵逐项决策。论文历史研究的属性数口径另见 Table 1 和方法。

- 完全重复行的额外副本 {s['duplicate_rows_after_first']:,}。重复住院 ID 的额外副本 {s['duplicate_encounter_rows_after_first']:,}。
- 缺失患者 ID {s['missing_patient_ids']:,}，缺失住院 ID {s['missing_encounter_ids']:,}，缺失标签 {outcome['missing']:,}，非法标签 {outcome['illegal']:,}。
- ZIP CRC 完整性通过。官方页面和归档未发现出版方 SHA-256。表中是从 HTTPS 官方归档取得后计算的本地指纹，原始数据读取前后及交付前复核。
- 数字逻辑类型、范围、唯一值数及分类频数见 [字段字典](DATA_DICTIONARY.csv)、[数值范围](tables/numeric_summary.csv)、[字段频数](tables/field_frequencies.csv)。频数表排除两个标识符的值，字典保留其唯一值计数。

{files}
""")
    write(output, "03_PATIENT_LEVEL_AUDIT", "患者层级审计", f"""
在 {n:,} 条住院记录中识别出 **{p['unique_patients']:,}** 个独立患者编号。患者平均记录数 {p['mean_encounters']:.3f}，中位数 {p['median_encounters']:g}，Q1–Q3 为 {p['q1_encounters']:g}–{p['q3_encounters']:g}，最大值 **{p['max_encounters']}**。

{md_table(("患者住院记录数", "患者数"), (("1", p['one_encounter']), ("2", p['two_encounters']), ("≥3", p['three_or_more'])))}

重复住院患者 **{p['repeat_patients']:,}**，占患者 {p['repeat_patient_fraction']:.2%}，贡献 **{p['repeat_encounters']:,}** 条住院记录，占记录 {p['repeat_encounter_fraction']:.2%}。同一患者出现多个已知年龄段 {p['multiple_valid_age_bands']:,} 人，跨十年年龄区间可以合理发生。出现不同已知性别类别 {p['conflicting_known_gender']:,} 人，出现不同已知种族类别 {p['multiple_known_race_categories']:,} 人，需审查原始记录的一致性。计数排除未知值，不推断哪条记录正确。

患者内记录相关。后续应按 `patient_nbr` 隔离所有模型开发、交叉验证与留出分区，Bootstrap 抽取患者及其全部目标住院记录。评价单位仍是单次合格住院。公开 CSV 没有可验证的入院/出院日期，住院编号仅用于定位，无法据此开展纵向时间分析。没有在本阶段创建正式分区。

[患者计数表](tables/patient_frequency.csv) · [患者分布图](figures/02_patient_encounters.png)
""")
    dictionary = pd.read_csv(output / "DATA_DICTIONARY.csv", keep_default_na=False)
    for lang, title, groups in (
        ("en", "Clinical data dictionary", ("Field", "Definition", "Type / unit", "Raw missing", "Candidate role")),
        ("cn", "完整临床数据字典", ("原始字段", "中文定义", "类型及单位", "词法缺失", "候选用途")),
    ):
        rows = [(row.field, getattr(row, f"definition_{lang}"), f"{row.logical_type} / {row.unit}",
                 f"{row.missing_count:,} ({row.missing_percentage:.2f}%)", row.proposed_role)
                for row in dictionary.itertuples(index=False)]
        body = ("The associated CSV records field-specific observed codes, missing encodings, "
                "discharge availability, leakage concerns, reference and uncertainty. "
                "Candidate roles need approval." if lang == "en" else
                "配套 CSV 提供每列类别定义、观测状态、缺失编码、预测时点、泄漏顾虑、出处、处理建议和不确定性。候选用途等待审阅。")
        write(output, f"0{4 if lang == 'en' else 5}_DATA_DICTIONARY_{lang.upper()}",
              title, f"{body}\n\n{md_table(groups, rows)}\n\n[完整结构化字典](DATA_DICTIONARY.csv)\n\n{SOURCES}")
    top_missing = md_table(("字段", "词法缺失数", "记录占比"), (
        (row["field"], f"{row['missing_count']:,}", f"{row['missing_percentage']:.2f}%")
        for row in s["missing_top"] if row["missing_count"]
    ))
    labs = md_table(("字段", "原始类别与频数"), (
        (key, ", ".join(f"{label}={count:,}" for label, count in counts.items()))
        for key, counts in s["lab_states"].items()
    ))
    write(output, "06_MISSINGNESS_REPORT", "缺失与未检测状态", f"""
{top_missing}

{labs}

`?`、空值和字面 `NaN` 按词法缺失统计。类别记号 `Unknown/Invalid`、`Not Available` 与 `NULL`，以及三个行政 ID 映射中的特殊代码独立计数。对于无法从上游识别“不适用”与“未记录”的项目，保留源状态和不确定性。

两个实验室字段的 `None` 表示未测量，`Norm` 表示已测正常，阈值类别表示已测结果分档。优先考虑单独保留未测类别及评估检测申请行为。高缺失的体重、支付方和专科先保留原字段，由研究者确认候选去留。诊断缺失的记录需核对逻辑；未来填补等处理仅在预批准方案的训练折中拟合。本阶段没有填补、删列或宣称缺失机制已确定。

[缺失表](tables/missingness.csv) · [缺失率图](figures/06_missingness.png) · [聚合共缺失热图](figures/13_missingness_heatmap.png) · [化验状态图](figures/11_lab_states.png)

{SOURCES}
""")
    write(output, "07_OUTCOME_AUDIT", "总体再入院结局", f"""
{md_table(("原始编码", "条数", "占全库"), ((f"`{k}`", f"{v:,}", f"{v/n:.2%}") for k, v in outcome['counts'].items()))}

源定义区分早期再入院、较晚再入院和来源中未记录后续住院。原始表的字面编码为 `<30`、`>30` 与 `NO`，未发现等于 30 天的独立类别或可重算的时间差。论文叙述使用出院后 30 天内，Table 1 用小于和大于 30 天阐述编码。恰好第 30 天如何归类无法从公开字段复核。

拟议技术汇总把 `<30` 记为阳性（{outcome['positive']:,}），`>30` 与 `NO` 暂记阴性（{outcome['negative']:,}）。全库事件比例 {outcome['positive_fraction_full_source']:.4%}，阴阳性比 {outcome['negative_to_positive']:.2f}∶1；无排序能力的 AP 参考水平为 {outcome['ap_no_skill_reference']:.6f}。这仅是患病率类基准，源标签与原始文件未改动。

`NO` 只表示来源库中无相应记录。计划性、原因、糖尿病归因和是否同院不可确定。已经生成并查看全库总体结局分布，交付后也可由研究者查阅。后续测试集可定义为未参与建模与模型选择的内部留出集，无法声称所有源库信息均从未查看。本阶段不计算按结局分层的描述、P 值、OR、变量排名或预测性能。

{SOURCES}
""")
    icd = md_table(("字段", "兼容形态记录", "兼容形态码数", "缺失", "非标准", "含小数", "V 类", "E 类"), (
        (r["field"], r["shape_compatible_rows"], r["shape_compatible_distinct"], r["missing"],
         r["nonstandard"], r["decimal_rows"], r["v_rows"], r["e_rows"]) for r in s["icd"]
    ))
    dist = md_table(("候选临床组", "基于官方释义的代码", "观察记录"), (
        (group, ", ".join(codes), f"{s['discharge'].get(group, 0):,}") for group, codes in DISCHARGE.items()
    ))
    write(output, "08_ICD_AND_MAPPING_REPORT", "ICD-9-CM 与官方行政编码", f"""
{icd}

保留 ICD-9-CM 原始字符串，语法兼容数是表面形态计数，尚未接入版本化完整术语表核实每个码。短字符串如 `38`、`8` 可能反映前导零丢失，但没有自动补零。小数与 V/E 代码分开保存。候选描述分组基于论文 Table 2 的范围，泌尿生殖组包括肾脏及相关系统，图 09 按主诊断汇总。诊断次序和不完整编码不足以确定糖尿病分型、严重程度或合并症评分。

三个行政映射块均成功读取，已观测代码全部查到映射，未发现重复定义同一代码的情况。部分不同代码共享同一释义，例如入院来源两个代码对应 Not Available；这是重复标签而非重复编码。NULL、Not Mapped 和 Unknown/Invalid 等保留独立含义。

{dist}

急性医院转院单列，护理、康复或其他机构转衔单列，另将院内死亡与带临终关怀语义的死亡代码分开。对 `11` 的解释来自 Expired 释义和原论文排除院内死亡的上下文。附表含全部官方代码、原始英文释义、频数、重复释义及特殊状态。

[官方映射与频数](tables/official_mapping.csv) · [ICD 语法](tables/icd_syntax.csv) · [ICD 分组](tables/icd_groups.csv)

{SOURCES}
""")
    issues = pd.read_csv(output / "tables" / "quality_issues.csv", keep_default_na=False)
    found = issues[issues.affected_count.gt(0)]
    write(output, "09_CLINICAL_DATA_QUALITY_REPORT", "临床合理性与数据质量", f"""
运行 {len(issues)} 条记录化检查，其中 {len(found)} 条有非零发现。计数跨问题可能重叠。患者属性不一致按患者组计数，其他项目以住院记录计数。

{md_table(("Issue ID", "字段", "影响数量", "临床解释", "建议"), (
    (r.issue_id, r.field, r.affected_count, r.clinical_interpretation, r.proposed_action)
    for r in found.itertuples(index=False)
))}

检查涵盖年龄区间、住院时长、诊断及各类利用/操作/用药计数、药物状态、行政映射、结局、标识符、重复及缺失。高利用个体可以真实存在，偏离分布的高值仅作核查线索。所有发现保留原始数据，待研究者审批任何纳排、重编码或处理规则。

[完整检查及零发现记录](tables/quality_issues.csv) · [数值范围](tables/numeric_summary.csv)
""")
    write(output, "10_DATA_LEAKAGE_AUDIT", "出院预测时点与泄漏风险", f"""
对 {s['fields']} 列逐项审查。Grouping Only、Outcome Only、Prohibited Feature、Eligible Candidate、Conditional Candidate 和 Uncertain 共六类用于区分拟议用途。

- 患者和住院编号只用于治理、分组与追查。未来结局仅用于评价，任何派生都不进入预测输入。
- 出院去向反映除死亡、临终、转院死亡语义、照护路径等决策，且最终写入时间未知，拟仅用于队列证据。住院天数仅在完成出院时可知，预测触发早于出院时面临时间不一致。
- 既往门诊、急诊和住院次数由论文定义为此前一年。验证真实抽取窗口和索引时点能否排除本次及未来记录。住院检验、用药调整和诊断编码可能在记录完成前不可用，测量或处方行为也可能代理严重程度与机构实践。
- 支付方、接诊专科和人口类别可能代理机构、可及性及受保护属性。公开文件无医院标识或可用于对账的精确日期，无法以公开形式证实完全没有时间泄漏或 ID 代理。
- 资格来自临床时间与来源证据，未做拟合或按结局排名。未来正式特征列表须研究者批准。

[逐字段资格矩阵](FEATURE_ELIGIBILITY_MATRIX.csv) · [变量字典](DATA_DICTIONARY.csv)
""")
    impact = md_table(("候选规则", "涉及记录", "涉及患者"), (
        (r["candidate_rule"], f"{r['affected_records']:,}", f"{r['affected_patients']:,}")
        for r in s["cohort_impacts"]
    ))
    draft = f"""
**候选草案，等待临床审批。** 影响计数仅有汇总，规则可能重叠。最后四项各自展示候选排除并集。

UCI 源纳入为糖尿病相关诊断的住院记录，住院 1–14 天且进行实验室检查并接受药物。拟议研究规则是在官方发布库上定义目标使用场景。先核对唯一有效 encounter_id、有效 patient_nbr 与可接受原始标签，保留同一患者多次合格住院，将其维持在同一患者分区。

- **Recommended Primary Cohort** · 建议从能明确落在成年范围的 ≥20 岁年龄段开始。10–19 岁分档跨越常用成人年龄界限，无法识别其中 18–19 岁。拟排除院内死亡、临终关怀及其死亡代码、急性医院转院、未知去向；保留其他符合标准的记录并单列特殊去向审查。排除转院是因为索引出院与连续住院路径的解释可能冲突。
- **Alternative Cohort** · 保持对院内死亡、临终关怀、标识符、标签及年龄的规则，保留已编码的转院及未知去向。增加覆盖，但结局解释更不确定。
- **Potential Sensitivity Analysis** · 将主方案进一步限制到回家及家庭支持出院。另分别审查保留所有已记录年龄段的影响。长期护理、康复、AMA、内部转床及仍在治疗的行政状态应由研究者明确目标使用场景。

{impact}

方案影响不依据阳性预测难度或未来模型表现制定。未写出患者级候选清单，未冻结研究队列或分区。

[候选规则影响数据](tables/cohort_rule_impacts.csv) · [出院去向官方映射](tables/official_mapping.csv)

{SOURCES}
"""
    write(output, "11_COHORT_CRITERIA_DRAFT", "临床研究队列草案", draft)
    write(output, "COHORT_CRITERIA_DRAFT", "临床研究队列草案", draft)
    write(output, "12_DATASET_LIMITATIONS", "公开发布数据的研究局限", f"""
- 1999–2008 年美国医疗实践及编码体系与当代和其他国家不同。论文的多机构来源只能说明来源范围；公开 CSV 缺乏医院/系统标识，无法作院级留出或以此声明多中心外部验证。
- 缺乏可验证的入院、出院和再入院日期、出院预测触发时间及统一随访时长。无法在公开 CSV 中创建可验证的真实时间分区、重算 30 天、估计删失或重建跨机构纵向就医。ID 数值顺序不作为日期代理。
- 结局只涵盖数据源可观察的再入院。网络外就医可能漏记，原因、计划性、归因、入院意图和其他竞争事件缺少充分信息。
- 记录用药集中在住院期间，院外药物、依从性和随访缺乏。社会经济和家庭支持数据不完整，支付方仅为行政代理。
- 诊断编码和化验选测行为缺乏足够准确的分型、严重程度、疾病负担及完整性证据。已有患者级不一致信号。数据集原始入选条件和拟议研究的目标场景均影响外推。

{SOURCES}
""")
    for variant, index in (("EN", "04"), ("CN", "05")):
        (output / f"DATA_DICTIONARY_{variant}.md").write_bytes(
            (output / f"{index}_DATA_DICTIONARY_{variant}.md").read_bytes())
    (output / "DATA_LEAKAGE_AUDIT.md").write_bytes((output / "10_DATA_LEAKAGE_AUDIT.md").read_bytes())
    assert json.loads((output / "AUDIT_SUMMARY.json").read_text(encoding="utf-8"))["records"] == n
