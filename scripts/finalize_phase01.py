"""Reconcile Phase 1 evidence and write the local acceptance deliverables."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    from medical_ai_lab.core import OUTPUTS, ROOT, write_json
    from medical_ai_lab.uci_audit import PHASE01
    from medical_ai_lab.uci_reports import local_time, md_table, write
    from medical_ai_lab.uci_source import RAW, sha256, verify

    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    output = PHASE01
    evidence = output / "test_evidence"

    def read(path):
        return json.loads(path.read_text(encoding="utf-8-sig"))

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, encoding="utf-8").strip()

    baseline = read(output / "phase00_snapshot" / "acceptance.json")
    summary = read(output / "AUDIT_SUMMARY.json")
    manifest = verify()
    if summary["source"] != manifest:
        raise ValueError("Acquisition manifest does not match the audited source")
    tests = read(evidence / "pytest-summary.json")
    log = (evidence / "pytest.log").read_text(encoding="utf-8")
    coverage = re.search(r"^TOTAL\s+\d+\s+\d+\s+(\d+)%", log, flags=re.MULTILINE)
    if not coverage or tests["exit_code"] != 0 or tests["skipped"]:
        raise ValueError("Final test evidence is missing or incomplete")
    coverage_percent = int(coverage[1])
    browser = read(output / "UI_PREVIEW" / "browser-check.json")
    for shot in browser["screenshots"]:
        with Image.open(output / "UI_PREVIEW" / shot) as image:
            image.verify()
    figures = list((output / "figures").glob("*.png"))
    if len(figures) != 13 or not all(path.with_suffix(".svg").is_file() for path in figures):
        raise ValueError("Missing audited figure pairs")
    for figure in figures:
        with Image.open(figure) as image:
            image.verify()
    head = git("rev-parse", "HEAD")
    private_tracked = [name for name in git("ls-files").splitlines()
                       if name.startswith(("data/", "outputs/"))]
    if private_tracked or git("remote"):
        raise ValueError("Patient-level data governance or local-only Git scope violated")
    prior = read(output / "phase00_snapshot" / "prior-project.json")
    unchanged = prior == read(output / "prior-project-after.json")
    if not unchanged:
        raise ValueError("Prior project Git snapshot differs")
    formal_dirs_empty = {name: not any(path.is_file() for path in (ROOT / "data" / name).rglob("*"))
                         for name in ("interim", "processed")}
    if not all(formal_dirs_empty.values()):
        raise ValueError("Unexpected derived file outside Phase 1 aggregate directories")

    write(output, "13_TEST_REPORT", "Phase 1 自动化验收", rf"""
实测 **{tests['passed']} 通过、{tests['failures']} 失败、{tests['errors']} 错误、{tests['skipped']} 跳过**，墙钟时间 {tests['wall_seconds']:.2f} 秒，行覆盖率 {coverage_percent}%。保留 Phase 0 的 26 项测试。

```powershell
.\.venv\Scripts\python.exe scripts/run_tests.py
.\.venv\Scripts\python.exe -m pytest --cov=medical_ai_lab --cov-report=term-missing --junitxml=outputs/phase01/test_evidence/pytest.xml
.\.venv\Scripts\python.exe -m ruff check app.py src scripts tests
.\.venv\Scripts\python.exe scripts/acquire_uci.py --verify
node scripts/capture_phase01.mjs
```

覆盖官方下载端点与归档路径、ZIP 和原始文件哈希、精确字符串与列宽、字典覆盖、两个 ID 的角色、重复患者、行政映射、标签、ICD、缺失、异常、真实审计只读回归、CSV/PNG/SVG、三语 UI 与正式操作权限。使用真实数据的测试止于完整性审计和描述性重复验证；原有建模回归继续使用合成数据。

命令行不暴露真实数据训练、冻结、划分或正式测试命令。后台拒绝未登记运行及非合成配置。通过强制构造配置和传入真实结构测试了模型入口拒绝。初轮测试发现 Windows 子进程输出解码警告，已改为按 UTF-8 读取并重跑。

[pytest 日志](test_evidence/pytest.log) · [结构化结果](test_evidence/pytest-summary.json) · [JUnit](test_evidence/pytest.xml)
""")
    width_table = md_table(("语言", "视口 px", "卡片容器 px", "列数", "最大文字行数"), (
        (row["language"], row["viewport"], row["grid_width"], row["columns"], row["largest_text_lines"])
        for row in browser["widths"]
    ))
    write(output, "14_UI_UPGRADE_REPORT", "工作台与响应式布局", f"""
在原工作台 13 模块上升级。Research Overview 显示来源、真实住院记录、患者、字段、SHA-256 审计状态和阶段。Data Explorer 默认提供字典、词频、缺失、分布、患者汇总、总体结局；可另看 25 条受限预览。Cohort Builder 显示候选规则和官方编码，队列按钮禁用。Statistical Analysis 提供非结局分层的真实分布与质量图，正式统计检验与回归保持锁定。Preprocessing 仅显示候选资格和风险。Research Reports 展示本地报告及 13 幅图。Settings 实际复核文件校验。原合成功能继续使用明确的独立选项卡与结果标签。

用实际 Edge 会话测量每组卡片的容器列数、文本是否横向裁切及文字行数。英语、简体中文、日语的关键界面文案通过实测。技术字段、原始代码、审计报告及图题使用原始语言。共保存 {len(browser['screenshots'])} 张截图。

{width_table}

浏览器实测正式训练与密封测试按钮均禁用。正式队列冻结、测试、校准、模型评价和患者风险输出继续等待授权。 [浏览器证据](UI_PREVIEW/browser-check.json)
""")
    patient, outcome, discharge = summary["patients"], summary["outcome"], summary["discharge"]
    hashes = md_table(("原始文件", "字节", "SHA-256"), [
        (name, f"{item['bytes']:,}", item["sha256"]) for name, item in manifest["files"].items()
    ])
    missing_rows = md_table(("字段", "缺失条数", "缺失率"), [
        (item["field"], f"{item['missing_count']:,}", f"{item['missing_percentage']:.2f}%")
        for item in summary["missing_top"][:3]
    ])
    report = f"""# Medical AI Lab · Phase 1 工作报告

Independent Research Project 002 · Baseline 001

审计时间 {local_time(summary['audited_at_utc'])}（Asia/Taipei）

## 获取与完整性

沿用项目 `{ROOT}` 与独立 Python {baseline['python']}。开始时 Git 工作为干净状态，Phase 0 基准 `{baseline['git_commit']}`。保留 [Phase 0 快照](phase01/phase00_snapshot/) 与原有模型证据，旧 Medical Imaging AI Lab 的 HEAD 和工作树状态前后相同。Phase 1 提交 `{head}`，仅本地 Git。真实数据、聚合证据、受限预览和私人环境路径均留在本机输出目录。

已从 UCI 官方归档下载并完成 ZIP CRC、严格 UTF-8 解析及 SHA-256 前后复核。文件在 `data/raw/uci_diabetes_130/`；官方未发布可核对的 SHA-256，下面是本地指纹。

{hashes}

## 实际数据与诊断发现

- {summary['records']:,} 条住院记录、{patient['unique_patients']:,} 个独立患者编号、{summary['fields']} 列。UCI 的 47 个 Feature 不含两个 ID 和一个标签，也不代表最终可用的预测变量。
- {patient['repeat_patients']:,} 个患者组重复住院，占 {patient['repeat_patient_fraction']:.2%}，贡献 {patient['repeat_encounters']:,} 条记录。每名患者最多 {patient['max_encounters']} 条。重复 encounter_id 为 {summary['duplicate_encounter_rows_after_first']}，缺失 patient_nbr 为 {summary['missing_patient_ids']}。
- `<30` 为 {outcome['positive']:,} 条，占 {outcome['positive_fraction_full_source']:.4%}。类别比约 {outcome['negative_to_positive']:.2f}∶1，无排序能力 AP 参考为 {outcome['ap_no_skill_reference']:.6f}。恰好第 30 天的编码无法独立复核，`NO` 只表示无源库记录。
- `A1Cresult` 的未检测 `None` 有 {summary['lab_states']['A1Cresult']['None']:,} 条，`max_glu_serum` 有 {summary['lab_states']['max_glu_serum']['None']:,} 条。原始字符串保留，`Norm` 为已测正常。
- ICD-9-CM 的部分字符串缺少标准长度，三个诊断字段分别发现 {', '.join(f"{row['nonstandard']:,}" for row in summary['icd'])} 条形态异常。可按兼容形态进行候选汇总，但完整临床释义、缺前导零修正及最终组合尚未验证。
- 官方出院映射的已见代码覆盖率为 100%。`11`（院内死亡）{discharge['In-hospital death (Expired)']:,} 条，`13/14`（临终关怀去向）{discharge['Hospice disposition']:,} 条，另有 `19/20/21`（带临终关怀注记的死亡）{discharge['Other expired / hospice-coded death']:,} 条。`2/10/29`（急性医院转院）{discharge['Acute hospital transfer']:,} 条，长期护理与其他转衔另列。

{missing_rows}

出院去向、住院时长、既往医疗利用窗口、检验可用时点、药物调整、诊断写入时点及行政代理变量均须审查。编号、未来结局与拟排除的代理字段见逐字段资格矩阵。1999–2008 年的医疗实践具有年代局限。公开文件缺少可靠入院/出院时间、统一随访、医院标识和计划性再入院信息，无法作真实时间切分或医院级外部验证。

## 软件与交付验收

- Data Explorer 已接入真实审计。默认读聚合统计与字典，有限预览移除两个 ID 与结局。正式队列冻结、模型操作和风险输出保持锁定。
- 英语、简体中文和日语的首页在实际窄窗口通过测量。共 {len(browser['widths'])} 组语言/宽度检查、{len(browser['screenshots'])} 张截图，以及 13 幅 PNG/SVG 配对图。
- pytest **{tests['passed']} 通过、{tests['failures']} 失败、{tests['skipped']} 跳过**，行覆盖率 {coverage_percent}%。源文件交付前重验一致。正式训练、超参搜索、概率校准、SHAP 与性能评价均未执行；正式分区及队列未冻结。Phase 0 的合成技术验证不作为真实研究证据。
- 已查看全库总体再入院分布，后续内部测试集仍应独立于建模及模型选择。Phase 1 没有用全库做按结局分组的表格、筛选或假设检验。

## Phase 2 待研究负责人决定

1. 确认预测时点及目标人群。主草案先采用可明确为成年组的 ≥20 岁记录，明确 10–19 岁边界处理。
2. 确认死亡、临终关怀、急性转院、未知出院去向及其他特殊去向的处理，是否保留长期护理及复合就医路径。研究主场景与敏感性方案均候选。
3. 决定诊断术语版本、短码复核策略、多个住院是否全部保留，以及少数患者身份属性不一致的处理。
4. 认可 `<30` 的可操作结局，接受第 30 天不可重分、外院漏记、随访与计划性不明的局限。患者分组、特征资格与最终统计细节须在批准后才冻结。

Phase 1 已结束。等候研究负责人确认 Phase 2 的临床决策及执行授权。

[来源](phase01/01_DATA_SOURCE_REPORT.md) · [患者审计](phase01/03_PATIENT_LEVEL_AUDIT.md) · [数据字典](phase01/DATA_DICTIONARY.csv) · [结局](phase01/07_OUTCOME_AUDIT.md) · [编码](phase01/08_ICD_AND_MAPPING_REPORT.md) · [泄漏](phase01/10_DATA_LEAKAGE_AUDIT.md) · [队列草案](phase01/11_COHORT_CRITERIA_DRAFT.md) · [测试](phase01/13_TEST_REPORT.md) · [工作台](phase01/14_UI_UPGRADE_REPORT.md) · [验收 JSON](phase01/acceptance.json)
"""
    (OUTPUTS / "PHASE01_REPORT.md").write_text(report, encoding="utf-8")
    write_json(output / "acceptance.json", {
        "phase": 1, "status": "complete", "phase_2_authorized": False,
        "git_commit": head, "phase_0_commit": baseline["git_commit"],
        "git_remote_configured": False, "previous_imaging_project_git_unchanged": unchanged,
        "official_downloaded": True, "full_source_outcome_distribution_reviewed": True,
        "audit_summary_sha256": sha256(output / "AUDIT_SUMMARY.json"),
        "raw_read_only_files": all(not (RAW / name).stat().st_mode & 0o222 for name in manifest["files"]),
        "raw_files_unchanged": True, "files": manifest["files"],
        "encounters": summary["records"], "unique_patients": patient["unique_patients"],
        "repeat_patients": patient["repeat_patients"], "repeat_patient_fraction": patient["repeat_patient_fraction"],
        "max_encounters": patient["max_encounters"], "fields": summary["fields"],
        "official_features": summary["official_features"], "outcome": outcome,
        "tests": tests | {"line_coverage_percentage": coverage_percent},
        "figures_each_format": len(figures), "ui": browser,
        "formal_cohort_frozen": False, "formal_split_frozen": False, "formal_training_executed": False,
        "formal_test_executed": False, "formal_model_evaluation_executed": False,
        "derived_formal_data_dirs_empty": formal_dirs_empty,
    })
    print(f"Phase 1 reconciled with {head}: {tests['passed']} tests, {len(figures)} figures, "
          f"{len(browser['screenshots'])} screenshots")


if __name__ == "__main__":
    main()
