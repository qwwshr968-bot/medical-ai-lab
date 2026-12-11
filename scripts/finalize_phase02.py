"""Recheck frozen cohort and historical evidence, then generate Phase 2 acceptance."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    from medical_ai_lab.cohort import COHORT_PARENT, PHASE02, load_config, verify_cohort
    from medical_ai_lab.cohort_figures import DISPLAY
    from medical_ai_lab.cohort_reports import write
    from medical_ai_lab.core import OUTPUTS, ROOT, write_json
    from medical_ai_lab.uci_reports import md_table
    from medical_ai_lab.uci_source import sha256, verify

    output = PHASE02
    snapshot = output / "phase01_snapshot"

    def read(path):
        return json.loads(path.read_text(encoding="utf-8-sig"))

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    def text(*args):
        return git(*args).decode("utf-8").strip()

    phase1_head = (snapshot / "git-head.txt").read_text(encoding="ascii").strip()
    head = text("rev-parse", "HEAD")
    if text("status", "--porcelain") or text("remote") or text("ls-files", "--", "data", "outputs"):
        raise ValueError("Repository not clean, remote-free and free of patient-level files")
    previous = read(snapshot / "prior-project.json")
    after = read(output / "prior-project-after.json")
    if previous != after:
        raise ValueError("The previous imaging repository snapshot changed")
    for record in read(snapshot / "files.json"):
        path = Path(record["path"])
        # Two tracked files were intentionally revised. Compare their original blobs from Phase 1.
        if path.as_posix() in ("docs/RESEARCH_PROTOCOL_DRAFT.md", "configs/project.yaml"):
            import hashlib

            actual = hashlib.sha256(git("show", f"{phase1_head}:{path.as_posix()}")).hexdigest()
        else:
            actual = sha256(ROOT / path)
        if actual != record["sha256"]:
            raise ValueError(f"Phase 1 historical snapshot differs: {path}")
    phase1 = read(OUTPUTS / "phase01" / "acceptance.json")
    raw = verify()
    config = load_config()
    folder = COHORT_PARENT / config["version"]
    manifest = verify_cohort(folder, require_frozen=True)
    summary = read(output / "COHORT_SUMMARY.json")
    if manifest != summary["manifest"] or raw["files"] != manifest["raw_files"] or raw["files"] != phase1["files"]:
        raise ValueError("Phase 2 provenance does not reconcile with Phase 1")
    if manifest["git_source_version"] != head:
        raise ValueError("Frozen cohort source revision differs from checked-out source revision")
    tests = read(output / "test_evidence" / "pytest-summary.json")
    test_log = (output / "test_evidence" / "pytest.log").read_text(encoding="utf-8")
    coverage = re.search(r"^TOTAL\s+\d+\s+\d+\s+(\d+)%", test_log, flags=re.MULTILINE)
    if not coverage or tests["exit_code"] or tests["skipped"]:
        raise ValueError("Incomplete final test evidence")
    browser = read(output / "UI_PREVIEW" / "browser-check.json")
    images = [(output / "UI_PREVIEW" / name) for name in browser["screenshots"]]
    figures = list((output / "figures").glob("*.png"))
    if len(figures) != 13 or not all(figure.with_suffix(".svg").is_file() for figure in figures):
        raise ValueError("Missing phase figure pairs")
    for image_path in [*images, *figures]:
        with Image.open(image_path) as image:
            image.verify()
    lock_path = folder / "COHORT_LOCK.json"
    scope = f"Frozen {manifest['version']}"
    height_rows = md_table(("Locale", "Viewport px", "Columns", "Maximum lines"), (
        (row["language"], row["viewport"], row["columns"], row["largest_text_lines"])
        for row in browser["widths"]
    ))
    write(output, "11_UI_UPGRADE_REPORT", "现有平台升级与浏览器验证", scope, f"""
Research Overview 显示主队列状态、记录数、患者数、事件率及版本。Data Explorer 明确区分源库、冻结主队列、S1 候选和旧合成视图，真实病例预览只读且移除 ID 与结局。Cohort Builder 显示八项决策、官方映射、流程、独立排除数及两项哈希。Statistical Analysis 显示总体 Table 1、分布、缺失、患者利用与实验室状态。Preprocessing 展示更新资格表。Research Reports 提供报告、统计表和科研图，Experiment Management 读取冻结登记信息。训练、测试、临床模型输出和模型评价的正式操作继续锁定。

{len(images)} 张真实 Edge 截图；已验证阶段状态、表格导航、正式训练和修改入口保持禁用。首页文字未裁切。值、字段和研究报告保留原始临床语言。

{height_rows}

[真实截图](UI_PREVIEW/) · [浏览器证据](UI_PREVIEW/browser-check.json)
""")
    write(output, "12_TEST_REPORT", "自动化测试与数据治理验收", scope, rf"""
**{tests['passed']} 通过，{tests['failures']} 失败，{tests['errors']} 错误，{tests['skipped']} 跳过**。行覆盖率 {coverage[1]}%，耗时 {tests['wall_seconds']:.2f} 秒。保留既有 57 项测试。

```powershell
.\.venv\Scripts\python.exe scripts/run_tests.py
.\.venv\Scripts\python.exe -m pytest --cov=medical_ai_lab --cov-report=term-missing --junitxml=outputs/phase02/test_evidence/pytest.xml
.\.venv\Scripts\python.exe scripts/build_cohort.py --verify
.\.venv\Scripts\python.exe -m ruff check app.py src scripts tests
node scripts/capture_phase02.mjs
```

小型病例检验年龄边界、官方出院分类、未映射代码保护、逐记录重复住院、独立及互斥排除、S1、冻结与篡改、特殊缺失、ICD 字符及候选分组、总体统计与分母、预测字段禁止和分区及模型后端拒绝。真实数据验证校对全部原始字段与抽取结果、记录与患者总数、S1 与主队列的关系、二分类正负标签及冻结指纹。

[测试日志](test_evidence/pytest.log) · [结构化测试证据](test_evidence/pytest-summary.json)
""")
    flow = pd.read_csv(output / "COHORT_FLOW_COUNTS.csv")
    missing = pd.read_csv(output / "tables" / "missingness_comparison.csv")
    labs = pd.read_csv(output / "tables" / "lab_states.csv")
    p, o, s = summary["patients"], summary["outcome"], summary["source_outcome"]
    flow_md = md_table(("规则", "按顺序排除", "独立命中"), (
        (DISPLAY[row.step], f"{row.sequential_excluded_records:,}", f"{row.nonexclusive_excluded_records:,}")
        for row in flow.itertuples(index=False)
    ))
    age_md = md_table(("年龄区间", "源记录", "最终排除", "最终保留"), (
        (age, counts["source"], counts["excluded"], counts["retained"])
        for age, counts in summary["age_counts"].items()
    ))
    missing_md = md_table(("字段", "原库缺失 %", "队列缺失 %"), (
        (r.field, f"{r.source_missing_percentage:.2f}", f"{r.cohort_missing_percentage:.2f}")
        for r in missing[missing.focus].itertuples(index=False)
    ))
    lab_md = md_table(("字段", "未检测", "正常", "异常", "未解"), (
        (name, *[f"{int(value):,}" for value in group.records]) for name, group in labs.groupby("field", sort=False)
    ))
    report = f"""# Medical AI Lab · Phase 2 验收报告

Independent Research Project 002 · Baseline 001

## 核心结果

**{manifest['version']} 正式冻结。** 原始 {summary['source_records']:,} 条住院记录，唯一排除 {summary['unique_excluded_records']:,} 条，保留 **{summary['records']:,} 条记录与 {manifest['patients']:,} 名独立患者**。重复住院患者 {p['repeat_patients']:,} 人（{p['repeat_patient_fraction']:.2%}），贡献 {p['repeat_encounters']:,} 条记录，单患者最多 {p['max_encounters']} 次。{summary['patients_with_both']:,} 位同时具有合格与排除住院的患者仍保留全部合格记录。

八项批准决策均已实施。5、9、12、27、28 一度需确认，负责人追加批准主队列和 S1 均排除。30 号尚无观察记录，仍标记为待审。无影响当前冻结的待定出院记录。

{flow_md}

{age_md}

早期标签由原始 **{s['positive']:,} / {summary['source_records']:,}（{s['positive_fraction_full_source']:.4%}）** 变化为主队列 **{o['positive']:,} / {summary['records']:,}（{o['positive_fraction_full_source']:.4%}）**。合法阴性共 {o['negative']:,} 条，其中 `>30` {o['counts']['>30']:,}、`NO` {o['counts']['NO']:,}。已完成仅含总体统计的 Table 1。

{missing_md}

{lab_md}

ICD-9-CM 按官方历史版本说明和论文范围做候选分组，原始字符串保留。{summary['icd_unresolved_slots']:,} 个诊断位置存在不规范形态，逐码历史语义尚未确认。CMS/CDC 二进制词表下载失败，未将此轮技术验证扩大为临床逐码验证。S1 成员资格已保存。官方释义没有观察到明确普通 Unknown 或 Not Available，故 S1 未增加记录或患者，成员与主队列相同。

## 冻结、测试与数据保护

- 主队列 Parquet SHA-256 · `{manifest['cohort_sha256']}`
- 队列配置 SHA-256 · `{manifest['config_sha256']}`
- 原始映射 SHA-256 · `{manifest['mapping_sha256']}`
- 队列锁 SHA-256 · `{sha256(lock_path)}`
- 本地 Git 提交 · `{head}`，当期工作树干净。无远程，患者级文件均未进入 Git。
- 官方原始归档、CSV、映射文件与 Phase 1 指纹一致，Phase 1 历史交付证据和前一影像项目 HEAD/工作树经核对一致。
- 首次原子发布遇到 Windows 临时文件句柄访问冲突，发布未完成。加入有界重试并核实目标为空后重跑。
- **{tests['passed']} 项通过、{tests['failures']} 失败、{tests['skipped']} 跳过，覆盖率 {coverage[1]}%**。有 13 幅配对 PNG/SVG、{len(images)} 张截图。现有平台已接入冻结队列、S1、流程、总体统计、特征资格和登记哈希。
- 正式患者级分区、预处理拟合、特征筛选、真实数据模型训练与性能评价保持未执行。

## Phase 3 待确认

确认患者级分区比例、事件平衡、主队列/S1 统一映射、封存与解封权限。审批最终特征清单、出院时可用性、ICD 词表与未解码处理、缺失策略和交叉验证。模型选择与超参数、主要指标、校准、风险和 DCA 阈值、患者级 Bootstrap 与公平性方案继续待批准。研究协议 v0.2 已标记批准部分及待决部分。

Phase 2 已完成，等待研究负责人审阅及下一阶段授权。

[队列决策](phase02/01_COHORT_DECISION_RECORD.md) · [构建报告](phase02/03_COHORT_CONSTRUCTION_REPORT.md) · [Table 1](phase02/TABLE_1_OVERALL.md) · [化验与缺失](phase02/06_MISSINGNESS_REPORT.md) · [ICD](phase02/07_ICD_MAPPING_VALIDATION_REPORT.md) · [S1](phase02/09_SENSITIVITY_COHORT_PLAN.md) · [验收 JSON](phase02/acceptance.json)
"""
    (OUTPUTS / "PHASE02_REPORT.md").write_text(report, encoding="utf-8")
    write_json(output / "acceptance.json", {
        "phase": 2, "complete": True, "phase_3_authorized": False, "git_commit": head,
        "previous_imaging_project_git_unchanged": True, "phase1_artifacts_unchanged": True,
        "raw_files_unchanged": True, "raw_files": raw["files"], "manifest": manifest,
        "cohort_lock_file_sha256": sha256(lock_path), "records": summary["records"], "patients": p,
        "excluded_records": summary["unique_excluded_records"], "outcome": o,
        "review_codes_otherwise_eligible": summary["review_codes_otherwise_eligible"],
        "s1_added_records": summary["s1_additional_records"], "s1_added_patients": summary["s1_additional_patients"],
        "icd_unresolved_slots": summary["icd_unresolved_slots"], "ui": browser, "figures_per_format": len(figures),
        "tests": tests | {"line_coverage_percentage": int(coverage[1])},
        "frozen": True, "formal_split_executed": False, "formal_preprocessing_fitted": False,
        "formal_training_executed": False, "formal_evaluation_executed": False,
    })
    print(f"Phase 2 verified: {manifest['records']:,} encounters, {tests['passed']} tests, "
          f"{len(figures)} figures, {len(images)} screenshots")


if __name__ == "__main__":
    main()
