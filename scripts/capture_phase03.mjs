// Live browser checks of the research workbench. No modeling actions.
import { spawn } from "node:child_process";
import { once } from "node:events";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { setTimeout as delay } from "node:timers/promises";

const root = fileURLToPath(new URL("../", import.meta.url));
const phase08 = process.argv.includes("--phase08");
const phase07c = process.argv.includes("--phase07c");
const phase07b = process.argv.includes("--phase07b");
const phase06 = process.argv.includes("--phase06");
const phase05 = process.argv.includes("--phase05");
const phase04 = process.argv.includes("--phase04");
const phase = phase08 ? "phase08" : phase07c ? "phase07c" : phase07b ? "phase07b" : phase06 ? "phase06" : phase05 ? "phase05" : phase04 ? "phase04" : "phase03";
const output = join(root, "outputs", phase, "UI_PREVIEW");
const edge = process.env.MEDICAL_LAB_EDGE ?? join(
  process.env["ProgramFiles(x86)"] ?? "C:/Program Files (x86)",
  "Microsoft", "Edge", "Application", "msedge.exe");
if (!existsSync(edge)) throw Error("Set MEDICAL_LAB_EDGE to an installed Chromium browser.");
await mkdir(output, { recursive: true });
const profile = await mkdtemp(join(tmpdir(), `medical-ai-lab-${phase}-edge-`));
const browser = spawn(edge, [
  "--headless=new", "--disable-background-networking", "--disable-sync", "--no-first-run",
  "--remote-debugging-port=0", `--user-data-dir=${profile}`, "about:blank",
], { windowsHide: true, stdio: "ignore" });
const exited = once(browser, "exit");
let socket;
let sequence = 0;
const pending = new Map();
const evidence = { origin: "http://127.0.0.1:8502", widths: [], pages: [], screenshots: [] };

async function waitFor(callback, description, timeout = 30000) {
  const until = Date.now() + timeout;
  while (Date.now() < until) {
    if (await callback()) return;
    await delay(180);
  }
  throw Error(`Timed out: ${description}`);
}

function cdp(method, params = {}) {
  return new Promise((resolve, reject) => {
    const id = ++sequence;
    const timer = setTimeout(() => { pending.delete(id); reject(Error(method)); }, 15000);
    pending.set(id, { resolve, reject, timer });
    socket.send(JSON.stringify({ id, method, params }));
  });
}

async function js(expression) {
  const value = await cdp("Runtime.evaluate", { expression, returnByValue: true });
  if (value.exceptionDetails) throw Error(value.exceptionDetails.exception?.description ?? expression);
  return value.result.value;
}

async function ready() {
  await waitFor(() => js(`document.querySelector('[data-testid="stApp"]')
    ?.dataset.testScriptState === 'notRunning'`), "Streamlit script completion");
  const errors = await js(`Array.from(document.querySelectorAll('[data-testid="stException"]'))
    .map(node => node.innerText)`);
  if (errors.length) throw Error(errors.join("\n"));
  await delay(280);
}

async function resize(width, height = 1000) {
  await cdp("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
}

async function clickLabel(label, selector = '[data-testid="stSidebar"] label') {
  await waitFor(() => js(`Array.from(document.querySelectorAll(${JSON.stringify(selector)})).some(node => {
    if (node.innerText.trim() !== ${JSON.stringify(label)}) return false;
    node.click(); return true;
  })`), label);
}

async function page(label) {
  await clickLabel(label);
  await waitFor(() => js(`document.querySelector('[data-testid="stMain"] h1')
    ?.textContent.trim().startsWith(${JSON.stringify(label)})`), label + " heading");
  await ready();
  evidence.pages.push(label);
}

async function locale(name, navigationLabel) {
  await js(`document.querySelector('[data-testid="stSidebar"] [data-baseweb="select"] input').click()`);
  await clickLabel(name, '[role="option"]');
  await waitFor(() => js(`Array.from(document.querySelectorAll('[data-testid="stSidebar"] label'))
    .some(el => el.innerText.trim() === ${JSON.stringify(navigationLabel)})`), name + " navigation");
  await ready();
}

async function screenshot(name) {
  await ready();
  const shot = await cdp("Page.captureScreenshot", { format: "png", fromSurface: true });
  await writeFile(join(output, name), Buffer.from(shot.data, "base64"));
  evidence.screenshots.push(name);
  console.log(name);
}

async function closeMobileSidebar() {
  const isClosed = () => js(`document.querySelector('[data-testid="stSidebar"]')?.getAttribute('aria-expanded') === 'false'`);
  await delay(350);
  if (await isClosed()) return;
  await waitFor(() => js(`(() => {
    const button = document.querySelector('[data-testid="stSidebarCollapseButton"] button');
    if (!button || button.getBoundingClientRect().width === 0) return false;
    button.click();
    return true;
  })()`), "mobile sidebar collapse button");
  await waitFor(isClosed, "collapsed mobile sidebar");
  await delay(350);
}

async function measure(language, width) {
  await resize(width);
  if (width < 800) await closeMobileSidebar();
  await waitFor(() => js(`document.querySelectorAll('.audit-card').length === 12`), "twelve research cards");
  const geometry = await js(`(() => {
    const grid = document.querySelector('.audit-card-grid');
    const cards = [...grid.querySelectorAll('.audit-card')];
    const text = cards.flatMap(card => [...card.children]);
    return {
      viewport: innerWidth, grid_width: Math.round(grid.getBoundingClientRect().width),
      columns: getComputedStyle(grid).gridTemplateColumns.split(' ').length,
      clipped_text: text.filter(node => node.scrollWidth > node.clientWidth + 1)
                        .map(node => node.textContent),
      largest_text_lines: Math.max(...text.map(node =>
        Math.round(node.getBoundingClientRect().height / parseFloat(getComputedStyle(node).lineHeight)))),
    };
  })()`);
  if (geometry.clipped_text.length || geometry.largest_text_lines > 2 || (width < 480 && geometry.columns > 2)) {
    throw Error("Audit cards overflow: " + JSON.stringify(geometry));
  }
  evidence.widths.push({ language, ...geometry });
}

async function bodyContains(label) {
  await waitFor(() => js(`document.querySelector('[data-testid="stMain"]')?.innerText
    .includes(${JSON.stringify(label)})`), label);
}

async function captureBaselines() {
  const completedCount = phase05 ? "242/242" : "42/42";
  await bodyContains(completedCount);
  await bodyContains(phase05 ? "XGBoost device" : "Selected C");
  evidence.pages.push("Research Overview");
  await screenshot("01-overview-1440.png");
  await measure("en", 390);
  await screenshot("02-overview-mobile.png");
  await resize(1440, 1120);
  await cdp("Page.reload");
  await bodyContains(completedCount);
  await ready();
  evidence.completed_after_reload = true;
  for (const [title, filename, expected] of [
    ["Data Explorer", "03-data-explorer.png", "Frozen primary cohort"],
    ["Cohort Builder", "04-cohort-builder.png", "cohort_v1"],
    ["Statistical Analysis", "05-statistical-analysis.png", "Overall cohort"],
    ["Preprocessing", "06-preprocessing.png", "Locked feature policy"],
    ["Model Training", "07-authorized-training.png", phase05 ? "Authorized ensemble training" : "Random Forest and XGBoost · locked"],
    ["Model Evaluation", "08-model-evaluation.png", "Development Validation Results — Not Independent Test Results"],
    ["Explainable AI", phase05 ? "09-internal-importance.png" : "09-lr-coefficients.png",
      phase05 ? "Internal tree importance preview" : "Descriptive L2 Logistic Regression coefficients"],
    ["Fairness & Subgroup Analysis", "10-fairness.png", "SYNTHETIC DATA"],
    ["Risk Assessment", "11-risk-locked.png", "Patient prediction locked"],
    ["Experiment Management", "12-experiment-registry.png", phase05 ? "242/242" : "Completed checkpoint fingerprints verified"],
    ["Research Reports", "13-research-reports.png", phase05 ? "Phase 5 figures" : "Phase 4 figures"],
    ["Settings & System Diagnostics", "14-settings.png", "System Diagnostics"],
  ]) {
    await page(title);
    await bodyContains(expected);
    if (title === "Research Reports" && process.argv.includes("--final-report")) {
      await bodyContains(phase05 ? "Medical AI Lab · Baseline 001 · Phase 5" : "Medical AI Lab · Baseline 001 · Phase 4");
    }
    await screenshot(filename);
    if (title === "Model Evaluation") {
      const tabs = [['Precision–recall curve', 'pr'], ['Calibration curve', 'calibration']];
      tabs.push(...(phase05 ? [['Compute cost','cost']] : [['Confusion matrix', 'threshold'], ['C search', 'search']]));
      for (const [tab, slug] of tabs) {
        await clickLabel(tab, '[data-testid="stMain"] button[role="tab"]');
        await js(`Array.from(document.querySelectorAll('[data-testid="stMain"] button[role="tab"]'))
          .find(node => node.innerText.trim() === ${JSON.stringify(tab)})?.scrollIntoView({block: "center"})`);
        await screenshot(`08-evaluation-${slug}.png`);
      }
    }
    if (title === "Risk Assessment" || title === "Model Training" || title === "Experiment Management") {
      const labels = title === "Risk Assessment" ? ["Generate patient risk"] : title === "Model Training" ?
        (phase05 ? ["Start locked ensemble plan", "Formal calibration locked", "Formal held-out test"] :
          ["Start locked baseline plan", "Random Forest and XGBoost · locked", "Formal held-out test"]) :
        ["Pause", "Cancel", "Resume"];
      const locked = await js(`Array.from(document.querySelectorAll('[data-testid="stMain"] button'))
        .filter(node => ${JSON.stringify(labels)}.includes(node.textContent.trim())).map(node => node.disabled)`);
      if (locked.length < labels.length || !locked.every(Boolean)) throw Error(title + " lock state");
    }
  }
}

async function captureCalibration() {
  await bodyContains("Train OOF calibrators");
  evidence.pages.push("Research Overview");
  await screenshot("01-overview-desktop.png");
  await measure("en", 390);
  await screenshot("02-overview-mobile.png");
  await resize(1440, 1160);
  await cdp("Page.reload");
  await bodyContains("Train OOF calibrators");
  await ready();
  evidence.completed_after_reload = true;
  await page("Model Evaluation");
  await bodyContains("Calibration and decision analysis");
  await bodyContains("Probability calibration");
  await screenshot("03-probability-calibration.png");
  for (const [label, expected, file] of [
    ["Decision curve analysis", "Thresholds are exploratory", "04-decision-curves.png"],
    ["0.50 technical reference", "0.50 is a technical reference", "05-technical-threshold.png"],
  ]) {
    await clickLabel(label, '[data-testid="stMain"] button[role="tab"]');
    await bodyContains(expected);
    await screenshot(file);
  }
  await page("Research Reports");
  await bodyContains("Optimization candidates");
  if (process.argv.includes("--final-report")) {
    await bodyContains("Medical AI Lab · Baseline 001 · Phase 6");
  }
  await screenshot("06-research-reports.png");
  await js(`Array.from(document.querySelectorAll('[data-testid="stMain"] h3')).find(el =>
      el.textContent.trim() === "Optimization candidates")?.scrollIntoView({block:"start"})`);
  await screenshot("07-optimization-proposals.png");
  await page("Model Training");
  await bodyContains("Further optimization locked");
  await screenshot("08-optimization-locked.png");
  await page("Risk Assessment");
  await bodyContains("Patient prediction locked");
  await screenshot("09-patient-risk-locked.png");
  for (const label of ["Data Explorer","Cohort Builder","Statistical Analysis","Preprocessing",
    "Explainable AI","Fairness & Subgroup Analysis","Experiment Management","Settings & System Diagnostics"]) {
    await page(label);
  }
}

async function captureNestedOptimization() {
  await bodyContains("340/340");
  evidence.pages.push("Research Overview");
  await screenshot("01-overview-desktop.png");
  await measure("en", 390);
  await screenshot("02-overview-mobile.png");
  await resize(1440, 1160);
  await cdp("Page.reload");
  await bodyContains("340/340");
  await ready();
  evidence.completed_after_reload = true;
  await page("Phase 7B Experiments");
  await bodyContains("Inner fits");
  await bodyContains("Outer fits");
  await screenshot("03-nested-experiment.png");
  const boundControls = await js(`Array.from(document.querySelectorAll('[data-testid="stMain"] button'))
     .filter(el => ["Start locked nested plan","Pause","Cancel","Resume"].includes(el.textContent.trim()))
     .map(el => el.disabled)`);
  if (boundControls.length !== 4 || !boundControls.every(Boolean)) throw Error("Completed run controls should be disabled");
  await js(`Array.from(document.querySelectorAll('[data-testid="stMain"] button[role="tab"]')).find(el =>
     el.textContent.trim() === "A_XGB")?.scrollIntoView({block:"center"})`);
  await screenshot("04-xgb-candidates.png");
  await page("Nested Model Comparison");
  await bodyContains("Not Independent Test Results");
  await screenshot("05-historical-validation.png");
  await clickLabel("Nested Development CV Results", '[data-testid="stMain"] button[role="tab"]');
  await bodyContains("Nested Development CV Results");
  await screenshot("06-nested-development-cv.png");
  await page("Research Reports");
  await bodyContains("Phase 7B figures");
  if (process.argv.includes("--final-report")) await bodyContains("Medical AI Lab · Baseline 001 · Phase 7B");
  await screenshot("07-research-reports.png");
  await page("Risk Assessment");
  await bodyContains("Patient prediction locked");
  await screenshot("08-risk-lock.png");
}

async function captureClinicalEvidence() {
  await bodyContains("Development Research Analysis");
  await page("Statistical Analysis");
  await bodyContains("Outcome-stratified Table 2");
  await screenshot("01-outcome-table2.png");
  await clickLabel("Adjusted OR", '[data-testid="stMain"] button[role="tab"]');
  await bodyContains("patient-cluster robust");
  await screenshot("02-adjusted-odds-ratios.png");
  await page("Explainable AI");
  await bodyContains("probability reconstruction verified");
  await screenshot("03-shap-importance.png");
  await clickLabel("Individual waterfall", '[data-testid="stMain"] button[role="tab"]');
  await bodyContains("Prespecified research example");
  await screenshot("04-individual-waterfall.png");
  await page("Clinical Association");
  await bodyContains("Find a clinical variable");
  await screenshot("05-integrated-clinical-association.png");
  await page("Experiment Management");
  await bodyContains("167/167 completed");
  await screenshot("06-phase07c-checkpoints.png");
  await page("Research Reports");
  await bodyContains("Medical AI Lab · Baseline 001 · Phase 7C");
  await bodyContains("Phase 7C scientific figures");
  await screenshot("07-research-reports.png");
  await page("Risk Assessment");
  await bodyContains("Patient prediction locked");
  await screenshot("08-risk-lock.png");
  evidence.phase07c_verified = true;
}

async function captureHoldout() {
  await resize(1440, 1190);
  await bodyContains("Accessed in Phase 8");
  await screenshot("01-holdout-overview.png");
  await page("Final Holdout Evaluation");
  await bodyContains("Internal Holdout Evaluation");
  await bodyContains("Independent patients");
  await screenshot("02-final-performance.png");
  await clickLabel("Calibration", '[data-testid="stMain"] button[role="tab"]');
  await bodyContains("slope-one offset");
  await screenshot("03-final-calibration.png");
  await clickLabel("Decision and threshold analysis", '[data-testid="stMain"] button[role="tab"]');
  await bodyContains("Fixed classification threshold");
  await screenshot("04-final-decision-analysis.png");
  await page("Fairness & Subgroup Analysis");
  await bodyContains("Subgroup dimension");
  await bodyContains("Counts and event rates");
  await screenshot("05-fairness-coverage.png");
  await page("Experiment Management");
  await bodyContains("Phase 8 evaluation checkpoints");
  await screenshot("06-holdout-checkpoints.png");
  await page("Research Reports");
  await bodyContains("Medical AI Lab · Baseline 001 · Phase 8");
  await bodyContains("Phase 8 scientific figures");
  await screenshot("07-final-research-report.png");
  await page("Risk Assessment");
  await bodyContains("Patient prediction locked");
  await screenshot("08-clinical-use-locked.png");
  evidence.phase08_verified = true;
}

try {
  let port;
  await waitFor(async () => {
    try {
      port = (await readFile(join(profile, "DevToolsActivePort"), "utf8")).split(/\r?\n/)[0];
      return Boolean(port);
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
      return false;
    }
  }, "Edge DevTools port");
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  socket = new WebSocket(targets.find(target => target.type === "page").webSocketDebuggerUrl);
  socket.addEventListener("message", event => {
    const message = JSON.parse(event.data);
    const handler = pending.get(message.id);
    if (!handler) return;
    clearTimeout(handler.timer);
    pending.delete(message.id);
    if (message.error) handler.reject(Error(message.error.message));
    else handler.resolve(message.result);
  });
  await once(socket, "open");
  await cdp("Page.enable");
  await resize(1440);
  await cdp("Emulation.setEmulatedMedia", { features: [{name: "prefers-color-scheme", value: "light"}] });
  await cdp("Page.navigate", { url: evidence.origin });
  if (phase08) {
    await waitFor(() => js(`Boolean(document.querySelector('[data-testid="stMain"] h1'))`),
                  "Phase 8 workbench", 90000).catch(async (error) => {
      throw new Error(`${error.message}: ${await js("document.body.innerText.slice(0, 1000)")}`);
    });
  } else {
    await waitFor(() => js(`document.body.innerText.includes("90,374")`), "frozen primary cohort overview");
  }
  await ready();
  if (phase08) {
    await captureHoldout();
  } else if (phase07c) {
    await captureClinicalEvidence();
  } else if (phase07b) {
    await captureNestedOptimization();
  } else if (phase06) {
    await captureCalibration();
  } else if (phase04 || phase05) {
    await captureBaselines();
  } else {
  await measure("en", 1440);
  await screenshot("01-overview-en-1440.png");
  await measure("en", 1024);
  await screenshot("02-overview-en-1024.png");
  await measure("en", 768);
  await measure("en", 390);
  await screenshot("03-overview-en-390.png");
  await measure("en", 320);

  // A fresh navigation restores the default locale and expanded desktop sidebar.
  for (const [language, menu, nav] of [["zh", "简体中文", "研究概览"], ["ja", "日本語", "研究概要"]]) {
    await resize(1440);
    await cdp("Page.reload");
    await waitFor(() => js(`document.body.innerText.includes("90,374")`), "reloaded audit");
    await ready();
    await locale(menu, nav);
    await measure(language, 1440);
    await measure(language, 390);
    await screenshot(`04-overview-${language}-390.png`);
    await measure(language, 320);
  }

  await resize(1440);
  await cdp("Page.reload");
  await waitFor(() => js(`document.body.innerText.includes("90,374")`), "English audit");
  await ready();
  for (const [name, file] of [
    ["Data Explorer", "05-data-explorer.png"], ["Cohort Builder", "06-cohort-builder.png"],
    ["Statistical Analysis", "07-statistics.png"], ["Preprocessing", "08-preprocessing.png"],
    ["Research Reports", "09-reports.png"], ["Settings & System Diagnostics", "09-settings.png"], ["Experiment Management", "10-experiment-registry.png"],
    ["Model Training", "11-locked-training.png"], ["Model Evaluation", "12-locked-evaluation.png"],
    ["Explainable AI", "13-locked-explainability.png"], ["Risk Assessment", "14-risk-prototype.png"],
  ]) {
    await page(name);
    if (name === "Cohort Builder") {
      const checked = await js(`document.querySelector('[data-testid="stMain"]').innerText.includes("cohort_v1")`);
      const apply = await js(`Array.from(document.querySelectorAll('[data-testid="stMain"] button'))
        .find(node => node.textContent.trim() === "Apply formal eligibility criteria")?.disabled`);
      if (!checked || !apply) throw Error("Frozen cohort is missing or mutable from the UI");
    }
    if (name === "Statistical Analysis") {
      if (!(await js(`document.querySelector('[data-testid="stMain"]').innerText.includes("Overall cohort")`))) {
        throw Error("Overall Table 1 is absent");
      }
    }
    if (name === "Experiment Management") {
      await waitFor(() => js(`document.querySelector('[data-testid="stMain"]').innerText.includes("17/17")`),
                    "persisted completed synthetic run");
    }
    if (name === "Preprocessing") {
      if (!(await js(`document.querySelector('[data-testid="stMain"]').innerText.includes("Locked feature policy")`))) {
        throw Error("Locked feature policy is absent");
      }
    }
    if (name === "Model Training") {
      const disabled = await js(`Array.from(document.querySelectorAll('[data-testid="stMain"] button'))
        .filter(node => ["Formal training","Formal held-out test"].includes(node.textContent.trim()))
        .map(node => node.disabled)`);
      if (disabled.length !== 2 || !disabled.every(Boolean)) throw Error("Formal model actions are enabled");
    }
    await screenshot(file);
    if (name === "Cohort Builder") {
      await clickLabel("Cohort flow", '[data-testid="stMain"] button[role="tab"]');
      await screenshot("06-cohort-flow.png");
    }
    if (name === "Data Explorer") {
      await clickLabel("Frozen primary cohort", '[data-testid="stMain"] button[role="tab"]');
      await screenshot("05-frozen-primary.png");
      await clickLabel("Sensitivity cohort candidate (S1)", '[data-testid="stMain"] button[role="tab"]');
      await screenshot("05-sensitivity-s1.png");
    }
  }
  }
  evidence.browser = await js("navigator.userAgent");
  await writeFile(join(output, "browser-check.json"), JSON.stringify(evidence, null, 2));
} finally {
  if (socket?.readyState === WebSocket.OPEN) await cdp("Browser.close").catch(() => {});
  if (browser.exitCode === null) browser.kill();
  await Promise.race([exited.catch(() => {}), delay(3000)]);
  // The exact directory was created by this invocation below the OS temp directory.
  await rm(profile, { recursive: true, force: true, maxRetries: 4, retryDelay: 250 }).catch(console.warn);
}
