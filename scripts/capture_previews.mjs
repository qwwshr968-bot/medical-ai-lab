// Exercise the live app and capture its actual UI via a temporary Edge session.
import { spawn } from "node:child_process";
import { once } from "node:events";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { setTimeout as delay } from "node:timers/promises";

const root = fileURLToPath(new URL("../", import.meta.url));
const evidence = join(root, "outputs", "phase00", "UI_PREVIEW");
const registry = join(root, "outputs", "phase00", "synthetic_smoke");
const edge = process.env.MEDICAL_LAB_EDGE ??
  join(process.env["ProgramFiles(x86)"] ?? "C:/Program Files (x86)",
       "Microsoft", "Edge", "Application", "msedge.exe");
if (!existsSync(edge)) throw Error("Set MEDICAL_LAB_EDGE to an installed Chromium browser.");
await mkdir(evidence, { recursive: true });
const profile = await mkdtemp(join(tmpdir(), "medical-ai-lab-edge-"));
const browser = spawn(edge, [
  "--headless=new", "--disable-background-networking", "--disable-sync", "--no-first-run",
  "--remote-debugging-port=0", `--user-data-dir=${profile}`, "about:blank",
], { windowsHide: true, stdio: "ignore" });
const exited = once(browser, "exit");
const origin = "http://127.0.0.1:8502";
const screens = [];
let socket;
let id = 0;
const pending = new Map();

async function waitFor(check, label, timeout = 20000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    if (await check()) return;
    await delay(180);
  }
  throw Error(`Timed out waiting for ${label}`);
}

function cdp(method, params = {}) {
  return new Promise((resolve, reject) => {
    const messageId = ++id;
    const timer = setTimeout(() => {
      pending.delete(messageId);
      reject(Error(`CDP timed out: ${method}`));
    }, 12000);
    pending.set(messageId, { resolve, reject, timer });
    socket.send(JSON.stringify({ id: messageId, method, params }));
  });
}

async function evaluate(expression) {
  const response = await cdp("Runtime.evaluate", { expression, returnByValue: true });
  if (response.exceptionDetails) throw Error(response.exceptionDetails.exception?.description ?? response.exceptionDetails.text);
  return response.result.value;
}

async function title(expected) {
  await waitFor(() => evaluate(`document.querySelector('main h1, [data-testid="stMain"] h1')?.textContent.trim().startsWith(${JSON.stringify(expected)})`), expected);
}

async function page(name, expected = name) {
  await waitFor(() => evaluate(`Array.from(document.querySelectorAll('[data-testid="stSidebar"] label')).some(el => {
    if (el.innerText.trim() !== ${JSON.stringify(name)}) return false;
    el.click(); return true;
  })`), name);
  await title(expected);
}

async function screenshot(filename) {
  await waitFor(() => evaluate(`document.querySelector('[data-testid="stApp"]')
    ?.getAttribute("data-test-script-state") === "notRunning"`),
    "Streamlit to finish rendering " + filename);
  await waitFor(() => evaluate(`Array.from(document.querySelectorAll("[data-testid=stMain] img"))
    .filter(img => img.getClientRects().length > 0).every(img => img.complete && img.naturalWidth > 0)`),
    "images to load " + filename);
  await delay(460);
  const alerts = await evaluate(`Array.from(document.querySelectorAll('[data-testid="stException"]')).map(node => node.innerText)`);
  if (alerts.length) throw Error(alerts.join("\n"));
  const shot = await cdp("Page.captureScreenshot", { format: "png", fromSurface: true });
  await writeFile(join(evidence, filename), Buffer.from(shot.data, "base64"));
  screens.push(filename);
  console.log(filename);
}

async function locale(option) {
  await evaluate(`document.querySelector('[data-testid="stSidebar"] [data-baseweb="select"] input').click()`);
  await waitFor(() => evaluate(`Array.from(document.querySelectorAll('[role="option"]')).some(node => {
    if (node.innerText.trim() !== ${JSON.stringify(option)}) return false;
    node.click(); return true;
  })`), option);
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
  }, "Edge debug socket");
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
  await cdp("Emulation.setDeviceMetricsOverride", {
    width: 1440, height: 1100, deviceScaleFactor: 1, mobile: false,
  });
  await cdp("Emulation.setEmulatedMedia", { features: [{name: "prefers-color-scheme", value: "light"}] });
  await cdp("Page.navigate", { url: origin });
  await title("Medical AI Lab");
  await screenshot("01-research-overview.png");

  await page("Model Training");
  const before = new Set(await readdir(registry));
  await waitFor(() => evaluate(`/SHA-256 · [0-9a-f]{64}/.test(document.body.innerText)`),
                "displayed configuration digest");
  const approvedSha256 = await evaluate(`document.body.innerText.match(/SHA-256 · ([0-9a-f]{64})/)[1]`);
  await waitFor(() => evaluate(`(() => {
    const checkbox = document.querySelector('[data-testid="stCheckbox"] input[type="checkbox"]');
    if (!checkbox) return false;
    checkbox.click();
    return true;
  })()`), "synthetic authorization checkbox");
  const clicked = await evaluate(`Array.from(document.querySelectorAll('button')).some(el => {
    if (el.textContent.trim() !== "Run Synthetic Smoke Test" || el.disabled) return false;
    el.click(); return true;
  })`);
  if (!clicked) {
    await waitFor(() => evaluate(`Array.from(document.querySelectorAll('button')).some(el => {
      if (el.textContent.trim() !== "Run Synthetic Smoke Test" || el.disabled) return false;
      el.click(); return true;
    })`), "enabled synthetic run");
  }
  let result;
  await waitFor(async () => {
    const dirs = (await readdir(registry)).filter(name => /^[0-9a-f]{32}$/.test(name) && !before.has(name));
    for (const name of dirs) {
      try {
        result = JSON.parse(await readFile(join(registry, name, "result.json"), "utf8"));
        return Boolean(result.models.forest?.shap && result.models.xgboost);
      } catch (error) {
        if (error.code !== "ENOENT" && !(error instanceof SyntaxError)) throw error;
      }
    }
    return false;
  }, "independent worker result", 45000);
  if (approvedSha256 !== result.config_sha256) throw Error("Worker and UI configuration digests differ");
  await evaluate(`Array.from(document.querySelectorAll('button')).find(el => el.textContent.trim() === "Refresh run status")?.click()`);
  await waitFor(() => evaluate(`document.querySelector('[data-testid="stMain"]').innerText.includes(${JSON.stringify(result.run_id)})`), "worker run ID in UI");
  await screenshot("06-model-training.png");

  for (const [label, filename] of [
    ["Data Explorer", "02-data-explorer.png"], ["Cohort Builder", "03-cohort-builder.png"],
    ["Statistical Analysis", "04-statistical-analysis.png"], ["Preprocessing", "05-preprocessing.png"],
    ["Model Evaluation", "07-model-evaluation.png"], ["Explainable AI", "08-explainable-ai.png"],
    ["Fairness & Subgroup Analysis", "09-fairness-subgroups.png"],
    ["Risk Assessment", "10-risk-assessment.png"], ["Experiment Management", "11-experiments.png"],
    ["Research Reports", "12-research-reports.png"],
    ["Settings & System Diagnostics", "13-settings.png"],
  ]) {
    await page(label);
    await screenshot(filename);
  }
  await locale("简体中文");
  await title("设置与系统诊断");
  await page("研究概览", "Medical AI Lab");
  await screenshot("14-overview-zh.png");
  await locale("日本語");
  await page("データ探索");
  await screenshot("15-data-explorer-ja.png");
  await cdp("Emulation.setEmulatedMedia", { features: [{name: "prefers-color-scheme", value: "dark"}] });
  await cdp("Page.reload");
  await title("Medical AI Lab");
  const background = await evaluate(`getComputedStyle(document.querySelector('[data-testid="stApp"]')).backgroundColor`);
  await screenshot("16-overview-dark.png");
  const summary = { origin, screens, worker_run_id: result.run_id, worker_config_sha256: result.config_sha256,
    browser: await evaluate("navigator.userAgent"), dark_background: background };
  await writeFile(join(evidence, "browser-check.json"), JSON.stringify(summary, null, 2));
} finally {
  if (socket?.readyState === WebSocket.OPEN) await cdp("Browser.close").catch(() => {});
  if (browser.exitCode === null) browser.kill();
  await Promise.race([exited.catch(() => {}), delay(3000)]);
  await rm(profile, { recursive: true, force: true, maxRetries: 4, retryDelay: 250 }).catch(console.warn);
}
