// Live browser checks of cohort views and responsive cards. No modeling actions.
import { spawn } from "node:child_process";
import { once } from "node:events";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { setTimeout as delay } from "node:timers/promises";

const root = fileURLToPath(new URL("../", import.meta.url));
const output = join(root, "outputs", "phase02", "UI_PREVIEW");
const edge = process.env.MEDICAL_LAB_EDGE ?? join(
  process.env["ProgramFiles(x86)"] ?? "C:/Program Files (x86)",
  "Microsoft", "Edge", "Application", "msedge.exe");
if (!existsSync(edge)) throw Error("Set MEDICAL_LAB_EDGE to an installed Chromium browser.");
await mkdir(output, { recursive: true });
const profile = await mkdtemp(join(tmpdir(), "medical-ai-lab-phase02-edge-"));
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
  await js(`document.querySelector('[data-testid="stSidebarCollapseButton"] button')?.click()`);
  await delay(450);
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
  await waitFor(() => js(`document.body.innerText.includes("90,374")`), "frozen primary cohort overview");
  await ready();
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
    ["Research Reports", "09-reports.png"], ["Experiment Management", "10-experiment-registry.png"],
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
  evidence.browser = await js("navigator.userAgent");
  await writeFile(join(output, "browser-check.json"), JSON.stringify(evidence, null, 2));
} finally {
  if (socket?.readyState === WebSocket.OPEN) await cdp("Browser.close").catch(() => {});
  if (browser.exitCode === null) browser.kill();
  await Promise.race([exited.catch(() => {}), delay(3000)]);
  // The exact directory was created by this invocation below the OS temp directory.
  await rm(profile, { recursive: true, force: true, maxRetries: 4, retryDelay: 250 }).catch(console.warn);
}
