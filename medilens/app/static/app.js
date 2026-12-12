"use strict";
// MediLens local UI. Talks only to the local server (the Content-Security-Policy enforces this).

const TOKEN = document.querySelector('meta[name="medilens-token"]').content;
const $ = (id) => document.getElementById(id);
const TABS = ["home", "ask", "reports", "more"];
const KIND_NAMES = { lab_report: "Lab report", prescription: "Prescription", xray: "Chest X-ray", letter: "Letter or report" };
const KIND_ICONS = { lab_report: "i-drop", prescription: "i-pill", xray: "i-xray", letter: "i-letter" };

const app = { status: null, signedIn: false, guest: false, name: "", reports: [], current: null, askDoc: null, lastTab: "home",
  uploadTarget: "page", explainedKey: null };
const GENERAL_SUGGESTIONS = ["What does a high LDL mean?", "What is HbA1c?", "What is metformin used for?"];

async function api(path, body) {
  const opts = { headers: { "X-MediLens-Token": TOKEN } };
  if (body !== undefined) {
    opts.method = "POST";
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const r = await fetch(path, opts);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || "Request failed");
  return data;
}

// ------------------------------------------------------------ small helpers
function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function inline(s) {
  return s
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[\s(])\*([^*]+)\*/g, "$1<em>$2</em>")
    .replace(/(^|[\s(])_([^_]+)_/g, "$1<em>$2</em>");
}
// Minimal, safe Markdown -> HTML (escape first, then format).
function md(text) {
  const lines = esc(text || "").split("\n");
  let html = "", depth = 0;
  const closeTo = (d) => { while (depth > d) { html += "</ul>"; depth--; } };
  for (const raw of lines) {
    const m = raw.match(/^(\s*)- (.*)$/);
    if (m) {
      const d = m[1].length >= 2 ? 2 : 1;
      while (depth < d) { html += "<ul>"; depth++; }
      closeTo(d);
      html += `<li>${inline(m[2])}</li>`;
      continue;
    }
    closeTo(0);
    if (/^###\s/.test(raw)) html += `<h3>${inline(raw.replace(/^###\s/, ""))}</h3>`;
    else if (/^---\s*$/.test(raw)) html += "<hr>";
    else if (raw.trim()) html += `<p>${inline(raw)}</p>`;
  }
  closeTo(0);
  return html;
}
const icon = (id, cls = "ico") => `<svg class="${cls}"><use href="#${id}"/></svg>`;
const when = (ts) => new Date(ts * 1000).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });

function readB64(file) {
  return new Promise((resolve, reject) => {
    const fr = new FileReader();
    fr.onload = () => resolve(String(fr.result).split(",")[1]);
    fr.onerror = reject;
    fr.readAsDataURL(file);
  });
}
function utf8B64(text) {
  const bytes = new TextEncoder().encode(text);
  let bin = "";
  bytes.forEach((b) => (bin += String.fromCharCode(b)));
  return btoa(bin);
}

// ------------------------------------------------------------------ routing
function route() {
  if (!app.signedIn && !app.guest) return;
  const h = location.hash.replace("#", "") || "home";
  const name = h === "report" && app.current ? "report" : TABS.includes(h) ? h : "home";
  for (const s of document.querySelectorAll(".screen")) s.classList.toggle("hidden", s.id !== name);
  if (TABS.includes(name)) app.lastTab = name;
  const active = name === "report" ? app.lastTab : name;
  for (const a of document.querySelectorAll(".tabbar a")) {
    const on = a.dataset.tab === active;
    a.classList.toggle("on", on);
    if (on) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
  $("fab").classList.toggle("hidden", name === "ask" || name === "report");
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);
function go(h) {
  if (location.hash === `#${h}`) route(); else location.hash = h;
}

// ------------------------------------------------------------------ sign in
let mode = "signin";
function setMode(m) {
  mode = m;
  const up = m === "signup";
  $("tabSignin").classList.toggle("on", !up);
  $("tabSignup").classList.toggle("on", up);
  $("tabSignin").setAttribute("aria-selected", String(!up));
  $("tabSignup").setAttribute("aria-selected", String(up));
  $("nameRow").classList.toggle("hidden", !up);
  $("pw2Row").classList.toggle("hidden", !up);
  $("pw").autocomplete = up ? "new-password" : "current-password";
  $("authBtn").textContent = up ? "Create account" : "Sign in";
  $("authHelp").textContent = up
    ? "Your National ID is never stored: it is kept only as a scrambled code. Choose a password of 8 or more characters. It cannot be recovered, so keep it safe."
    : "Your National ID is never stored: it is kept only as a scrambled code that unlocks your encrypted reports.";
  $("authErr").textContent = "";
}
$("tabSignin").onclick = () => setMode("signin");
$("tabSignup").onclick = () => setMode("signup");

$("authForm").onsubmit = async (e) => {
  e.preventDefault();
  const fail = (m) => { $("authErr").textContent = m; };
  $("authErr").textContent = "";
  const nic = $("nic").value.trim(), pw = $("pw").value;
  if (!nic) return fail("Enter your National ID.");
  if (pw.length < 8) return fail("The password must have at least 8 characters.");
  if (mode === "signup" && pw !== $("pw2").value) return fail("The two passwords do not match.");
  const btn = $("authBtn"), label = btn.textContent;
  btn.disabled = true; btn.textContent = "Please wait…";
  try {
    const r = await api(mode === "signup" ? "/api/signup" : "/api/signin", { nic, password: pw, name: $("name").value });
    for (const id of ["nic", "pw", "pw2", "name"]) $(id).value = "";
    app.status = await api("/api/status");
    await enterApp(true, r.name);
  } catch (err) {
    fail(err.message);
  } finally {
    btn.disabled = false; btn.textContent = label;
  }
};
$("guestBtn").onclick = () => enterApp(false, "");

function showSignin() {
  Object.assign(app, { signedIn: false, guest: false, name: "", reports: [], current: null, explainedKey: null });
  $("chat").innerHTML = "";
  clearContext();
  $("app").classList.add("hidden");
  $("signin").classList.remove("hidden");
  setMode(app.status && app.status.accounts_exist ? "signin" : "signup");
  history.replaceState(null, "", location.pathname);
}

async function enterApp(signedIn, name) {
  Object.assign(app, { signedIn, guest: !signedIn, name: name || "" });
  $("signin").classList.add("hidden");
  $("app").classList.remove("hidden");
  $("helloName").textContent = signedIn ? app.name || "Welcome" : "Guest";
  const initial = (signedIn ? app.name || "M" : "G").trim().charAt(0).toUpperCase();
  $("avatar").textContent = initial;
  $("switchAvatar").textContent = initial;
  $("menuName").textContent = app.name;
  for (const li of document.querySelectorAll(".menu .acct")) li.classList.toggle("hidden", !signedIn);
  $("menuImport").classList.toggle("hidden", !(signedIn && app.status && app.status.legacy_vault));
  $("signoutLabel").textContent = signedIn ? "Sign out" : "Sign in";
  $("saveRow").classList.toggle("hidden", !signedIn);
  $("save").checked = signedIn;
  await refreshReports();
  route();
}

async function signOut() {
  if (app.signedIn) await api("/api/signout", {});
  showSignin();
}
$("switchBtn").onclick = signOut;
$("reportsSignin").onclick = signOut;

// ------------------------------------------------------------------ reports
async function refreshReports() {
  app.reports = app.signedIn ? await api("/api/documents").catch(() => []) : [];
  renderReportList($("reportList"), app.reports);
  renderReportList($("recentList"), app.reports.slice(0, 3));
  $("recentBox").classList.toggle("hidden", !app.reports.length);
  $("reportsEmpty").classList.toggle("hidden", !app.signedIn || app.reports.length > 0);
  $("reportsGuest").classList.toggle("hidden", app.signedIn);
  $("uploadHeadline").textContent = app.reports.length
    ? "Upload another report to understand it"
    : "Upload your first medical report to understand it";
}

function renderReportList(ul, docs) {
  ul.innerHTML = "";
  for (const d of docs) {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.type = "button";
    b.className = "report-item";
    b.innerHTML = `<span class="kind-ico">${icon(KIND_ICONS[d.kind] || "i-letter")}</span>`
      + `<span class="ri-text"><span class="ri-name"></span><span class="ri-meta"></span></span>${icon("i-right", "ico sm")}`;
    b.querySelector(".ri-name").textContent = d.name;
    b.querySelector(".ri-meta").textContent = `${KIND_NAMES[d.kind] || "Document"} · ${when(d.created)}`;
    b.onclick = () => openReport(d.id);
    li.append(b);
    ul.append(li);
  }
}

async function openReport(id) {
  try {
    const r = await api(`/api/documents/${id}`);
    if (!r.analysis) return alert("This report has no stored explanation.");
    showResult(r.analysis, r.info);
  } catch (e) {
    alert(e.message);
  }
}

function setCurrent(a, info) {
  app.current = { ...a, doc_id: (info && info.id) || a.doc_id || null, name: (info && info.name) || a.filename || "This report" };
  return app.current;
}

function showResult(a, info) {
  setCurrent(a, info);
  $("reportTitle").textContent = "Explanation";
  $("resultKind").textContent = KIND_NAMES[a.kind] || a.kind;
  $("reportMeta").textContent = info
    ? `${info.name} · saved ${when(info.created)}`
    : app.signedIn ? `${app.current.name} · not saved` : `${app.current.name} · not saved (no account)`;
  $("result").innerHTML = md(a.explanation + "\n\n_" + (a.disclaimer || "") + "_");
  $("warnings").innerHTML = (a.warnings || []).map((w) => `<div class="warn">${esc(w)}</div>`).join("");
  const img = $("heatmap");
  if (a.heatmap_png_b64) { img.src = "data:image/png;base64," + a.heatmap_png_b64; img.classList.remove("hidden"); }
  else img.classList.add("hidden");
  if (a.extracted_text) { $("raw").textContent = a.extracted_text; $("rawBox").classList.remove("hidden"); }
  else $("rawBox").classList.add("hidden");
  $("rawBox").open = false;
  $("deleteReport").classList.toggle("hidden", !app.current.doc_id);
  go("report");
}

$("backBtn").onclick = () => go(app.lastTab || "home");
$("askAbout").onclick = () => { setContext(app.current); go("ask"); explainInChat(app.current); };
$("deleteReport").onclick = async () => {
  const c = app.current;
  if (!c || !c.doc_id || !confirm(`Permanently delete "${c.name}"?`)) return;
  try {
    await api(`/api/documents/${c.doc_id}/delete`, {});
    if (app.askDoc && app.askDoc.doc_id === c.doc_id) clearContext();
    app.current = null;
    await refreshReports();
    go("reports");
  } catch (e) {
    alert(e.message);
  }
};

// ------------------------------------------------------------------- sheets
function openSheet(id) {
  $(id).classList.remove("hidden");
  const first = $(id).querySelector("input:not([type=checkbox]):not([type=file]), textarea, select, button");
  if (first) first.focus();
}
function closeSheet(id) { $(id).classList.add("hidden"); }
for (const wrap of document.querySelectorAll(".sheet-wrap")) {
  for (const el of wrap.querySelectorAll("[data-close]")) el.addEventListener("click", () => closeSheet(wrap.id));
}
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") for (const w of document.querySelectorAll(".sheet-wrap:not(.hidden)")) closeSheet(w.id);
});
function info(title, html) {
  $("infoTitle").textContent = title;
  $("infoBody").innerHTML = html;
  openSheet("infoSheet");
  return $("infoBody");
}

// ------------------------------------------------------------------- upload
// Uploading from the Ask tab explains the report in the conversation; elsewhere it opens the report page.
function openUpload(target) {
  app.uploadTarget = target;
  $("uploadErr").textContent = "";
  openSheet("uploadSheet");
}
$("fab").onclick = () => openUpload("page");
$("homeUpload").onclick = () => openUpload("page");
$("askAttach").onclick = () => openUpload("ask");
// On a PC the sidebar has an upload button; on the Ask tab it explains the report in the conversation.
$("sideUpload").onclick = () => openUpload(app.lastTab === "ask" && location.hash === "#ask" ? "ask" : "page");

function resetUpload() {
  $("file").value = "";
  $("pasted").value = "";
  $("dropText").textContent = "Choose or drop a lab report, prescription, letter or chest X-ray";
}
$("file").onchange = () => {
  const f = $("file").files[0];
  $("dropText").textContent = f ? f.name : "Choose or drop a lab report, prescription, letter or chest X-ray";
};
const drop = $("drop");
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  if (e.dataTransfer.files.length) { $("file").files = e.dataTransfer.files; $("file").onchange(); }
};

$("uploadForm").onsubmit = async (e) => {
  e.preventDefault();
  $("uploadErr").textContent = "";
  const f = $("file").files[0], text = $("pasted").value.trim();
  if (!f && !text) { $("uploadErr").textContent = "Choose a file or paste some text first."; return; }
  const btn = $("analyseBtn");
  btn.disabled = true; btn.textContent = "Reading…";
  try {
    const filename = f ? f.name : "Pasted text";
    const a = await api("/api/analyse", {
      data_b64: f ? await readB64(f) : utf8B64(text), filename,
      kind: $("kind").value, sex: $("sex").value, save: app.signedIn && $("save").checked,
    });
    a.filename = filename;
    closeSheet("uploadSheet");
    resetUpload();
    if (a.doc_id) await refreshReports();
    const info = a.doc_id ? app.reports.find((d) => d.id === a.doc_id) : null;
    if (app.uploadTarget === "ask") {
      setContext(setCurrent(a, info));
      explainInChat(app.current);
    } else {
      showResult(a, info);
    }
  } catch (err) {
    $("uploadErr").textContent = err.message;
  } finally {
    btn.disabled = false; btn.textContent = "Explain";
  }
};

// ---------------------------------------------------------------------- ask
function setContext(cur) {
  app.askDoc = cur;
  $("askContextName").textContent = cur.name;
  $("askContext").classList.remove("hidden");
}
function clearContext() {
  app.askDoc = null;
  $("askContext").classList.add("hidden");
  renderSuggestions(GENERAL_SUGGESTIONS);
}

function renderSuggestions(list) {
  const box = $("suggest");
  box.innerHTML = "";
  for (const q of list) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip light";
    b.textContent = q;
    b.onclick = () => ask(q);
    box.append(b);
  }
  box.classList.toggle("hidden", !list.length);
}

// The medicine as the prescription names it. Some knowledge-base entries group several medicines
// ("Atorvastatin / Rosuvastatin / Simvastatin (statins)"), so use the one on the prescription line.
function writtenName(item) {
  const line = (item.raw_line || "").toLowerCase();
  const parts = item.name.split(/[()/]/).map((x) => x.trim()).filter(Boolean);
  const hit = parts.find((x) => line.includes(x.toLowerCase()));
  if (hit) return hit;
  const words = [];
  for (const w of (item.raw_line || "").split(/\s+/)) {
    if (/\d/.test(w)) break;
    if (!/^(tab|tabs|cap|caps|inj|syr|syp)\.?$/i.test(w)) words.push(w);
  }
  return words.join(" ") || parts[0];
}

// Questions about this report's own results, e.g. "What does a low Hemoglobin mean?"
function reportSuggestions(cur) {
  const s = cur.structured || {}, out = [];
  if (cur.kind === "lab_report") {
    for (const r of s.results || []) {
      if (/low|high/.test(r.status || "")) out.push(`What does a ${r.status.includes("low") ? "low" : "high"} ${r.name} mean?`);
    }
    for (const q of s.qualitative || []) out.push(`What does a ${q.result} ${q.name} result mean?`);
  } else if (cur.kind === "prescription") {
    for (const i of s.items || []) out.push(`What is ${writtenName(i)} used for?`);
  }
  return [...new Set(out)].slice(0, 3);
}

// Show the report's explanation in the conversation before any question about it.
function explainInChat(cur) {
  const key = cur.doc_id || cur;
  if (app.explainedKey === key) return;
  app.explainedKey = key;
  const head = `<div class="msg-head"><strong>${esc(cur.name)}</strong><span class="pill">${esc(KIND_NAMES[cur.kind] || cur.kind)}</span></div>`;
  const warns = (cur.warnings || []).map((w) => `<div class="warn">${esc(w)}</div>`).join("");
  const note = cur.doc_id ? "Saved to your reports." : "Not saved.";
  addMsg("bot explain", `${head}${warns}${md(cur.explanation + "\n\n_" + (cur.disclaimer || "") + "_")}`
    + `<div class="src">${note} Ask me anything about this report below.</div>`, true);
  renderSuggestions(reportSuggestions(cur));
}
$("clearContext").onclick = clearContext;

function addMsg(cls, html, toTop = false) {
  const div = document.createElement("div");
  div.className = `msg ${cls}`;
  div.innerHTML = html;
  $("chat").append(div);
  // A long explanation is shown from its start; after switching tabs, wait for the tab to be drawn.
  if (toTop) setTimeout(() => div.scrollIntoView({ block: "start", behavior: "smooth" }), 120);
  else div.scrollIntoView({ block: "nearest" });
}

async function ask(q) {
  $("suggest").classList.add("hidden");
  addMsg("user", esc(q));
  try {
    const body = { question: q };
    if (app.askDoc && app.askDoc.doc_id) body.doc_id = app.askDoc.doc_id;
    else if (app.askDoc) body.explanation = app.askDoc.explanation;
    const r = await api("/api/ask", body);
    const src = r.sources && r.sources.length ? `<div class="src">From the local knowledge base: ${esc(r.sources.join("; "))}</div>` : "";
    addMsg("bot", md(r.answer) + src);
  } catch (err) {
    addMsg("bot", `<span class="error">${esc(err.message)}</span>`);
  }
}
$("askForm").onsubmit = (e) => {
  e.preventDefault();
  const q = $("question").value.trim();
  if (!q) return;
  $("question").value = "";
  ask(q);
};
renderSuggestions(GENERAL_SUGGESTIONS);

// --------------------------------------------------------------------- more
function modelRows(st) {
  const row = (label, ready, off) => `<li><span>${label}</span><span class="${ready ? "ok" : "off"}">${ready ? "Ready" : off}</span></li>`;
  return `<ul class="status-list">
    ${row("Text reader for photos (MediOCR)", st.ocr_model, "Not installed")}
    ${row("Language model (MediGPT)", st.language_model, "Not installed")}
    ${row("Chest X-ray model (MediXNet)", st.xray_model, "Not trained yet")}
    <li><span>Knowledge base</span><span class="ok">${esc(st.knowledge_passages)} passages</span></li>
  </ul>
  <p class="muted small">Every model was trained from scratch by MediLens's own scripts. Without a model, that feature falls back to
  curated knowledge-base text or asks for a typed or PDF document instead.</p>`;
}

const PAGES = {
  privacy: ["How your data is protected", `
    <ul>
      <li>MediLens runs only on this computer. Network access is blocked for the app, so nothing is uploaded anywhere.</li>
      <li>Saved reports are encrypted with AES-256-GCM. The key is unlocked by your National ID and password together.</li>
      <li>Your National ID is never stored: the app keeps only a scrambled code made from it, so your folder name does not reveal it.</li>
      <li>Your password is never stored and cannot be recovered. Without it, saved reports cannot be read.</li>
      <li>Deleting a report overwrites the file before removing it.</li>
    </ul>`],
  sources: ["Sources of information", `
    <ul>
      <li>Explanations of 44 lab tests, 45 medicine groups and 14 chest X-ray findings come from MediLens's built-in knowledge base,
        using widely used reference values. They have not yet been reviewed by a clinician.</li>
      <li>Reference ranges printed on your own report are always used first; the knowledge base ranges are typical adult values.</li>
      <li>The language model was trained on the knowledge base and on MedQuAD, a public set of consumer health questions and answers
        from 12 US National Institutes of Health websites (Ben Abacha and Demner-Fushman, 2019).</li>
    </ul>`],
  about: ["About MediLens", `
    <p>MediLens explains lab reports, prescriptions, letters and chest X-rays in plain language, entirely on this computer.
      Its text reader, language model and X-ray model were designed and trained from scratch, without any pretrained model.</p>
    <p class="muted small">MediLens is a health-literacy tool, not a certified medical device. It does not diagnose and never advises
      changing a medicine or dose.</p>`],
  disclaimer: ["Disclaimer", `
    <p>MediLens explains medical documents in plain language for general understanding only. It is not a doctor, does not diagnose,
      and can be wrong. Always discuss your results and any treatment decisions with a qualified healthcare professional.</p>
    <p>Values read from a photo can be misread: check each number against your original report.</p>
    <p>MediLens never advises starting, stopping or changing a medicine or its dose.</p>
    <p><strong>In an emergency, contact your local emergency number immediately.</strong></p>`],
};

$("fullDisclaimer").onclick = (e) => { e.preventDefault(); info(...PAGES.disclaimer); };

function formSheet(title, fieldsHtml, submitLabel, onSubmit) {
  const body = info(title, `<form id="sheetForm">${fieldsHtml}<p class="error" id="sheetErr" role="alert"></p>
    <button type="submit" class="primary big">${submitLabel}</button></form>`);
  body.querySelector("#sheetForm").onsubmit = async (e) => {
    e.preventDefault();
    const err = body.querySelector("#sheetErr"), btn = body.querySelector("button[type=submit]");
    err.textContent = "";
    btn.disabled = true;
    try { await onSubmit(body); } catch (x) { err.textContent = x.message; } finally { btn.disabled = false; }
  };
  const first = body.querySelector("input");
  if (first) first.focus();
}

const ACTIONS = {
  profile: () => formSheet("Profile",
    `<label>Your name<input id="fName" maxlength="60" autocomplete="name" value="${esc(app.name)}"></label>`, "Save",
    async (b) => {
      const name = b.querySelector("#fName").value.trim();
      await api("/api/profile", { name });
      app.status = await api("/api/status");
      closeSheet("infoSheet");
      await enterApp(true, app.status.name);
    }),
  password: () => formSheet("Change password",
    `<label>Current password<input id="fCur" type="password" autocomplete="current-password"></label>
     <label>New password<input id="fNew" type="password" autocomplete="new-password" minlength="8"></label>
     <label>Repeat new password<input id="fNew2" type="password" autocomplete="new-password"></label>`, "Change password",
    async (b) => {
      const cur = b.querySelector("#fCur").value, nw = b.querySelector("#fNew").value;
      if (nw.length < 8) throw new Error("The new password must have at least 8 characters.");
      if (nw !== b.querySelector("#fNew2").value) throw new Error("The two new passwords do not match.");
      await api("/api/password", { current: cur, new: nw });
      info("Change password", "<p>Your password has been changed.</p>");
    }),
  import: () => formSheet("Import from an older vault",
    `<p class="muted small">Earlier versions of MediLens kept reports in one vault opened with a passphrase. Enter that passphrase to copy
      its reports into your account. The older vault is not changed.</p>
     <label>Old vault passphrase<input id="fOld" type="password" autocomplete="off"></label>`, "Import reports",
    async (b) => {
      const r = await api("/api/import-legacy", { passphrase: b.querySelector("#fOld").value });
      await refreshReports();
      info("Import from an older vault", `<p>${esc(r.imported)} report${r.imported === 1 ? "" : "s"} copied into your account.</p>`);
    }),
  models: () => info("Trained models", modelRows(app.status || {})),
  privacy: () => info(...PAGES.privacy),
  sources: () => info(...PAGES.sources),
  about: () => info(...PAGES.about),
  signout: signOut,
};
for (const b of document.querySelectorAll(".menu button")) b.onclick = () => ACTIONS[b.dataset.act]();

// --------------------------------------------------------------------- start
async function init() {
  app.status = await api("/api/status");
  const st = app.status;
  $("version").textContent = st.version || "";
  const ready = [st.ocr_model, st.language_model, st.xray_model].filter(Boolean).length;
  $("modelBadge").textContent = `${ready} of 3 ready`;
  if (st.unlocked) await enterApp(true, st.name);
  else showSignin();
}

init().catch((e) => {
  $("signin").classList.remove("hidden");
  $("authErr").textContent = e.message;
});
