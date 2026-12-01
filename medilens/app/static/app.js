"use strict";
// MediLens local UI. Talks only to the local server (CSP enforces this).

const TOKEN = document.querySelector('meta[name="medilens-token"]').content;
const $ = (id) => document.getElementById(id);
let current = null; // last analysis, used as chat context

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

// Minimal, safe Markdown -> HTML (escape first, then format).
function esc(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function inline(s) {
  return s
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[\s(])\*([^*]+)\*/g, "$1<em>$2</em>")
    .replace(/(^|[\s(])_([^_]+)_/g, "$1<em>$2</em>");
}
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

const KIND_NAMES = { lab_report: "Lab report", prescription: "Prescription", xray: "Chest X-ray", letter: "Letter or report" };

function showResult(a) {
  current = a;
  $("resultCard").classList.remove("hidden");
  $("resultKind").textContent = KIND_NAMES[a.kind] || a.kind;
  $("result").innerHTML = md(a.explanation + "\n\n_" + (a.disclaimer || "") + "_");
  $("warnings").innerHTML = (a.warnings || []).map((w) => `<div class="warn">${esc(w)}</div>`).join("");
  const img = $("heatmap");
  if (a.heatmap_png_b64) { img.src = "data:image/png;base64," + a.heatmap_png_b64; img.classList.remove("hidden"); }
  else img.classList.add("hidden");
  if (a.extracted_text) { $("raw").textContent = a.extracted_text; $("rawBox").classList.remove("hidden"); }
  else $("rawBox").classList.add("hidden");
  $("resultCard").scrollIntoView({ behavior: "smooth" });
}

async function refreshDocs() {
  const ul = $("docs");
  try {
    const docs = await api("/api/documents");
    ul.innerHTML = docs.length ? "" : '<li class="muted">No saved documents yet</li>';
    for (const d of docs) {
      const li = document.createElement("li");
      const name = document.createElement("span");
      name.className = "name";
      name.title = "Open";
      name.textContent = `${new Date(d.created * 1000).toLocaleDateString()} · ${d.name}`;
      name.onclick = async () => {
        const r = await api(`/api/documents/${d.id}`);
        if (r.analysis) { showResult(r.analysis); current.doc_id = d.id; }
      };
      const del = document.createElement("button");
      del.className = "ghost";
      del.textContent = "Delete";
      del.onclick = async () => {
        if (!confirm(`Permanently delete "${d.name}"?`)) return;
        await api(`/api/documents/${d.id}/delete`, {});
        refreshDocs();
      };
      li.append(name, del);
      ul.append(li);
    }
  } catch (e) {
    ul.innerHTML = '<li class="muted">Locked</li>';
  }
}

async function analyse(dataB64, filename) {
  const btn = $("analyseBtn");
  btn.disabled = true; btn.textContent = "Reading…";
  try {
    const a = await api("/api/analyse", {
      data_b64: dataB64, filename, kind: $("kind").value, sex: $("sex").value, save: $("save").checked,
    });
    showResult(a);
    if (a.doc_id) refreshDocs();
  } catch (e) {
    alert(e.message);
  } finally {
    btn.disabled = false; btn.textContent = "Explain";
  }
}

function addMsg(cls, html) {
  const div = document.createElement("div");
  div.className = `msg ${cls}`;
  div.innerHTML = html;
  $("chat").append(div);
  $("chat").scrollTop = $("chat").scrollHeight;
}

async function init() {
  const st = await api("/api/status");
  if (!st.vault_exists) {
    $("unlockTitle").textContent = "Create your private vault";
    $("unlockHelp").textContent = "Choose a passphrase. Your documents will be encrypted with it (AES-256). It is never stored and cannot be recovered, so keep it safe.";
  }
  if (st.unlocked) enterWorkspace(true);
}

function enterWorkspace(unlocked) {
  $("unlock").classList.add("hidden");
  $("workspace").classList.remove("hidden");
  $("lockBtn").classList.toggle("hidden", !unlocked);
  $("save").disabled = !unlocked;
  $("vaultCard").classList.toggle("hidden", !unlocked);
  if (unlocked) refreshDocs();
}

$("unlockForm").onsubmit = async (e) => {
  e.preventDefault();
  $("unlockErr").textContent = "";
  try {
    await api("/api/unlock", { passphrase: $("pass").value });
    $("pass").value = "";
    enterWorkspace(true);
  } catch (err) {
    $("unlockErr").textContent = err.message;
  }
};
$("skipVault").onclick = (e) => { e.preventDefault(); enterWorkspace(false); };
$("lockBtn").onclick = async () => { await api("/api/lock", {}); location.reload(); };

$("file").onchange = () => { $("dropText").textContent = $("file").files[0]?.name || "Choose a file"; };
const drop = $("drop");
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => {
  e.preventDefault(); drop.classList.remove("over");
  if (e.dataTransfer.files.length) { $("file").files = e.dataTransfer.files; $("file").onchange(); }
};

$("uploadForm").onsubmit = async (e) => {
  e.preventDefault();
  const f = $("file").files[0];
  if (f) analyse(await readB64(f), f.name);
};
$("pasteBtn").onclick = () => {
  const t = $("pasted").value.trim();
  if (t) analyse(utf8B64(t), "pasted-text.txt");
};

$("askForm").onsubmit = async (e) => {
  e.preventDefault();
  const q = $("question").value.trim();
  if (!q) return;
  $("question").value = "";
  addMsg("user", esc(q));
  try {
    const body = { question: q };
    if (current?.doc_id) body.doc_id = current.doc_id;
    else if (current) body.explanation = current.explanation;
    const r = await api("/api/ask", body);
    const src = r.sources?.length ? `<div class="src">From the local knowledge base: ${esc(r.sources.join("; "))}</div>` : "";
    addMsg("bot", md(r.answer) + src);
  } catch (err) {
    addMsg("bot", `<span class="error">${esc(err.message)}</span>`);
  }
};

init().catch((e) => { $("unlockErr").textContent = e.message; });
