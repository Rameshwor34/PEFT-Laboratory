let data = [];
const $ = id => document.getElementById(id);
function parseCSV(text) {
  const records = []; let row = [], field = "", quoted = false, closed = false;
  text = text.replace(/^\uFEFF/, "");
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) { if (c === "\"") { if (text[i+1] === "\"") { field += "\""; i++; } else { quoted = false; closed = true; } } else field += c; }
    else if (c === "\"" && field === "" && !closed) quoted = true;
    else if (c === ",") { row.push(field); field = ""; closed = false; }
    else if (c === "\n" || c === "\r") { if (c === "\r" && text[i+1] === "\n") i++; row.push(field); if (row.some(v => v !== "")) records.push(row); row = []; field = ""; closed = false; }
    else { if (closed) throw new Error("Unexpected character after a quoted field."); field += c; }
  }
  if (quoted) throw new Error("Unclosed quoted field.");
  if (field !== "" || row.length) { row.push(field); records.push(row); }
  return records;
}
function optionList(id, values, label) { const select = $(id); select.replaceChildren(); const first = document.createElement("option"); first.value = ""; first.textContent = label; select.append(first); [...new Set(values.filter(Boolean))].sort().forEach(value => { const o = document.createElement("option"); o.value = value; o.textContent = value; select.append(o); }); }
function numeric(v) { if (v == null || String(v).trim() === "") return null; const n = Number(v); return Number.isFinite(n) && n >= 0 ? n : null; }
function cell(tr, value) { const td = document.createElement("td"); td.textContent = value; tr.append(td); return td; }
function render() {
  const filtered = data.filter(r => (!$("model").value || r.model === $("model").value) && (!$("method").value || r.method === $("method").value));
  $("runs").textContent = data.length ? filtered.length : "—";
  $("splits").textContent = data.length ? new Set(filtered.map(r => r.split_fingerprint).filter(Boolean)).size : "—";
  $("devices").textContent = data.length ? new Set(filtered.map(r => r.gpu).filter(Boolean)).size : "—";
  $("rows").replaceChildren(); $("empty").hidden = data.length > 0; $("table-wrap").hidden = data.length === 0;
  if (data.length && !filtered.length) { const tr = document.createElement("tr"); const td = cell(tr, "No runs match these filters."); td.colSpan = 7; $("rows").append(tr); }
  filtered.forEach(r => {
    const tr = document.createElement("tr");
    const name = cell(tr, r.model || "—"); name.className = "run-main"; const sub = document.createElement("span"); sub.className = "run-sub"; sub.textContent = r.run || "Unnamed run"; name.append(sub);
    const method = cell(tr, ""); const badge = document.createElement("span"); badge.className = "badge"; badge.textContent = r.method || "—"; method.append(badge);
    cell(tr, ["lora", "qlora"].includes(r.method) && r.rank ? r.rank : "—");
    const score = numeric(r.macro_f1); const td = cell(tr, score !== null && score <= 1 ? score.toFixed(3) : "—"); td.className = "score";
    if (score !== null && score <= 1) { const bar = document.createElement("div"); bar.className = "bar"; bar.setAttribute("aria-hidden", "true"); const fill = document.createElement("i"); fill.style.width = (score * 100) + "%"; bar.append(fill); td.append(bar); }
    const seconds = numeric(r.train_seconds), bytes = numeric(r.peak_reserved_bytes); cell(tr, seconds === null ? "—" : seconds.toFixed(1) + " s"); cell(tr, bytes === null ? "—" : (bytes / 1024**3).toFixed(2) + " GiB");
    const split = cell(tr, r.split_fingerprint ? r.split_fingerprint.slice(0,10) : "—"); split.title = r.split_fingerprint || ""; $("rows").append(tr);
  });
}
$("file").addEventListener("change", async event => {
  const file = event.target.files[0]; if (!file) return;
  try {
    if (file.size > 10 * 1024 * 1024) throw new Error("File exceeds 10 MB.");
    const records = parseCSV(await file.text());
    const required = ["run","model","method","rank","split_fingerprint","macro_f1","train_seconds","peak_reserved_bytes","gpu"];
    if (!records.length) throw new Error("The file is empty.");
    const header = records.shift().map(h => h.trim());
    if (new Set(header).size !== header.length || required.some(h => !header.includes(h))) throw new Error("Missing or duplicate columns. Export using peft-lab collect.");
    if (records.some(r => r.length !== header.length)) throw new Error("A row has the wrong number of columns.");
    data = records.map(r => Object.fromEntries(header.map((h,i) => [h,r[i]])));
    optionList("model", data.map(r => r.model), "All models"); optionList("method", data.map(r => r.method), "All methods");
    $("message").textContent = "Loaded " + data.length + " rows from " + file.name + " locally. Verify conditions before comparing."; render();
  } catch (error) { data = []; optionList("model", [], "All models"); optionList("method", [], "All methods"); render(); $("message").textContent = "Could not read CSV: " + error.message; }
  event.target.value = "";
});
$("model").addEventListener("change", render); $("method").addEventListener("change", render);