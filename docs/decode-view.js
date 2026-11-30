"use strict";
const el = id => document.getElementById(id);
const roles = [["subject", "主語"], ["predicate", "述語"], ["object", "目的語"]];
const reasons = {
  incomplete_translation: "対訳に主語か目的語がない",
  below_threshold: "確信度が判定基準に届かない",
  no_triple: "三つの役割がそろう候補がない",
  no_model: "学習に使える対訳が少ない",
  no_posterior: "事後確率を計算できない"
};
let report, page = 0, request = 0;
function add(parent, tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  parent.append(node);
  return node;
}
function draw() {
  if (!report) return;
  const grounded = el("basis").value === "translation";
  const records = grounded ? report.sentences : report.structural_hypotheses;
  const total = grounded ? report.summary.translated : report.summary.structural_hypotheses_total;
  const term = el("query").value.trim().toLowerCase();
  const selected = records.filter(r => (!el("status").value || r.status === el("status").value)
    && (r.doc + " " + r.tokens.join(" ")).toLowerCase().includes(term));
  const start = page * 10;
  el("count").textContent = (total > records.length ? "全" + total + "件のうち収録された" + records.length + "件を対象。 " : "")
    + (selected.length ? selected.length + "件中 " + (start + 1) + "〜" + Math.min(start + 10, selected.length) + "件" : "該当する文はありません");
  el("rows").replaceChildren();
  for (const r of selected.slice(start, start + 10)) {
    const card = add(el("rows"), "article", "", "card");
    add(card, "h3", r.doc + " #" + r.sent + " · " + (r.status === "claimed" ? "主張" : "判定不能"));
    add(card, "p", r.tokens.join(" "), "raw");
    if (r.status === "claimed") {
      for (const [key, label] of roles) {
        const pos = r.triple[key];
        const concept = grounded && r.concepts?.[key];
        add(card, "span", label + " " + r.tokens[pos] + "（" + (pos + 1) + "語目）" + (concept ? " " + concept : ""), "tag");
      }
      const calibrated = r.calibrated_confidence != null;
      add(card, "p", (calibrated ? "較正済み確信度 " : "組の事後確率 ") + (calibrated ? r.calibrated_confidence : r.confidence), "muted");
    } else {
      add(card, "p", reasons[r.reason_code] || r.reason || "理由の記録なし");
    }
  }
  el("prev").disabled = page === 0;
  el("next").disabled = start + 10 >= selected.length;
}
async function load(read) {
  const id = ++request;
  try {
    const data = JSON.parse(await read());
    if (id !== request) return;
    if (data?.schema !== "babel-decode-v2" || !data.summary || !data.input
        || ![data.sentences, data.structural_hypotheses].every(list => Array.isArray(list) && list.every(r =>
          r && Array.isArray(r.tokens) && (r.status !== "claimed" || roles.every(([key]) =>
            Number.isInteger(r.triple?.[key]) && r.triple[key] >= 0 && r.triple[key] < r.tokens.length))))) {
      throw Error("形式が違います。decode が出力した JSON を選んでください。");
    }
    report = data;
    el("language").textContent = data.language_id || "無名のコーパス";
    el("summary").textContent = data.input.sentences + "文。対訳つきの文で役割を主張できたのは "
      + data.summary.claimed + " / " + data.summary.translated + " 文。";
    el("message").textContent = "";
    el("query").value = el("status").value = "";
    el("basis").value = "translation";
    page = 0;
    draw();
  } catch (error) {
    if (id === request) el("message").textContent = "読み込み失敗。 " + error.message;
  }
}
for (const id of ["basis", "status", "query"]) el(id).oninput = () => { page = 0; draw(); };
el("prev").onclick = () => { page--; draw(); };
el("next").onclick = () => { page++; draw(); };
el("file").onchange = event => { const file = event.target.files[0]; if (file) load(() => file.text()); };
load(async () => {
  const response = await fetch("examples/decode-KES-0-A.json");
  if (!response.ok) throw Error("サンプルを開けませんでした。");
  return response.text();
});
