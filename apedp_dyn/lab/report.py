"""Offline, interactive evidence report for the opt-in lab.

Status: experimental
"""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any


def _digest(source: str) -> str:
    return base64.b64encode(hashlib.sha256(source.encode()).digest()).decode("ascii")


def render_report(report: dict[str, Any]) -> str:
    """Render a portable HTML snapshot of a lab record without executing its formulas."""
    if report.get("schema") != "apedp.lab.v1":
        raise ValueError("expected an apedp.lab.v1 record")
    # JSON in a script data block is still processed by the HTML tokenizer.
    payload = json.dumps(report, allow_nan=False, ensure_ascii=True).replace("<", r"\u003c")
    return (
        _PAGE.replace("@@CSS_HASH@@", _digest(_CSS))
        .replace("@@JS_HASH@@", _digest(_JS))
        .replace("@@CSS@@", _CSS)
        .replace("@@JS@@", _JS)
        .replace("@@DATA@@", payload)
    )


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'sha256-@@JS_HASH@@'; style-src 'sha256-@@CSS_HASH@@'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Discovery report · APEDP-X</title><style>@@CSS@@</style></head>
<body>
<header><div class="wrap bar">
  <svg width="32" height="32" viewBox="0 0 32 32" aria-hidden="true">
    <g fill="none" stroke="#006e67" stroke-width="2">
      <path d="M4 23 14 5l14 18H4Zm0 0 16-9m-6-9 4 18"/>
      <circle cx="14" cy="5" r="3" fill="white"/><circle cx="4" cy="23" r="3" fill="white"/>
    </g><circle cx="28" cy="23" r="4" fill="#006e67"/>
  </svg>
  <strong>APEDP-X</strong><span>Discovery lab</span>
  <nav aria-label="Report"><a href="#evidence">Evidence</a><a href="#models">Models</a><a href="#record">Record</a></nav>
  <button id="save">Save JSON ↓</button>
</div></header>
<noscript>Enable JavaScript to inspect this offline report.</noscript>
<main class="wrap">
  <section class="summary">
    <div><p class="label" id="study"></p><h1 id="verdict"></h1>
      <p id="reason"></p>
      <p class="muted">Development screen only. Promotion requires an independent decision.</p>
    </div>
    <dl id="metrics"></dl>
  </section>
  <section class="panel" id="confirmation" hidden>
    <p class="label">Independent single-model test</p>
    <h2 id="confirmationTitle"></h2>
    <p id="confirmationReason"></p>
    <dl id="confirmationFacts"></dl>
  </section>
  <aside id="cautions" hidden><h2>Review before use</h2><ul></ul></aside>

  <section class="panel" id="evidence">
    <div class="bar"><h2>Development measurements</h2>
      <div class="mode" role="group" aria-label="Plot view">
        <button id="values" aria-pressed="true">Values</button>
        <button id="residuals" aria-pressed="false">Residuals</button>
      </div>
    </div>
    <label for="model" class="label">Selected model</label>
    <select id="model"></select>
    <div id="formula" class="formula"></div>
    <div id="inspector">
      <div class="bar key"><span id="legend"></span><span id="error"></span></div>
      <svg id="plot" role="img" aria-label="Measurements in planned order"></svg>
      <div class="bar"><label for="probe">Measurement <b id="position"></b></label>
        <input id="probe" type="range" min="0" value="0" step="1"></div>
      <div aria-live="polite">
        <dl id="reading"></dl><p id="coordinates"></p>
      </div>
      <details><summary>All measurements for this model</summary>
        <div class="table" tabindex="0" role="region" aria-label="Measurement table">
          <table><thead><tr><th>Pool row</th><th>Cost</th><th>Disagreement</th><th>Predicted</th><th>Observed</th><th>Residual</th></tr></thead>
          <tbody id="rows"></tbody></table>
        </div>
      </details>
    </div>
    <p id="empty" hidden>No measurements are available in this record.</p>
  </section>

  <section class="panel" id="models"><h2>Candidate models</h2>
    <p class="muted">Ranked by development RMSE, lowest first. The chart shows screening measurements in planned order.</p>
    <ol id="rank"></ol>
  </section>

  <section id="intervention" class="panel" hidden>
    <h2>Intervention estimate</h2>
    <p class="muted">Based on the study’s declaration of randomized assignment.</p>
    <dl id="effect"></dl>
  </section>

  <section id="record" class="panel"><h2>Study record</h2>
    <dl id="identity"></dl>
    <section id="proof">
      <h3>Identity check</h3><p id="proofResult"></p><pre id="equation"></pre>
      <p class="muted">An identity check concerns equality of expressions. Empirical support comes from measurements.</p>
    </section>
    <div id="records"></div>
  </section>
</main><script id="snapshot" type="application/json">@@DATA@@</script>
<script>@@JS@@</script></body></html>"""


_CSS = """
*{box-sizing:border-box}
:root{color-scheme:light;--ink:#172e3c;--soft:#516676;--accent:#006e67;--line:#d5dfdf;--paper:#f3f6f5}
body{margin:0;color:var(--ink);background:var(--paper);font:15px/1.5 system-ui,sans-serif;
 font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.wrap{width:min(1060px,93%);margin:auto}
header{background:white;border-bottom:1px solid var(--line)}
.bar{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header .bar{padding:16px 0}
header strong{letter-spacing:.04em}
header span,.muted,.key,dt{font-size:.875rem;color:var(--soft)}
nav{display:flex;gap:22px;margin-left:auto}
a{color:inherit;text-underline-offset:5px;text-decoration-color:var(--line)}
button,select{background:white;color:var(--ink);font:inherit;font-weight:600;cursor:pointer;
 border:1px solid #aebebe;padding:8px 14px;border-radius:7px;min-height:40px}
button:hover,a:hover,select:hover{color:var(--accent);border-color:var(--accent)}
:focus-visible{outline:3px solid #cb590d;outline-offset:3px}
#save{margin-left:10px;font-size:14px}
.summary{display:grid;grid-template-columns:1.55fr 1fr;align-items:center;gap:26px;margin:36px 0 26px}
.label{display:block;color:var(--accent);font-weight:700;font-size:.74rem;letter-spacing:.11em;text-transform:uppercase}
h1,h2,h3,p,dl,dd,ol,pre{margin:0}
h1{font-size:clamp(2rem,4vw,2.85rem);line-height:1.12;letter-spacing:-.04em;margin:8px 0 14px}
h2{font-size:1.25rem;letter-spacing:-.02em}
h3{font-size:1rem}
p+p,h2+p,h3+p{margin-top:5px}
dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:16px}
dd{font-weight:650;font-size:1rem}
#metrics{display:flex;justify-content:space-between}
#metrics dd{font-size:1.75rem}
.panel,aside{background:white;border:1px solid var(--line);border-radius:14px;padding:clamp(16px,3vw,30px);margin-bottom:20px}
#confirmation{border-left:5px solid var(--accent)}
#confirmation.caution{border-left-color:#b34718}
#confirmationFacts,#effect{margin-top:14px}
aside{background:#fff5e6;border-color:#e6c594;color:#743508}
aside ul{margin-bottom:0}
.mode{margin-left:auto;background:var(--paper);border-radius:9px;padding:3px}
.mode button{border:none;background:none;min-height:36px;font-size:.875rem}
.mode button[aria-pressed=true]{background:var(--ink);color:white}
label[for=model]{margin:20px 0 6px}
select{max-width:100%;width:100%;text-overflow:ellipsis}
.formula,pre,#coordinates,.equation{font:14px/1.6 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
.formula,pre{margin:12px 0;background:var(--paper);border-radius:8px;padding:12px;max-height:12rem;overflow:auto}
.key{justify-content:space-between;margin-top:22px}
#legend{color:var(--ink);font-weight:600}
#legend span:first-child{color:var(--accent);margin-right:18px}
#legend span+span{color:#a44015}
#plot{display:block;width:100%;height:280px;cursor:crosshair;margin:10px 0}
input{accent-color:var(--accent);flex:1;min-width:110px;cursor:pointer}
#reading,#identity{margin:18px 0 8px;padding-top:16px;border-top:1px solid var(--line)}
#coordinates{color:var(--soft)}
details{border-top:1px solid var(--line);padding:14px 0 0;margin-top:16px}
summary{cursor:pointer;font-weight:600}
.table{max-height:300px;overflow:auto;margin-top:14px}
table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap}
th,td{padding:7px 10px;border-bottom:1px solid var(--line)}
th{position:sticky;top:0;background:var(--paper)}
ol{padding:0;list-style:none}
li.model{display:grid;grid-template-columns:32px 1fr auto;align-items:start;gap:10px;
 border-top:1px solid var(--line);padding-top:16px;margin-top:16px}
li.model>span,.picked{color:var(--accent);font-weight:700}
.equation{margin-top:4px;max-height:9em;overflow:auto}
li.model button[aria-pressed=true]{background:#e2f5ef;color:#07554d;border-color:#90bcb6}
#proof{margin-top:22px}
@media(max-width:740px){
 .summary{grid-template-columns:1fr;margin-top:24px;gap:14px}
 nav{order:2;width:100%;font-size:14px}
 #save{margin-left:auto;padding:6px 9px}
 #reading,#identity{grid-template-columns:repeat(2,1fr)}
 .mode{margin-left:0}
 li.model{grid-template-columns:22px 1fr}
 li.model button{grid-column:2;justify-self:start}
}
@media print{
 body{background:white;font-size:11pt}
 nav,button,.mode,input{display:none}
 .panel{border:0;padding:0}
 .formula,.equation,pre,.table{max-height:none;overflow:visible}
 li.model,#plot,#reading{break-inside:avoid}
}
"""


_JS = """
"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("snapshot").textContent);
const models = (data.candidates || []).slice(), probes = data.experiments || [];
const finite = Number.isFinite;
const fmt = x => finite(x) ? String(+x.toPrecision(6)) : "—";
const show = x => typeof x === "object" ? JSON.stringify(x, null, 2) : String(x ?? "");
const text = (id, value) => { $(id).textContent = show(value); };
function add(parent, tag, content) {
  const child = document.createElement(tag);
  if (content !== undefined) child.textContent = show(content);
  parent.append(child);
  return child;
}
function facts(id, fields) {
  const list = $(id);
  list.replaceChildren();
  for (const [label, value] of fields) {
    const item = add(list,"div");
    add(item,"dt",label);
    add(item,"dd",value);
  }
}
function record(label,value) {
  if (value == null || !Object.keys(value).length) return;
  const section = add($("records"),"details");
  add(section,"summary",label);
  add(section,"pre",value);
}
const titles = new Map([
  ["planned","Measurements planned"], ["invalid_evidence","Invalid evidence"],
  ["incomplete_search","Search incomplete"], ["no_survivor","No candidate survived"],
  ["unique","One candidate remains"], ["equivalent_class","Multiple candidates remain"],
  ["unchallenged","No competing explanation tested"], ["inconclusive","Inconclusive screen"]
]);
text("study",[data.domain,data.study_id].filter(Boolean).join("  /  "));
text("verdict",titles.get(data.status) || "Screen status unavailable");
text("reason",data.reason);
const observed = probes.filter(p => finite(p.observed)).length;
facts("metrics",[
  ["Candidates",models.length], ["Observed",observed+" / "+probes.length],
  ["Planned cost",probes.length && probes.every(p => finite(p.cost)) ?
    fmt(probes.reduce((sum,p) => sum+p.cost,0)) : "—"]
]);
facts("identity",[["Dataset",data.dataset_id],["Slice",data.slice_id],["Status",data.status],
                  ["Screen selection",data.winner ?? "None"]]);
const confirmation = data.confirmation;
if (confirmation) {
  const outcomes = new Map([
    ["survived","Candidate survived the independent test"],
    ["rejected","Independent test rejected the candidate"],
    ["invalid_evidence","Independent evidence was invalid"],
    ["inconclusive","Independent test was inconclusive"]
  ]);
  $("confirmation").hidden=false;
  $("confirmation").classList.toggle("caution",confirmation.status !== "survived");
  text("confirmationTitle",outcomes.get(confirmation.status) || "Independent test status unavailable");
  text("confirmationReason",confirmation.reason);
  facts("confirmationFacts",[["Candidate",confirmation.candidate_id],["Rows",confirmation.rows]]);
}
const trial = data.intervention;
if (trial) {
  $("intervention").hidden=false;
  facts("effect",[["Treatment",trial.treatment],["Average treatment effect",fmt(trial.average_treatment_effect)],
                  ["Standard error",fmt(trial.standard_error)],["Control",trial.n_control],["Treated",trial.n_treated]]);
}
for (const item of [...data.failures || [],...data.warnings || []]) {
  $("cautions").hidden = false;
  add($("cautions").querySelector("ul"),"li",item);
}
const proof = data.proof;
text("proofResult",proof ? [proof.status,proof.method].filter(Boolean).join(" · ") : "No identity check recorded.");
$("equation").hidden = !proof || proof.left == null || proof.right == null;
if (!$("equation").hidden) {
  const symbol=proof.status==="proved" ? "=" : proof.status==="disproved" ? "≠" : "=?=";
  text("equation",proof.left+"  "+symbol+"  "+proof.right);
}
record("Proof details",proof);
record("Referee evidence",data.referee);
record("Transfer history",data.transfer);
record("Reproducibility and digests",data.provenance);

let residuals = false, model, series = [];
const rank = c => finite(c.development_rmse) ? c.development_rmse : Infinity;
models.sort((a,b) => rank(a)-rank(b));
const buttons = models.map((c,index) => {
  const option = add($("model"),"option",(index+1)+" · "+c.proposer+" · "+c.id);
  option.value = index;
  const row = add($("rank"),"li");
  row.className = "model";
  add(row,"span",String(index+1).padStart(2,"0"));
  const body = add(row,"div");
  add(body,"strong",c.proposer);
  if (c.id === data.winner) add(body,"span","  ·  Screen selection").className = "picked";
  add(body,"div",c.id+"  ·  RMSE "+fmt(c.development_rmse)+"  ·  Trials "+fmt(c.trial_count)).className = "muted";
  add(body,"div",c.formula).className = "equation";
  const select = add(row,"button","Inspect");
  select.setAttribute("aria-label","Inspect model "+(index+1));
  select.onclick = () => {
    $("model").selectedIndex=index;
    selectModel();
    $("model").focus({preventScroll:true});
    $("evidence").scrollIntoView();
  };
  return select;
});
if (!models.length) {
  add($("model"),"option","No model available");
  $("model").disabled = true;
  $("formula").hidden = true;
  add($("rank"),"li","No candidates were submitted.");
}
$("model").selectedIndex = Math.max(0,models.findIndex(c => c.id === data.winner));
$("inspector").hidden = !probes.length;
$("empty").hidden = !!probes.length;
$("probe").max = Math.max(0,probes.length-1);

function selectModel() {
  const selected = $("model").selectedIndex;
  model = models[selected];
  buttons.forEach((button,i) => {
    button.setAttribute("aria-pressed",String(i === selected));
    button.textContent = i === selected ? "Selected" : "Inspect";
  });
  text("formula",model?.formula);
  if (!probes.length) return;
  const body = $("rows");
  body.replaceChildren();
  series = probes.map((p,i) => {
    const prediction = model?.predictions?.[i];
    const delta = finite(p.observed) && finite(prediction) ? p.observed-prediction : null;
    const row = add(body,"tr");
    add(row,"td",p.row);
    for (const v of [p.cost,p.disagreement,prediction,p.observed,delta]) add(row,"td",fmt(v));
    return {prediction,measurement:p.observed,delta};
  });
  const pairs = series.filter(s => finite(s.delta));
  const scale = pairs.reduce((mx,s) => Math.max(mx,Math.abs(s.delta)),0) || 1;
  const rmse = scale * Math.sqrt(pairs.reduce((sum,s) => sum + (s.delta/scale)**2,0)/pairs.length);
  text("error",pairs.length ? "Observed RMSE "+fmt(rmse)+" · "+pairs.length+" paired" : "No paired measurements");
  update();
}

const svg = $("plot"), left = 84;
function shape(tag,attributes,content) {
  const node = document.createElementNS("http://www.w3.org/2000/svg",tag);
  for (const [name,val] of Object.entries(attributes)) node.setAttribute(name,val);
  if (content !== undefined) node.textContent = content;
  svg.append(node);
}
function draw() {
  if (!series.length) return;
  const width = Math.max(svg.clientWidth,210), height = 280, bottom = height-36;
  const span = width-left-14;
  const X = i => left + span*(i+0.5)/series.length;
  const selected = Number($("probe").value);
  svg.replaceChildren();
  svg.setAttribute("viewBox","0 0 "+width+" "+height);
  const fields = residuals ? ["delta"] : ["prediction","measurement"];
  let lo=Infinity,hi=-Infinity;
  for (const entry of series) for (const field of fields) {
    const value = entry[field];
    if (finite(value)) { lo=Math.min(lo,value); hi=Math.max(hi,value); }
  }
  const label = (x,y,content,anchor="middle") =>
    shape("text",{x,y,"font-size":12,"text-anchor":anchor,fill:"#465e70"},content);
  if (!finite(lo)) {
    const message = residuals ? "No paired measurements" : "No finite values";
    label(width/2,height/2,message);
    svg.setAttribute("aria-label",message);
    return;
  }
  svg.setAttribute("aria-label",(residuals ? "Residuals" : "Predictions and observations")+
                   " by planned measurement. Values appear in the table.");
  const scale = Math.max(Math.abs(lo),Math.abs(hi)) || 1;
  lo/=scale; hi/=scale;
  if (residuals) { lo=-1; hi=1; }
  if (lo === hi) { lo=Math.min(0,lo); hi=Math.max(0,hi) || 1; }
  const Y = y => bottom - (y/scale-lo)/(hi-lo)*(bottom-14);
  for (let i=0;i<5;i++) {
    const y = bottom-(bottom-14)*i/4;
    shape("line",{x1:left,x2:width-14,y1:y,y2:y,stroke:residuals && i===2 ? "#516676":"#d5dfdf"});
    label(left-8,y+4,String(+((lo+(hi-lo)*i/4)*scale).toPrecision(4)),"end");
  }
  shape("line",{x1:X(selected),x2:X(selected),y1:6,y2:bottom+6,stroke:"#006e67","stroke-dasharray":"3 3"});
  const step = Math.max(1,Math.ceil(series.length*40/span));
  series.forEach(({prediction,measurement,delta},i) => {
    const x=X(i);
    if (i%step===0) label(x,bottom+23,String(i+1));
    if (residuals) {
      if (!finite(delta)) return;
      const color=delta>=0 ? "#006e67" : "#b34718";
      shape("line",{x1:x,x2:x,y1:Y(0),y2:Y(delta),stroke:color,"stroke-width":Math.max(1,Math.min(12,span/series.length*.55))});
      shape("circle",{cx:x,cy:Y(delta),r:2.5,fill:color});
      return;
    }
    if (finite(prediction)) {
      if (finite(measurement)) shape("line",{x1:x,x2:x,y1:Y(prediction),y2:Y(measurement),stroke:"#9aacb2","stroke-width":2});
      shape("circle",{cx:x,cy:Y(prediction),r:5.5,stroke:"#006e67",fill:"white","stroke-width":2});
    }
    if (finite(measurement))
      shape("rect",{x:x-3,y:Y(measurement)-3,width:6,height:6,fill:"#b34718"});
  });
}
function update() {
  const i = Number($("probe").value), p = probes[i];
  if (!p) return;
  const v=series[i];
  text("position",(i+1)+" / "+probes.length);
  facts("reading",[["Pool row",p.row],["Predicted",fmt(v.prediction)],["Observed",fmt(v.measurement)],
                   ["Residual",fmt(v.delta)],["Cost",fmt(p.cost)],["Disagreement",fmt(p.disagreement)]]);
  text("coordinates",Object.entries(p.coordinates || {}).map(([k,v]) => k+" = "+fmt(v)).join("   "));
  text("legend",residuals ? "Residual = observed − predicted" : "");
  if (!residuals) {
    add($("legend"),"span","○ Predicted");
    add($("legend"),"span","■ Observed");
  }
  draw();
}
for (const mode of ["values","residuals"]) {
  $(mode).disabled = !probes.length;
  $(mode).onclick = () => {
    residuals = mode==="residuals";
    $("values").setAttribute("aria-pressed",String(!residuals));
    $("residuals").setAttribute("aria-pressed",String(residuals));
    update();
  };
}
$("model").onchange = selectModel;
$("probe").oninput = update;
svg.onclick = event => {
  const rect = svg.getBoundingClientRect();
  const index = Math.floor((event.clientX-rect.left-left)/(rect.width-left-14)*probes.length);
  $("probe").value = Math.max(0,Math.min(probes.length-1,index));
  update();
};
$("save").onclick = () => {
  const file = new Blob([$("snapshot").textContent],{type:"application/json"});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(file);
  link.download = "lab-report.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href),1000);
};
selectModel();
window.addEventListener("resize",draw);
"""
