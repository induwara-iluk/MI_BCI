"""Build a self-contained HTML page that shows what the two-stage pipeline did on the evaluation sessions.

Reads every record_A0<s>.json that mi_pipeline.py wrote (default MI_BCI/results/pipeline_replay) and writes
pipeline_viewer.html next to them. Open it in any browser (no server needed):

    python pipeline_viewer.py                    # rebuild from the saved records
    python pipeline_viewer.py --dir other/folder

The page shows, per subject: the summary, every trial (caught + right class / caught + wrong class / missed),
a timeline of each streamed run (imagery periods by class, P(MI) and the HMM-smoothed P, the threshold, every event
and the 4 s slice sent to the classifier with its answer), the event log and the confusion matrix.
"""
import argparse
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "results", "pipeline_replay"))


def build_viewer(out_dir=DEFAULT_DIR):
    recs = []
    for f in sorted(glob.glob(os.path.join(out_dir, "record_A0*.json"))):
        with open(f) as fh:
            recs.append(json.load(fh))
    if not recs:
        raise FileNotFoundError(f"no record_A0*.json in {out_dir}: run mi_pipeline.py first")
    html = TEMPLATE.replace("/*__DATA__*/null", json.dumps(recs, separators=(",", ":")).replace("</", "<\\/"))
    path = os.path.join(out_dir, "pipeline_viewer.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>MI pipeline replay: detector + 4-class classifier</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--mut:#667085;--line:#e4e7ec;--acc:#2f6fdf;
 --lh:#3b82f6;--rh:#e8590c;--ft:#2f9e44;--tg:#9c36b5;--ok:#2f9e44;--bad:#e03131;--miss:#c4c9d2}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:18px 28px 10px;background:var(--card);border-bottom:1px solid var(--line)}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:0 0 10px}.mut{color:var(--mut)}
main{padding:18px 28px;display:grid;grid-template-columns:minmax(0,1fr);gap:16px;max-width:1500px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tabs{display:flex;gap:6px;flex-wrap:wrap;margin-top:10px}
.tabs button,.runs button{border:1px solid var(--line);background:#fff;border-radius:7px;padding:5px 11px;cursor:pointer;font:inherit}
.tabs button.on,.runs button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px}
.stat{border:1px solid var(--line);border-radius:8px;padding:8px 12px}.stat b{font-size:22px;display:block}
.stat span{color:var(--mut);font-size:12px}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:4px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{color:var(--mut);font-weight:600;position:sticky;top:0;background:var(--card)}td:first-child,th:first-child{text-align:left}
tr.sel td{background:#eef4ff}tbody tr{cursor:pointer}tbody tr:hover td{background:#f3f6fb}
.scroll{max-height:420px;overflow:auto}
.grid{display:grid;grid-template-columns:minmax(0,2fr) minmax(0,1fr);gap:16px}@media(max-width:1100px){.grid{grid-template-columns:minmax(0,1fr)}}
#trials{display:grid;grid-template-columns:repeat(48,1fr);gap:2px}
#trials div{height:16px;border-radius:2px;cursor:pointer}#trials div:hover{outline:2px solid var(--ink)}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--mut);margin:8px 0 0}
.legend i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:5px;vertical-align:-2px}
.runs{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-bottom:8px}
canvas{width:100%;display:block;border:1px solid var(--line);border-radius:6px;background:#fff}
input[type=range]{width:100%}
.cm td,.cm th{text-align:center;width:22%}.pill{padding:1px 7px;border-radius:9px;color:#fff;font-size:12px}
#tip{position:fixed;pointer-events:none;background:#1d2330;color:#fff;padding:6px 9px;border-radius:6px;font-size:12px;display:none;max-width:320px;z-index:9}
</style></head><body>
<header>
 <h1>MI pipeline replay: MI-vs-rest detector → 4-class classifier</h1>
 <div class="mut">BCI IV-2a evaluation sessions (A0xE.mat). Run 1 calibrates the detector; runs 2-6 (240 trials) are streamed
 every 0.1 s with the causal 8-30 Hz filter. Each detector event sends a 4 s raw-EEG slice (starting at the estimated cue) to the classifier.</div>
 <div class="tabs" id="tabs"></div>
</header>
<main>
 <section class="card"><h2>All subjects</h2><div class="scroll" style="max-height:none;overflow-x:auto"><table id="allTbl"></table></div></section>
 <section class="card"><h2 id="subjTitle"></h2><div class="stats" id="stats"></div><div class="mut" id="settings" style="margin-top:8px;font-size:12px"></div></section>
 <section class="card"><h2>Every streamed trial <span class="mut" style="font-weight:400">(one row per run, click a trial to see it)</span></h2>
  <div id="trials"></div>
  <div class="legend"><span><i style="background:var(--ok)"></i>caught (3-6 s) + right class</span><span><i style="background:var(--bad)"></i>caught + wrong class</span>
  <span><i style="background:#f59f00"></i>event in cue period (2-3 s)</span><span><i style="background:var(--miss)"></i>missed</span></div></section>
 <section class="card"><h2>Timeline</h2>
  <div class="runs" id="runs"></div>
  <canvas id="tl" height="330"></canvas>
  <input type="range" id="pos" min="0" max="100" value="0" step="0.1">
  <div class="legend"><span><i style="background:var(--lh)"></i>left hand</span><span><i style="background:var(--rh)"></i>right hand</span>
   <span><i style="background:var(--ft)"></i>feet</span><span><i style="background:var(--tg)"></i>tongue</span>
   <span>light band = cue 2-3 s, strong band = imagery 3-6 s</span><span>— P_hmm (smoothed) · faint = raw P(MI) · dashed = threshold</span>
   <span>▼ event · bar = 4 s slice sent to the classifier (its answer, ✓/✗)</span>
   <span>view <select id="win"><option>30</option><option selected>60</option><option>120</option><option>400</option></select> s</span></div>
 </section>
 <div class="grid">
  <section class="card"><h2>Events (detector → classifier)</h2><div class="scroll"><table id="evTbl"></table></div></section>
  <section class="card"><h2>Confusion matrix (caught trials)</h2><table class="cm" id="cm"></table>
   <div class="mut" style="font-size:12px;margin-top:8px">rows = true class, columns = classifier answer</div></section>
 </div>
</main>
<div id="tip"></div>
<script>
const R = /*__DATA__*/null;
const FS = 250, CLS = ["left_hand","right_hand","feet","tongue"], SHORT = {left_hand:"L hand",right_hand:"R hand",feet:"feet",tongue:"tongue"};
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const COL = {left_hand:css("--lh"), right_hand:css("--rh"), feet:css("--ft"), tongue:css("--tg")};
let S = 0, RUN = 0, SEL = null;
const $ = id => document.getElementById(id);
const pct = v => v == null ? "–" : (100*v).toFixed(1) + "%";

function allTable(){
  const k = [["subject","Subject"],["trials","Trials"],["events","Events"],["hits","Caught (3-6 s)"],["TPR","TPR"],["cue_period","In cue"],
             ["false","False"],["false_per_min","False/min"],["acc_on_hits","Classifier acc. (caught)"],["correct_trials_end_to_end","End to end"]];
  const rows = R.map(r => r.summary);
  const mean = {subject:"mean"}; k.slice(1).forEach(([c]) => { const v = rows.map(r => r[c]).filter(x => x != null); mean[c] = v.length ? v.reduce((a,b)=>a+b,0)/v.length : null; });
  const fmt = (c,v) => v == null ? "–" : ["TPR","acc_on_hits","correct_trials_end_to_end"].includes(c) ? pct(v) : c=="false_per_min" ? (+v).toFixed(2) : typeof v=="number" && !Number.isInteger(v) ? v.toFixed(1) : v;
  $("allTbl").innerHTML = "<thead><tr>" + k.map(([,h]) => `<th>${h}</th>`).join("") + "</tr></thead><tbody>" +
    rows.concat(R.length > 1 ? [mean] : []).map((r,i) => `<tr data-i="${i}" ${i==S?'class="sel"':''}>` + k.map(([c]) => `<td>${c=="subject"&&i==rows.length?"<b>mean</b>":fmt(c,r[c])}</td>`).join("") + "</tr>").join("") + "</tbody>";
  $("allTbl").querySelectorAll("tbody tr").forEach(tr => tr.onclick = () => { const i = +tr.dataset.i; if (i < R.length) pick(i); });
}

function trialOutcome(rec){
  const out = [];
  const scored = rec.trials.filter(t => t.scored);
  scored.forEach(t => out.push({t, kind:"miss", ev:null}));
  rec.events.forEach(e => { if (e.trial == null) return; const o = out[e.trial-1]; if (!o) return;
    if (e.type.startsWith("hit")) { o.kind = e.correct ? "ok" : "bad"; o.ev = e; }
    else if (e.type.startsWith("cue") && o.kind=="miss") { o.kind = "cue"; o.ev = e; } });
  return out;
}

function pick(i){
  S = i; SEL = null; const rec = R[i], s = rec.summary, st = rec.settings;
  document.querySelectorAll("#tabs button").forEach((b,j) => b.classList.toggle("on", j==i));
  allTable();
  $("subjTitle").textContent = `Subject A0${rec.subject}`;
  const cards = [[s.trials,"trials streamed (runs 2-6)"],[s.hits,"caught in imagery (3-6 s)"],[pct(s.TPR),"detection rate (TPR)"],
    [s.cue_period,"events in cue period"],[s.false,"false events"],[(+s.false_per_min).toFixed(2),"false events / min"],
    [pct(s.acc_on_hits),"classifier accuracy on caught"],[pct(s.correct_trials_end_to_end),"end to end (right class / all trials)"]];
  $("stats").innerHTML = cards.map(([v,l]) => `<div class="stat"><b>${v}</b><span>${l}</span></div>`).join("");
  $("settings").textContent = `Detector: ${st.detector_weights.length} ATCNet seeds, threshold ${st.threshold}, ${st.dwell_n} decisions in a row, refractory ${(+st.refractory_s).toFixed(1)} s, `+
    `${st.causal_filter?"causal":"zero-phase"} filter, calibration median P ${st.calibration.median_p.toFixed(3)} on ${st.calibration.calibration_sec.toFixed(0)} s. `+
    `Slice = event − ${st.slice_back_s.toFixed(2)} s (delay ${st.delay_s.toFixed(2)} s + ${st.extra_delay_s.toFixed(2)} s, start ${st.slice_start_rel_mi} s rel. MI start) … + ${st.slice_sec} s. Classifier: ${st.ensemble_method ? `ensemble of ${st.ensemble_shifts_s.length} windows (shifts ${st.ensemble_shifts_s[0]}…${st.ensemble_shifts_s[st.ensemble_shifts_s.length-1]} s), ${st.ensemble_method}` : "one 4 s window"}. Recorded ${rec.created}.`;
  const outs = trialOutcome(rec), colr = {ok:css("--ok"), bad:css("--bad"), cue:"#f59f00", miss:css("--miss")};
  $("trials").innerHTML = outs.map((o,k) => `<div style="background:${colr[o.kind]}" data-k="${k}"></div>`).join("");
  $("trials").querySelectorAll("div").forEach(d => { const o = outs[+d.dataset.k];
    d.onmousemove = e => tip(e, `Trial ${+d.dataset.k+1} (run ${o.t.run}) · true ${SHORT[o.t.label]||"?"}<br>` +
      (o.ev ? `event at ${o.ev.trial_time_s.toFixed(2)} s · classifier: ${SHORT[o.ev.label]||"–"} ${o.ev.correct?"✓":"✗"}` : "no event in this trial"));
    d.onmouseleave = untip; d.onclick = () => goTo(o.t.onset + 4*FS, o.ev); });
  $("runs").innerHTML = "Run: " + rec.traces.map((t,j) => `<button data-j="${j}">${j+2}</button>`).join("");
  $("runs").querySelectorAll("button").forEach(b => b.onclick = () => { RUN = +b.dataset.j; $("pos").value = 0; draw(); });
  RUN = 0; $("pos").value = 0;
  evTable(); confusion(); draw();
}

function evTable(){
  const rec = R[S];
  $("evTbl").innerHTML = "<thead><tr><th>#</th><th>Time (s)</th><th>Trial</th><th>t in trial</th><th>Type</th><th>Slice (trial s)</th><th>Classifier</th><th>True</th><th></th>" +
    CLS.map(c => `<th>${SHORT[c]}</th>`).join("") + "</tr></thead><tbody>" +
    rec.events.map((e,i) => `<tr data-i="${i}" ${SEL===i?'class="sel"':''}><td>${e.event}</td><td>${e.time_s.toFixed(1)}</td><td>${e.trial??"–"}</td>
      <td>${e.trial_time_s==null?"–":e.trial_time_s.toFixed(2)}</td><td>${e.type}</td><td>${e.slice_trial_s}</td>
      <td>${e.label?`<span class="pill" style="background:${COL[e.label]}">${SHORT[e.label]}</span>`:"–"}</td><td>${SHORT[e.true]||"–"}</td>
      <td>${e.correct==null?"":e.correct?"✓":"✗"}</td>${CLS.map(c => `<td>${e[c]==null?"":e[c].toFixed(2)}</td>`).join("")}</tr>`).join("") + "</tbody>";
  $("evTbl").querySelectorAll("tbody tr").forEach(tr => tr.onclick = () => { const e = rec.events[+tr.dataset.i]; goTo(e.sample, e); evTable(); });
}

function confusion(){
  const rec = R[S], m = CLS.map(() => CLS.map(() => 0));
  rec.events.filter(e => e.type.startsWith("hit") && e.label && e.true).forEach(e => m[CLS.indexOf(e.true)][CLS.indexOf(e.label)]++);
  $("cm").innerHTML = "<tr><th></th>" + CLS.map(c => `<th>${SHORT[c]}</th>`).join("") + "</tr>" +
    m.map((r,i) => { const n = r.reduce((a,b)=>a+b,0)||1; return `<tr><th>${SHORT[CLS[i]]}</th>` + r.map((v,j) =>
      `<td style="background:rgba(${i==j?"47,158,68":"224,49,49"},${(v/n*0.8).toFixed(2)})">${v}</td>`).join("") + "</tr>"; }).join("");
}

function goTo(sample, ev){
  const rec = R[S], j = rec.traces.findIndex(t => sample >= t.start && sample < t.end);
  if (j < 0) return;
  RUN = j; const tr = rec.traces[j], win = +$("win").value, len = (tr.end - tr.start)/FS;
  const x0 = Math.max(0, Math.min(len - win, (sample - tr.start)/FS - win/2));
  $("pos").value = 100 * x0 / Math.max(1e-9, len - win);
  SEL = ev ? rec.events.indexOf(ev) : null;
  draw(); $("tl").scrollIntoView({behavior:"smooth", block:"center"});
}

let HIT = [];
function draw(){
  const rec = R[S], tr = rec.traces[RUN], c = $("tl"), dpr = window.devicePixelRatio || 1;
  $("runs").querySelectorAll("button").forEach((b,j) => b.classList.toggle("on", j==RUN));
  const W = c.clientWidth, H = 330; c.width = W*dpr; c.height = H*dpr; const g = c.getContext("2d"); g.scale(dpr,dpr);
  const win = +$("win").value, len = (tr.end - tr.start)/FS, x0 = (+$("pos").value/100) * Math.max(0, len - win);
  const L = 44, Rr = 12, top = 22, ph = 190, sy = top + ph + 34;
  const X = s => L + ((s - tr.start)/FS - x0) / win * (W - L - Rr), Y = p => top + (1-p)*ph;
  g.clearRect(0,0,W,H); g.font = "11px system-ui"; HIT = [];
  g.save(); g.beginPath(); g.rect(L, 0, W-L-Rr, H); g.clip();
  rec.trials.filter(t => t.onset >= tr.start && t.onset < tr.end).forEach(t => {
    const col = COL[t.label] || "#999";
    g.globalAlpha = .10; g.fillStyle = col; g.fillRect(X(t.onset+2*FS), top, X(t.onset+3*FS)-X(t.onset+2*FS), ph);
    g.globalAlpha = .25; g.fillRect(X(t.onset+3*FS), top, X(t.onset+6*FS)-X(t.onset+3*FS), ph);
    g.globalAlpha = 1; g.fillStyle = col; g.textAlign = "center"; g.fillText(SHORT[t.label]||"", X(t.onset+4.5*FS), top-6);
    g.strokeStyle = "#ccd"; g.setLineDash([2,3]); g.beginPath(); g.moveTo(X(t.onset), top); g.lineTo(X(t.onset), top+ph); g.stroke(); g.setLineDash([]);
  });
  g.restore();
  g.strokeStyle = "#e4e7ec"; g.fillStyle = "#667085"; g.textAlign = "right";
  [0,.25,.5,.75,1].forEach(p => { g.beginPath(); g.moveTo(L,Y(p)); g.lineTo(W-Rr,Y(p)); g.stroke(); g.fillText(p.toFixed(2), L-5, Y(p)+4); });
  g.textAlign = "center"; const stepT = win <= 60 ? 5 : win <= 120 ? 10 : 30;
  for (let t = Math.ceil(x0/stepT)*stepT; t <= x0+win; t += stepT) { const x = L + (t-x0)/win*(W-L-Rr); g.fillText(t+" s", x, top+ph+14); }
  g.textAlign = "right"; g.fillText("time from run start", W-Rr, top+ph+28);
  g.save(); g.translate(12, top+ph/2); g.rotate(-Math.PI/2); g.fillText("P(MI)", 0, 0); g.restore();
  const thr = rec.settings.threshold; g.strokeStyle = "#e03131"; g.setLineDash([6,4]); g.beginPath(); g.moveTo(L,Y(thr)); g.lineTo(W-Rr,Y(thr)); g.stroke(); g.setLineDash([]);
  const line = (arr, col, w) => { g.strokeStyle = col; g.lineWidth = w; g.beginPath(); let on = false;
    for (let k = 0; k < arr.length; k++) { const s = tr.first_sample + k*tr.step, x = X(s); if (x < L-2 || x > W-Rr+2) { on = false; continue; }
      on ? g.lineTo(x, Y(arr[k])) : g.moveTo(x, Y(arr[k])); on = true; } g.stroke(); g.lineWidth = 1; };
  g.save(); g.beginPath(); g.rect(L, 0, W-L-Rr, H); g.clip();
  line(tr.p, "rgba(29,35,48,.25)", 1); line(tr.p_hmm, "#1d2330", 1.8);
  g.fillStyle = "#667085"; g.textAlign = "left"; g.fillText("slices sent to the classifier", L+4, sy-8);
  rec.events.forEach((e,i) => { if (e.sample < tr.start || e.sample >= tr.end) return;
    const x = X(e.sample), col = e.type.startsWith("hit") ? (e.correct===false?"#e03131":"#2f9e44") : e.type.startsWith("cue") ? "#f59f00" : "#e03131";
    g.fillStyle = col; g.beginPath(); g.moveTo(x, top+2); g.lineTo(x-6, top-8); g.lineTo(x+6, top-8); g.fill();
    g.strokeStyle = col; g.globalAlpha = .7; g.beginPath(); g.moveTo(x, top); g.lineTo(x, sy+30); g.stroke(); g.globalAlpha = 1;
    const a = X(e.slice_start_sample), b = X(e.slice_end_sample), lane = sy + (i%2)*20;
    g.fillStyle = e.label ? COL[e.label] : "#999"; g.globalAlpha = .45; g.fillRect(a, lane, b-a, 15); g.globalAlpha = 1;
    g.fillStyle = e.label ? COL[e.label] : "#999"; g.fillRect(a, lane, 3, 15);
    if (SEL === i) { g.strokeStyle = "#1d2330"; g.lineWidth = 2; g.strokeRect(a-1, lane-1, b-a+2, 17); g.lineWidth = 1; }
    g.fillStyle = "#1d2330"; g.textAlign = "left"; g.fillText(`#${e.event} ${SHORT[e.label]||"saved"} ${e.correct==null?"":e.correct?"✓":"✗"}`, Math.max(a+3, L+3), lane+11);
    HIT.push({x0:Math.min(a,x-6), x1:Math.max(b,x+6), e}); });
  g.restore();
}

function tip(ev, html){ const t = $("tip"); t.innerHTML = html; t.style.display = "block"; t.style.left = (ev.clientX+12)+"px"; t.style.top = (ev.clientY+12)+"px"; }
function untip(){ $("tip").style.display = "none"; }
$("tl").onmousemove = ev => { const r = $("tl").getBoundingClientRect(), x = ev.clientX - r.left; const h = HIT.find(h => x >= h.x0 && x <= h.x1);
  if (!h) return untip(); const e = h.e;
  tip(ev, `Event #${e.event} at ${e.time_s.toFixed(1)} s · ${e.type}<br>trial ${e.trial??"–"} at ${e.trial_time_s==null?"–":e.trial_time_s.toFixed(2)} s · slice ${e.slice_trial_s} s<br>`+
    `classifier: <b>${SHORT[e.label]||"–"}</b> · true ${SHORT[e.true]||"–"} ${e.correct==null?"":e.correct?"✓":"✗"}<br>` +
    CLS.map(c => `${SHORT[c]} ${e[c]==null?"":e[c].toFixed(2)}`).join(" · ")); };
$("tl").onmouseleave = untip;
$("tl").onclick = ev => { const r = $("tl").getBoundingClientRect(), x = ev.clientX - r.left, h = HIT.find(h => x >= h.x0 && x <= h.x1);
  if (h) { SEL = R[S].events.indexOf(h.e); evTable(); draw(); } };
$("pos").oninput = draw; $("win").onchange = draw; window.onresize = draw;
$("tabs").innerHTML = R.map(r => `<button>A0${r.subject}</button>`).join("");
$("tabs").querySelectorAll("button").forEach((b,i) => b.onclick = () => pick(i));
pick(0);
</script></body></html>
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=DEFAULT_DIR, help="folder with record_A0<s>.json")
    print("Viewer:", build_viewer(ap.parse_args().dir))
