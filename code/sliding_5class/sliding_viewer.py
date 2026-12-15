"""Build a self-contained HTML dashboard for the sliding-window 5-class replay (sliding_5class.py).

Reads every record_A0<s>.json in the results folder (default MI_BCI/results/sliding_5class) and writes
sliding_viewer.html next to them. Open it in any browser, no server needed:

    python sliding_viewer.py
    python sliding_viewer.py --dir other/folder

Per subject: summary numbers, accuracy / P(MI) against the window start relative to the cue, the threshold sweep,
and a scrollable timeline of every streamed recording: the true MI periods by class, the smoothed class
probabilities of every window (stacked), P(MI) with the threshold, and every event with its class (right / wrong /
false activation).
"""
import argparse
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "results", "sliding_5class"))


def build_viewer(out_dir=DEFAULT_DIR):
    recs = []
    for f in sorted(glob.glob(os.path.join(out_dir, "record_A0*.json"))):
        with open(f) as fh:
            recs.append(json.load(fh))
    if not recs:
        raise FileNotFoundError(f"no record_A0*.json in {out_dir}: run sliding_5class.py first")
    html = TEMPLATE.replace("/*__DATA__*/null", json.dumps(recs, separators=(",", ":")).replace("</", "<\\/"))
    path = os.path.join(out_dir, "sliding_viewer.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>5-class TCFormer: sliding-window replay</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--mut:#667085;--line:#e4e7ec;--acc:#2f6fdf;
 --c0:#3b82f6;--c1:#e8590c;--c2:#2f9e44;--c3:#9c36b5;--c4:#cfd4dc;--ok:#2f9e44;--bad:#e03131;--fa:#f59f00}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:16px 28px 10px;background:var(--card);border-bottom:1px solid var(--line)}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:0 0 10px}.mut{color:var(--mut)}
main{padding:18px 28px;display:grid;gap:16px;max-width:1500px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tabs{display:flex;gap:6px;flex-wrap:wrap;margin-top:10px}
.tabs button{border:1px solid var(--line);background:#fff;border-radius:7px;padding:5px 11px;cursor:pointer;font:inherit}
.tabs button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.stat{border:1px solid var(--line);border-radius:8px;padding:8px 12px}.stat b{font-size:22px;display:block}
.stat span{color:var(--mut);font-size:12px}
.grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px}@media(max-width:1000px){.grid{grid-template-columns:minmax(0,1fr)}}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:4px 8px;border-bottom:1px solid var(--line);text-align:right}
th{color:var(--mut);font-weight:600}td:first-child,th:first-child{text-align:left}
tr.cur td{background:#eef4ff;font-weight:600}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--mut);margin:6px 0}
.legend i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:4px;vertical-align:-2px}
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:8px}
canvas{display:block}
.ctrl{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:8px}
.ctrl label{color:var(--mut);font-size:13px}
</style></head><body>
<header><h1>5-class TCFormer (rest + 4 MI), sliding window over the continuous recording</h1>
<div class="mut" id="sub"></div><div class="tabs" id="tabs"></div></header>
<main>
<div class="card"><h2>Summary</h2><div class="stats" id="stats"></div></div>
<div class="grid">
 <div class="card"><h2>Window start relative to the cue</h2>
  <div class="mut" style="font-size:12px">Training windows: rest at −3.5 s, MI at +0.5 s. A window counts as MI when ≥ 50 % of it is inside the MI period (cue … cue + 4 s).</div>
  <svg id="curve" width="100%" style="max-width:620px" viewBox="0 0 560 260"></svg>
  <div class="legend"><span><i style="background:var(--acc)"></i>5-class accuracy</span><span><i style="background:var(--fa)"></i>mean P(MI)</span><span><i style="background:#98a2b3"></i>share of windows that are MI</span></div></div>
 <div class="card"><h2>Events: threshold sweep</h2>
  <div class="mut" style="font-size:12px">An event fires when smoothed P(MI) ≥ threshold. Hit: an event within cue … cue + 6 s. False activations per minute: between trials and in the no-task recordings.</div>
  <div style="overflow-x:auto"><table id="sweep"></table></div></div>
</div>
<div class="card"><h2>Shift check: the training windows moved by a few hundred ms (no adaptation)</h2>
 <div class="mut" style="font-size:12px">0 s = exactly the cue-locked windows the model was trained on (rest = 3.5 s ending at the cue, MI = cue + 0.5 s). A model that detects motor imagery itself should barely change for small shifts.</div>
 <div style="overflow-x:auto"><table id="shifts"></table></div></div>
<div class="card"><h2>Timeline</h2>
 <div class="ctrl"><span class="tabs" id="runs" style="margin:0"></span>
  <label>zoom <input type="range" id="zoom" min="2" max="40" value="10"></label></div>
 <div class="legend"><span><i style="background:var(--c0)"></i>left</span><span><i style="background:var(--c1)"></i>right</span><span><i style="background:var(--c2)"></i>foot</span><span><i style="background:var(--c3)"></i>tongue</span><span><i style="background:var(--c4)"></i>rest</span>
 <span>rows: true MI period · stacked class probabilities (smoothed) · P(MI) and threshold · events (✓ right class, ✗ wrong class, ! false activation)</span></div>
 <div class="scroll"><canvas id="tl" height="250"></canvas></div></div>
</main>
<script>
const D=/*__DATA__*/null;
const COL=['#3b82f6','#e8590c','#2f9e44','#9c36b5','#cfd4dc'],NAMES=['left','right','foot','tongue','rest'];
const RUNNAME={mi:'MI run',eyes_open:'eyes open',eyes_closed:'eyes closed',eye_movements:'eye movements'};
let S=0,R=0;
const pct=v=>v==null||isNaN(v)?'–':(100*v).toFixed(1)+'%';
function tabs(){const t=document.getElementById('tabs');t.innerHTML='';
 D.forEach((d,i)=>{const b=document.createElement('button');b.textContent='A0'+d.subject;b.className=i==S?'on':'';b.onclick=()=>{S=i;R=0;draw()};t.appendChild(b)})}
function stats(){const s=D[S].summary,e=document.getElementById('stats');
 const items=[['5-class acc, all scored windows',pct(s.acc5_windows)],['5-class acc, cue-locked windows (= Kaggle test)',pct(s.acc5_cue_locked)],
 ['MI windows detected as MI',pct(s.mi_detected)],['4-class acc on MI windows',pct(s.mi4_acc_windows)],
 ['rest recall between trials',pct(s.rest_recall_between_trials)],['rest recall, no-task recordings',pct(s.rest_recall_notask)],
 ['trials with an event (thr '+s.ev_thr+')',pct(s.ev_trial_hit)],['class right, of detected trials',pct(s.ev_class_correct_of_hits)],
 ['median latency after cue',isNaN(s.ev_latency_s)?'–':s.ev_latency_s.toFixed(2)+' s'],
 ['false activations / min between trials',s.ev_fa_per_min_between_trials.toFixed(2)],['false activations / min, no-task',s.ev_fa_per_min_notask==null?'–':Number(s.ev_fa_per_min_notask).toFixed(2)],
 ['ms per window per seed (CPU)',s.ms_per_window_per_seed]];
 e.innerHTML=items.map(([k,v])=>`<div class="stat"><b>${v}</b><span>${k}</span></div>`).join('');
 document.getElementById('sub').textContent=`${s.variant}, ${s.seeds} seed(s) averaged, step ${s.step_s} s, ${s.adapt?'online EA + BN adaptation':'no adaptation'}, smoothing ${D[S].smooth} windows, ${s.windows} windows`}
function curve(){const c=D[S].curve,svg=document.getElementById('curve');const W=560,H=260,l=40,r=10,t=10,b=30;
 const x=v=>l+(v+4)/8*(W-l-r),y=v=>t+(1-v)*(H-t-b);let h='';
 for(let g=0;g<=1;g+=0.25)h+=`<line x1="${l}" x2="${W-r}" y1="${y(g)}" y2="${y(g)}" stroke="#e4e7ec"/><text x="${l-6}" y="${y(g)+4}" font-size="11" text-anchor="end" fill="#667085">${g*100}</text>`;
 for(let d=-4;d<=4;d++)h+=`<text x="${x(d)}" y="${H-12}" font-size="11" text-anchor="middle" fill="#667085">${d>0?'+':''}${d}</text>`;
 h+=`<line x1="${x(0)}" x2="${x(0)}" y1="${t}" y2="${H-b}" stroke="#1d2330" stroke-dasharray="3 3"/><text x="${x(0)+4}" y="${t+10}" font-size="11">cue</text>`;
 h+=`<rect x="${x(-3.5)-3}" y="${t}" width="6" height="${H-t-b}" fill="#cfd4dc" opacity=".6"/><rect x="${x(0.5)-3}" y="${t}" width="6" height="${H-t-b}" fill="#9db8ef" opacity=".6"/>`;
 const line=(k,col,w)=>{const p=c.filter(o=>o[k]!=null&&!isNaN(o[k])).map(o=>`${x(o.offset_s)},${y(o[k])}`).join(' ');h+=`<polyline points="${p}" fill="none" stroke="${col}" stroke-width="${w}"/>`};
 line('truth_mi_frac','#98a2b3',1.5);line('p_mi','#f59f00',2);line('acc5','#2f6fdf',2.5);
 h+=`<text x="${(W+l)/2}" y="${H-1}" font-size="11" text-anchor="middle" fill="#667085">window start − cue (s)</text>`;svg.innerHTML=h}
function sweep(){const d=D[S];const rows=d.sweep.map(o=>`<tr class="${o.thr==d.thr?'cur':''}"><td>${o.thr}</td><td>${pct(o.trial_hit)}</td><td>${pct(o.class_correct_of_hits)}</td><td>${pct(o.class_correct_of_trials)}</td><td>${isNaN(o.latency_s)?'–':o.latency_s.toFixed(2)}</td><td>${o.fa_per_min_between_trials.toFixed(2)}</td><td>${o.fa_per_min_notask==null?'–':Number(o.fa_per_min_notask).toFixed(2)}</td></tr>`).join('');
 document.getElementById('sweep').innerHTML='<tr><th>thr</th><th>trials hit</th><th>class right of hits</th><th>right of all trials</th><th>latency (s)</th><th>FA/min between</th><th>FA/min no-task</th></tr>'+rows}
function shifts(){const sh=D[S].shifts||[];
 document.getElementById('shifts').innerHTML='<tr><th>shift (s)</th>'+sh.map(o=>`<th>${o.shift_s>0?'+':''}${o.shift_s}</th>`).join('')+'</tr>'
 +[['rest recall','rest_recall'],['MI detected','mi_detected'],['5-class acc on MI','acc5_mi'],['5-class acc, all','acc5']].map(([n,k])=>`<tr><td>${n}</td>`+sh.map(o=>`<td>${pct(o[k])}</td>`).join('')+'</tr>').join('')}
function runs(){const t=document.getElementById('runs');t.innerHTML='';
 D[S].runs.forEach((r,i)=>{const b=document.createElement('button');b.textContent=(RUNNAME[r.kind]||r.kind)+' ('+r.idx+')';b.className=i==R?'on':'';b.onclick=()=>{R=i;runs();timeline()};t.appendChild(b)})}
function timeline(){const d=D[S],r=d.runs[R],cv=document.getElementById('tl'),z=+document.getElementById('zoom').value;
 const n=r.P.length,T=r.t0+n*r.dt+1,W=Math.ceil(T*z)+20;cv.width=W;const g=cv.getContext('2d');g.clearRect(0,0,W,cv.height);
 const X=t=>10+t*z;g.font='11px system-ui';
 // axis
 g.fillStyle='#667085';for(let s=0;s<T;s+=10){g.fillRect(X(s),236,1,5);g.fillText(s+' s',X(s)+2,248)}
 // true periods
 g.fillStyle='#f3f4f6';g.fillRect(X(0),8,T*z,18);
 r.periods.forEach(([c,y])=>{g.fillStyle=COL[y];g.fillRect(X(c),8,4*z,18);g.globalAlpha=.08;g.fillRect(X(c),30,4*z,200);g.globalAlpha=1});
 g.fillStyle='#1d2330';g.fillText('true',X(0)+2,20);
 // stacked probabilities at window end time
 const top=34,hgt=100;
 for(let i=0;i<n;i++){const t=r.t0+i*r.dt;let yy=top;const p=r.P[i];
  for(const k of [4,0,1,2,3]){const h=p[k]/100*hgt;g.fillStyle=COL[k];g.fillRect(X(t),yy,Math.max(z*r.dt,1),h);yy+=h}}
 // P(MI) line
 const y0=145,h2=60,Y=v=>y0+(1-v)*h2;g.strokeStyle='#e4e7ec';g.strokeRect(X(0),y0,T*z,h2);
 g.strokeStyle='#f59f00';g.setLineDash([4,3]);g.beginPath();g.moveTo(X(0),Y(d.thr));g.lineTo(X(T),Y(d.thr));g.stroke();g.setLineDash([]);
 g.strokeStyle='#1d2330';g.lineWidth=1.3;g.beginPath();
 for(let i=0;i<n;i++){const t=r.t0+i*r.dt,v=1-r.P[i][4]/100;i?g.lineTo(X(t),Y(v)):g.moveTo(X(t),Y(v))}g.stroke();g.lineWidth=1;
 if(r.post){g.strokeStyle='#1c7ed6';g.lineWidth=1.6;g.beginPath();
  for(let i=0;i<n;i++){const t=r.t0+i*r.dt,v=r.post[i]/100;i?g.lineTo(X(t),Y(v)):g.moveTo(X(t),Y(v))}g.stroke();g.lineWidth=1;
  g.fillStyle='#1c7ed6';g.fillText('HMM posterior (blue, thresholded)',X(0)+40,y0+11)}
 g.fillStyle='#667085';g.fillText('P(MI)',X(0)+2,y0+11);
 // events
 r.events.forEach(([t,off,c,conf,ok])=>{const col=ok===true?'#2f9e44':ok===false?'#e03131':'#f59f00';
  g.fillStyle=COL[c];g.fillRect(X(t),212,Math.max((off-t)*z,3),12);g.fillStyle=col;g.fillText(ok===true?'✓':ok===false?'✗':'!',X(t),232);
  g.strokeStyle=col;g.beginPath();g.moveTo(X(t),y0);g.lineTo(X(t),224);g.stroke()});
 g.fillStyle='#667085';g.fillText('events',X(0)+2,222)}
function draw(){tabs();stats();curve();sweep();shifts();runs();timeline()}
document.getElementById('zoom').oninput=timeline;
draw();
</script></body></html>
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=DEFAULT_DIR, help="folder with record_A0<s>.json")
    print(build_viewer(ap.parse_args().dir))
