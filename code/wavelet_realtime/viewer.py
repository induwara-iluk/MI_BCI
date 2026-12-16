"""Analysis dashboard for replay.py records: one self-contained HTML file (results/wavelet_realtime/dashboard.html).

Shows: summary metrics over subjects, per-subject table, confusion matrix of detected trials, latency histogram,
and per subject/run a zoomable timeline: trials (coloured by true class, MI period shaded), P(MI) and HMM output,
detection threshold, every event (hit / false / cue) with its predicted class and whether it was right, plus the
no-task recordings.
"""
import glob
import json
import os

PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Wavelet MI pipeline: analysis</title>
<style>
:root{--ink:#191919;--ink2:#5f5f5f;--line:#e4e4e4;--bg:#fafafa;--card:#fff;--hit:#1e9e5a;--false:#d64545;--cue:#c9a227;
--c0:#257de0;--c1:#f47230;--c2:#6a4ce2;--c3:#00a3a3}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:var(--ink);background:var(--bg)}
header{padding:18px 24px 8px}h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:0 0 10px}
.sub{color:var(--ink2);font-size:13px}main{padding:0 24px 40px;display:grid;gap:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.kpi{border:1px solid var(--line);border-radius:8px;padding:10px 12px}.kpi b{display:block;font-size:22px;font-variant-numeric:tabular-nums}
.kpi span{color:var(--ink2);font-size:12px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:13px}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}
th{color:var(--ink2);font-weight:600}tr.mean td{font-weight:700;border-top:2px solid var(--ink)}
.row{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media(max-width:900px){.row{grid-template-columns:1fr}}
.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:8px}
select,button{font:inherit;padding:4px 8px;border:1px solid #ccc;border-radius:6px;background:#fff}
canvas{width:100%;display:block}.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:12px;color:var(--ink2);margin-top:6px}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
.note{color:var(--ink2);font-size:12px;margin-top:6px}
#tip{position:fixed;pointer-events:none;background:#222;color:#fff;font-size:12px;padding:6px 8px;border-radius:6px;display:none;max-width:320px}
</style></head><body>
<header><h1>Causal MI pipeline on wavelet-cleaned EEG: replay analysis</h1>
<div class="sub" id="meta"></div></header>
<main>
<section class="card"><h2>All subjects (mean)</h2><div class="kpis" id="kpis"></div>
<div class="note">MI runs 2–6 of each evaluation session (240 trials per subject); run 1 + the eyes-closed recording calibrate. Rest = fixation 0–2 s + break after 6 s; MI = 3–6 s after trial start. Idle = the 3 no-task recordings (eyes open, eyes closed, eye movements).</div></section>
<section class="card"><h2>Per subject</h2><div id="table"></div></section>
<div class="row">
<section class="card"><h2>Confusion of detected trials (all subjects, % of true class)</h2><canvas id="conf" height="300"></canvas></section>
<section class="card"><h2>Timing after MI start (detected trials)</h2><canvas id="lat" height="300"></canvas>
<div class="legend"><span><i class="sw" style="background:#257de0"></i>detection</span><span><i class="sw" style="background:#f47230"></i>class answer</span></div></section>
</div>
<section class="card"><h2>Timeline</h2>
<div class="controls"><label>Subject <select id="subj"></select></label><label>Recording <select id="run"></select></label>
<button id="zin">Zoom in</button><button id="zout">Zoom out</button><button id="left">◀</button><button id="right">▶</button>
<span class="sub" id="runinfo"></span></div>
<canvas id="tl" height="330"></canvas>
<div class="legend"><span><i class="sw" style="background:var(--c0)"></i>left hand</span><span><i class="sw" style="background:var(--c1)"></i>right hand</span>
<span><i class="sw" style="background:var(--c2)"></i>feet</span><span><i class="sw" style="background:var(--c3)"></i>tongue</span>
<span>— P(MI) ensemble (grey) · HMM (black) · dashed = event threshold</span>
<span>▲ event: <b style="color:var(--hit)">in MI</b> / <b style="color:var(--false)">in rest</b> / <b style="color:var(--cue)">cue period</b>; letter = predicted class (✓/✗)</span></div>
<div class="note">Drag to pan, wheel to zoom. Each P(MI) value is for the 2 s window ending at that time; the class is answered L2 s after the event.</div></section>
<section class="card"><h2>Events of this recording</h2><div id="evtable" style="max-height:340px;overflow:auto"></div></section>
</main><div id="tip"></div>
<script>
const R = __DATA__;
const CL=["left_hand","right_hand","feet","tongue"], CC=["#257de0","#f47230","#6a4ce2","#00a3a3"], AB={left_hand:"L",right_hand:"R",feet:"F",tongue:"T"};
const f=(v,d=3)=>v==null||isNaN(v)?"–":(+v).toFixed(d), pct=v=>v==null||isNaN(v)?"–":(100*v).toFixed(1)+"%";
const subs=R.map(r=>r.summary), ok=v=>v!=null&&!isNaN(v), mean=k=>subs.reduce((a,s)=>a+(ok(s[k])?s[k]:0),0)/Math.max(1,subs.filter(s=>ok(s[k])).length);
document.getElementById("meta").textContent=`${R.length} subjects · classifier ${R[0].version} · created ${R[0].created} · detector event rule thr ${R[0].settings.event.threshold}, dwell ${R[0].settings.event.dwell_sec}s, refractory ${R[0].settings.event.refractory_sec}s`;
const K=[["TPR","trials detected",pct],["precision","precision of events",pct],["FA_per_min_rest","false / min of rest",v=>f(v,2)],
["FA_per_min_idle","events / min while idle",v=>f(v,2)],["acc_on_hits","class acc. on detected",pct],["end_to_end","end to end (detected + right)",pct],
["median_latency_s","detection after MI start (s)",v=>f(v,2)],["median_answer_s","answer after MI start (s)",v=>f(v,2)]];
document.getElementById("kpis").innerHTML=K.map(([k,l,fm])=>`<div class="kpi"><b>${fm(mean(k))}</b><span>${l}</span></div>`).join("");
const cols=[["subject","subject",v=>v],["TPR","TPR",pct],["precision","precision",pct],["FA_per_min_rest","FA/min rest",v=>f(v,2)],["FA_per_min_run","FA/min run",v=>f(v,2)],
["FA_per_min_idle","FA/min idle",v=>f(v,2)],["acc_on_hits","acc on hits",pct],["end_to_end","end to end",pct],["median_latency_s","latency s",v=>f(v,2)],
["median_answer_s","answer s",v=>f(v,2)],["decide_L1","L1",v=>f(v,2)],["decide_L2","L2",v=>f(v,2)],["realtime_factor","× real time",v=>f(v,0)]];
let h="<table><tr>"+cols.map(c=>`<th>${c[1]}</th>`).join("")+"</tr>";
for(const s of subs)h+="<tr>"+cols.map(c=>`<td>${c[2](s[c[0]])}</td>`).join("")+"</tr>";
h+="<tr class='mean'>"+cols.map((c,i)=>`<td>${i?c[2](mean(c[0])):"mean"}</td>`).join("")+"</tr></table>";document.getElementById("table").innerHTML=h;
function setup(c){if(!c.dataset.h)c.dataset.h=c.getAttribute("height");const h=+c.dataset.h,r=c.getBoundingClientRect(),d=devicePixelRatio||1;c.style.height=h+"px";c.width=r.width*d;c.height=h*d;const g=c.getContext("2d");g.setTransform(d,0,0,d,0,0);return [g,r.width,h]}
function conf(){const M=CL.map(()=>CL.map(()=>0));for(const r of R)for(const t of r.trials)if(t.detected&&t.pred)M[CL.indexOf(t.label)][CL.indexOf(t.pred)]++;
const [g,W,H]=setup(document.getElementById("conf"));const L=90,T=20,S=Math.min((W-L-20)/4,(H-T-50)/4);g.font="12px system-ui";
for(let i=0;i<4;i++){const n=M[i].reduce((a,b)=>a+b,0)||1;for(let j=0;j<4;j++){const v=M[i][j]/n;g.fillStyle=`rgba(37,125,224,${v})`;g.fillRect(L+j*S,T+i*S,S-2,S-2);
g.fillStyle=v>.5?"#fff":"#191919";g.textAlign="center";g.fillText((100*v).toFixed(0)+"%",L+j*S+S/2,T+i*S+S/2+4)}
g.fillStyle="#5f5f5f";g.textAlign="right";g.fillText(CL[i].replace("_"," "),L-6,T+i*S+S/2+4);g.textAlign="center";g.fillText(CL[i].replace("_"," "),L+i*S+S/2,T+4*S+14)}
g.fillText("predicted →",L+2*S,T+4*S+32);}
function lat(){const a=[],b=[];for(const r of R)for(const t of r.trials)if(t.detected){a.push(t.latency_s);b.push(t.answer_s)}
const [g,W,H]=setup(document.getElementById("lat"));const lo=-1,hi=7,bw=.25,nb=(hi-lo)/bw,ha=new Array(nb).fill(0),hb=new Array(nb).fill(0);
for(const v of a)ha[Math.max(0,Math.min(nb-1,Math.floor((v-lo)/bw)))]++;for(const v of b)hb[Math.max(0,Math.min(nb-1,Math.floor((v-lo)/bw)))]++;
const mx=Math.max(...ha,...hb,1),L=40,B=H-30,w=(W-L-10)/nb;g.font="11px system-ui";
for(let i=0;i<nb;i++){g.fillStyle="rgba(37,125,224,.75)";g.fillRect(L+i*w,B-ha[i]/mx*(B-10),w*.48,ha[i]/mx*(B-10));g.fillStyle="rgba(244,114,48,.75)";g.fillRect(L+i*w+w*.5,B-hb[i]/mx*(B-10),w*.48,hb[i]/mx*(B-10))}
g.strokeStyle="#ccc";g.beginPath();g.moveTo(L,B);g.lineTo(W-10,B);g.stroke();g.fillStyle="#5f5f5f";g.textAlign="center";
for(let v=lo;v<=hi;v++){g.fillText(v,L+(v-lo)/bw*w,B+14)}g.fillText("seconds after MI start (MI period = 0–3 s)",L+(W-L)/2,B+27);
g.fillStyle="rgba(30,158,90,.08)";g.fillRect(L+(0-lo)/bw*w,10,3/bw*w,B-10);}
conf();lat();
// ---- timeline
const ss=document.getElementById("subj"),rs=document.getElementById("run");R.forEach((r,i)=>ss.add(new Option("A0"+r.subject,i)));
let cur=null,v0=0,v1=60;
function recs(){const r=R[+ss.value];return r.runs.map(x=>({name:"MI run "+x.run,mi:true,...x})).concat((r.idle||[]).map(x=>({name:x.kind.replace("_"," "),mi:false,...x,n:x.p.length*25+500})))}
function fillRuns(){rs.innerHTML="";recs().forEach((x,i)=>rs.add(new Option(x.name,i)));rs.value=0;pick()}
function pick(){cur=recs()[+rs.value];v0=0;v1=60;const r=R[+ss.value];
const ev=cur.mi?r.events.filter(e=>e.run===cur.run):[];document.getElementById("runinfo").textContent=cur.mi?`${cur.onsets.length} trials · ${ev.length} events`:`${cur.events} events in ${cur.minutes} min`;
let h="<table><tr><th>#</th><th>time s</th><th>type</th><th>trial</th><th>trial time s</th><th>true</th><th>predicted</th><th>conf</th><th>answer after</th></tr>";
if(cur.mi)for(const e of ev)h+=`<tr><td>${e.event}</td><td>${f(e.t_s,1)}</td><td style="color:${e.type=="hit"?"var(--hit)":e.type=="false"?"var(--false)":"var(--cue)"}">${e.type}</td><td>${e.trial??"–"}</td><td>${f(e.trial_time_s,2)}</td><td>${e.true??"–"}</td><td>${e.pred??"–"} ${e.correct==null?"":e.correct?"✓":"✗"}</td><td>${f(e.conf,2)}</td><td>${f(e.wait_s,2)} s</td></tr>`;
else cur.event_s.forEach((t,i)=>h+=`<tr><td>${i+1}</td><td>${f(t,1)}</td><td style="color:var(--false)">idle</td><td>–</td><td>–</td><td>–</td><td>${cur.preds[i]??"–"}</td><td>–</td><td>–</td></tr>`);
document.getElementById("evtable").innerHTML=h+"</table>";draw()}
ss.onchange=fillRuns;rs.onchange=pick;
const cv=document.getElementById("tl");
function draw(){if(!cur)return;const [g,W,H]=setup(cv),L=44,Rr=10,T=10,B=H-24,dur=cur.n/250;v0=Math.max(0,Math.min(v0,dur-1));v1=Math.min(dur,Math.max(v1,v0+2));
const X=t=>L+(t-v0)/(v1-v0)*(W-L-Rr),Y=p=>B-p*(B-T-60);g.clearRect(0,0,W,H);g.font="11px system-ui";
if(cur.mi){cur.onsets.forEach((o,i)=>{const t=o/250,c=CC[CL.indexOf(cur.labels[i])];if(t+8<v0||t>v1)return;
g.fillStyle=c+"22";g.fillRect(X(t+3),T,X(t+6)-X(t+3),B-T);g.fillStyle=c;g.fillRect(X(t+2),T,Math.max(2,X(t+3.25)-X(t+2)),14);
g.fillStyle="#5f5f5f";g.fillText("trial "+(i+1),X(t)+2,T+28);g.strokeStyle="#ddd";g.beginPath();g.moveTo(X(t),T);g.lineTo(X(t),B);g.stroke()})}
g.strokeStyle="#bbb";g.setLineDash([4,3]);g.beginPath();g.moveTo(L,Y(R[+ss.value].settings.event.threshold));g.lineTo(W-Rr,Y(R[+ss.value].settings.event.threshold));g.stroke();g.setLineDash([]);
for(const [arr,col,lw] of [[cur.p,"#9a9a9a",1],[cur.p_hmm,"#191919",1.6]]){g.strokeStyle=col;g.lineWidth=lw;g.beginPath();let st=false;
for(let i=0;i<arr.length;i++){const t=(cur.first_end+i*25)/250;if(t<v0-1||t>v1+1)continue;const x=X(t),y=Y(arr[i]);st?g.lineTo(x,y):g.moveTo(x,y);st=true}g.stroke()}g.lineWidth=1;
const r=R[+ss.value],evs=cur.mi?r.events.filter(e=>e.run===cur.run).map(e=>({t:e.t_s,type:e.type,pred:e.pred,ok:e.correct,e})):cur.event_s.map((t,i)=>({t,type:"false",pred:cur.preds[i]}));
cv._ev=[];for(const e of evs){if(e.t<v0||e.t>v1)continue;const x=X(e.t),col=e.type=="hit"?"#1e9e5a":e.type=="false"?"#d64545":"#c9a227";
g.fillStyle=col;g.beginPath();g.moveTo(x,B-38);g.lineTo(x-6,B-26);g.lineTo(x+6,B-26);g.fill();g.fillStyle="#191919";g.textAlign="center";
g.fillText((AB[e.pred]||"?")+(e.ok==null?"":e.ok?"✓":"✗"),x,B-42);g.textAlign="left";cv._ev.push({x,e})}
g.fillStyle="#5f5f5f";g.textAlign="right";for(const p of [0,.5,1])g.fillText(p,L-6,Y(p)+4);g.textAlign="center";
const step=(v1-v0)>120?20:(v1-v0)>40?5:1;for(let t=Math.ceil(v0/step)*step;t<=v1;t+=step)g.fillText(t+" s",X(t),H-6);}
let drag=null;cv.onmousedown=e=>drag={x:e.clientX,a:v0,b:v1};window.onmouseup=()=>drag=null;
cv.onmousemove=e=>{const rc=cv.getBoundingClientRect();if(drag){const dt=(e.clientX-drag.x)/(rc.width-54)*(drag.b-drag.a);v0=drag.a-dt;v1=drag.b-dt;draw();return}
const tip=document.getElementById("tip"),hit=(cv._ev||[]).find(o=>Math.abs(o.x-(e.clientX-rc.left))<7);if(hit&&hit.e.e){const x=hit.e.e;
tip.innerHTML=`event ${x.event} · ${x.type}<br>trial ${x.trial??"–"} at ${f(x.trial_time_s,2)} s<br>true ${x.true??"–"} · predicted ${x.pred??"–"} (${f(x.conf,2)})<br>`+(x.probs?x.probs.map((p,i)=>CL[i]+" "+f(p,2)).join(" · "):"");
tip.style.display="block";tip.style.left=e.clientX+12+"px";tip.style.top=e.clientY+12+"px"}else tip.style.display="none"};
cv.onwheel=e=>{e.preventDefault();const rc=cv.getBoundingClientRect(),t=v0+(e.clientX-rc.left-44)/(rc.width-54)*(v1-v0),k=e.deltaY>0?1.25:.8;v0=t-(t-v0)*k;v1=t+(v1-t)*k;draw()};
document.getElementById("zin").onclick=()=>{const c=(v0+v1)/2,w=(v1-v0)*.4;v0=c-w;v1=c+w;draw()};document.getElementById("zout").onclick=()=>{const c=(v0+v1)/2,w=(v1-v0)*1.25;v0=c-w;v1=c+w;draw()};
document.getElementById("left").onclick=()=>{const w=(v1-v0)*.8;v0-=w;v1-=w;draw()};document.getElementById("right").onclick=()=>{const w=(v1-v0)*.8;v0+=w;v1+=w;draw()};
window.onresize=()=>{conf();lat();draw()};fillRuns();
</script></body></html>"""


def build_viewer(out_dir):
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(out_dir, "record_A0*.json")))]
    for r in recs:
        for k, v in list(r["summary"].items()):
            if isinstance(v, float) and v != v:
                r["summary"][k] = None
    path = os.path.join(out_dir, "dashboard.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__DATA__", json.dumps(recs, separators=(",", ":"))))
    return path


if __name__ == "__main__":
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    print(build_viewer(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "..", "results", "wavelet_realtime")))
