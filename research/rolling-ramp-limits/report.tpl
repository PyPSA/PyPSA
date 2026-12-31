<!doctype html>
<!-- SPDX-License-Identifier: MIT -->
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>Can the next window still run? · Rolling dispatch</title>
<style>
:root{--navy:#18243b;--muted:#475873;--blue:#274b91;--teal:#006555;--burnt:#983c19;--paper:#f4f6f9;--rule:#cbd4e2}
*{box-sizing:border-box;min-width:0}
body{background:var(--paper);margin:0;font:1rem/1.55 system-ui,sans-serif;color:var(--navy);font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.wrap{width:min(93%,66rem);margin:auto}
header{color:#fff;background:var(--navy);border-bottom:.38rem solid #acbfea;padding:2.5rem 0 2rem}
h1,h2,h3,p{margin:0}
h1,h2{letter-spacing:-.035em;line-height:1.1}
h1{font-weight:640;font-size:clamp(2.25rem,4.6vw,3.8rem);max-width:23ch;margin:.65rem 0 .85rem}
h2{font-size:clamp(1.65rem,3vw,2.25rem);margin:.45rem 0 .65rem}
h3{font-size:1.07rem;line-height:1.4}
.tag{font-weight:750;color:var(--blue);font-size:.77rem;letter-spacing:.115em;text-transform:uppercase}
header .tag{color:#bcd2ff}header p{max-width:69ch;color:#e1e9ff;font-size:1.06rem}
nav{display:flex;flex-wrap:wrap;gap:.3rem 1.7rem;margin-top:1rem}
a{color:var(--blue);text-underline-offset:.18em;text-decoration-thickness:1px}
a:hover{text-decoration-thickness:3px}
nav a{color:white;font-size:.93rem;font-weight:650;padding:.36rem 0}
section{padding:2rem 0 2.3rem;scroll-margin-top:.35rem}
section+section,footer{border-top:1px solid var(--rule)}
.lead{max-width:76ch}
.fields,.results,.dispatch{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,14.5rem),1fr));gap:1rem}
.fields{margin:1.3rem 0 1rem}
label{font-size:.91rem;font-weight:650;display:block}
select,button{border:1px solid #77869b;min-height:2.8rem;font:inherit;color:var(--navy);font-weight:550;background:#fff;cursor:pointer;border-radius:.38rem;padding:.55rem}
select{display:block;width:100%;font-size:1rem;margin-top:.32rem}
button{font-size:.92rem;padding:0 .85rem}
button:hover{background:#e8edf8}
button:disabled{cursor:default;background:var(--paper);color:#60708a}
:focus-visible{outline:3px solid #0c6ddd;outline-offset:3px}
header :focus-visible{outline-color:#f0cf67}
.panel{background:white;padding:clamp(.9rem,2.4vw,1.55rem);border:1px solid var(--rule);border-radius:.65rem}
.notice{border-left:.24rem solid var(--burnt);background:#fdf1e8;padding:1rem 1.2rem;border-radius:.18rem;margin:0 0 1.1rem}
.notice.ok{border-color:var(--teal);background:#e8f5ee}
.notice p{font-size:.96rem;margin-top:.25rem}
.result{border-left:3px solid #a9b9d8;padding-left:.8rem}
.result strong{display:block;font-size:clamp(1.45rem,2.6vw,2.02rem);letter-spacing:-.035em;font-weight:660;margin:.08rem 0;line-height:1.23}
.result.bad{border-left-color:var(--burnt)}.bad strong,.stopped{color:var(--burnt)}
.result.good{border-left-color:var(--teal)}.good strong{color:var(--teal)}
small,.minor,.hint,footer{font-size:.91rem;color:var(--muted);line-height:1.52}
.hint{margin-top:.9rem;max-width:86ch}
.legend{display:flex;gap:.3rem 1rem;flex-wrap:wrap;align-items:baseline;font-size:.9rem;color:var(--muted);margin:.65rem 0}
.swatch{display:inline-block;width:.8rem;height:.8rem;border-radius:.1rem;margin-right:.35rem;vertical-align:-.04rem}
.q{background:var(--blue)}.s{background:var(--burnt)}.f{background:var(--teal)}
.line{border-top:1px solid var(--rule);padding-top:1rem;margin-top:1.2rem}
.dispatch{grid-template-columns:repeat(2,minmax(0,1fr));gap:.8rem 1.5rem}
.slot{margin-top:.7rem}
.bar{display:flex;align-items:center;gap:.65rem}
.tick{font-size:.87rem;font-weight:700;flex:none;min-width:2.25rem}
.track{display:flex;overflow:hidden;height:1rem;border-radius:3px;background:#e3e7ef;flex-grow:1}
.track span{height:100%}
.values{margin-left:2.9rem;font-size:.87rem;color:var(--muted);margin-top:.12rem}
.stopped{font-size:.88rem;font-weight:700;display:block}
.skip{height:1rem;background:repeating-linear-gradient(-45deg,#f5e4dc,#f5e4dc 4px,white 4px,white 8px);flex:1;border:1px solid #ae816c}
details{max-width:88ch;margin-top:1rem}
summary{font-weight:620;color:var(--blue);cursor:pointer;text-decoration:underline;text-underline-offset:.23em;padding:.4rem 0}
details p{margin:.65rem 0}
code{font-size:.94em;background:#e3e8f2;padding:.1em .22em}
.actions{display:flex;gap:.6rem;align-items:center;flex-wrap:wrap;margin-top:.6rem}
#position{font-weight:600;margin-right:auto}
.axis{display:grid;gap:.24rem;margin:.95rem 0 .7rem}
.block{min-height:2.9rem;text-align:center;display:flex;align-items:center;justify-content:center;background:#e5e8ec;color:#323f54;border:1px solid #a9b8cc;font-size:.91rem;border-radius:.22rem}
.block.window{background:#294887;color:#fff;border-color:#294887;font-weight:700}
.block.tail{background:#f9e5cd;color:#793815;border-color:#c48759}
#edge{font-size:.97rem;background:#ecf1fb;border-left:3px solid var(--blue);padding:.9rem}
table{border-collapse:collapse;width:100%;font-size:.92rem;margin-top:1.1rem}
td,th{text-align:right;padding:.48rem .62rem;border-bottom:1px solid var(--rule)}
th{font-weight:650}
thead{background:#ecf1f7;color:#394b6a}
caption{text-align:left;font-weight:700;margin-bottom:.4rem}
tbody tr:where(:nth-child(even)){background:#f6f8fa}
td.gap{color:var(--burnt);font-style:italic}
tbody .marked th{box-shadow:inset .25rem 0 var(--blue);background:#e6eefa}
td.same{color:var(--teal);font-weight:670}
footer{padding:1.4rem 0 2.65rem}
footer p+p{margin-top:.5rem}
@media(max-width:58rem){.results{grid-template-columns:repeat(2,minmax(0,1fr))}.fields{grid-template-columns:repeat(auto-fit,minmax(min(100%,12rem),1fr))}}
@media(max-width:41rem){
 .dispatch{grid-template-columns:1fr;gap:1rem}
 .values{margin-left:0}.axis{gap:.14rem}
 .block{font-size:.78rem;min-height:2.2rem}
 header{padding:1.6rem 0}section{padding:1.4rem 0 1.75rem}
 table,tbody{display:block}
 thead{position:absolute;width:1px;height:1px;margin:-1px;clip-path:inset(50%);overflow:hidden}
 caption{display:block}
 tbody tr{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,7rem),1fr));padding:.35rem .55rem;gap:.2rem .6rem;border-bottom:1px solid var(--rule)}
 tbody th,tbody td{text-align:left;border-bottom:0;padding:.22rem 0}
 tbody th{grid-column:1/-1;padding-left:.5rem}
 td::before{content:attr(data-label);color:var(--muted);display:block;font-weight:500;font-size:.82rem;font-style:normal}
}
@media(max-width:27rem){.notice{padding:.75rem}.results{gap:.85rem}.result{padding-left:.5rem}.tick{min-width:2rem}.actions{gap:.45rem}#position{width:100%}}
@media(max-width:22rem){.results{grid-template-columns:1fr}.block{font-size:.69rem}.axis{gap:1px}}
@media print{header,header .tag,header p{background:white;color:var(--navy)}nav,.actions button{display:none}.dispatch,.notice,.results{break-inside:avoid}*{print-color-adjust:exact}}
</style>
</head>
<body>
<header><div class="wrap">
<div class="tag">PyPSA · Rolling horizon · e46ee0d</div>
<h1>Can the next window still run?</h1>
<p>A plan can reserve the right amount of energy and still leave a generator unable to reach its next output. Explore the failure in a system with three generators, one bus and no storage.</p>
<nav aria-label="Report contents"><a href="#pair">Two snapshots</a><a href="#windows">Overlapping windows</a><a href="#scope">Scope and checks</a></nav>
</div></header>
<main class="wrap">
<noscript><p class="notice">Enable JavaScript to explore the recorded runs. The accompanying README and CSV contain the results.</p></noscript>
<section id="pair">
<div class="tag">01 &nbsp; The smallest example</div>
<h2>Saving energy can leave too little time</h2>
<p class="lead">The quota generator has a limit on total energy. The slow generator can only change its output by a limited amount in one direction. A third generator can fill the difference. Each rolling window sees one hour.</p>
<div class="fields">
<label>Ramp direction<select id="direction"><option value="down">Down</option><option value="up">Up</option></select></label>
<label id="limit-label"><span id="limit-name">Hour 1 maximum · MW</span><select id="limit"></select></label>
<label>Ramp limit · MW per step<select id="rate"></select></label>
</div>
<div class="panel">
<div class="notice" id="pair-notice" role="status" aria-atomic="true"><h3 id="diagnosis"></h3><p id="reason"></p></div>
<p id="condition" class="minor"></p>
<div class="results line" id="costs"></div>
<h3 class="line">Generator output in MW</h3>
<p id="load" class="minor"></p>
<div class="legend"><span><i class="swatch q"></i>Q · quota</span><span><i class="swatch s"></i>S · slow</span><span><i class="swatch f"></i>F · flexible</span></div>
<div class="dispatch" id="dispatch"></div>
</div>
<p class="hint">The full horizon solves both hours together. Bound uses future power limits. Plan reserves the energy of the full-horizon solution. The experimental variant also keeps the planned next slow output reachable. Costs cover the whole trajectory and use the same arbitrary currency units.</p>
<details><summary>Generator costs and the ramp condition</summary>
<p id="prices"></p><p id="formula"></p>
<p>In both directions a zero gap is the exact feasibility boundary in the displayed family. Failed rows show only completed dispatch. The independent vertex calculation uses rational arithmetic.</p></details>
</section>
<section id="windows">
<div class="tag">02 &nbsp; Weighted demand and overlap</div>
<h2>Which hour needs a ramp check?</h2>
<p class="lead">At the end of each window, the experimental rule compares its last modelled output with the first planned value outside the window. The next solve can revisit the overlap. Step through a case to see where this check applies.</p>
<div class="fields">
<label>Ramp direction<select id="side"><option value="down">Down</option><option value="up">Up</option></select></label>
<label>Length · horizon · overlap<select id="scenario"></select></label>
</div>
<div class="panel">
<div class="notice"><h3 id="overlap-failure"></h3><p id="overlap-reason"></p></div>
<p class="minor" id="outcome"></p>
<h3 class="line">Windows with the experimental constraint</h3>
<div class="actions">
<span id="position"></span>
<button id="previous" type="button" aria-label="Previous window">Previous</button>
<button id="next" type="button" aria-label="Next window">Next</button>
</div>
<div id="axis" class="axis" aria-hidden="true"></div>
<div class="legend"><span><i class="swatch" style="background:#b7c1cb"></i>Committed</span><span><i class="swatch q"></i>Current window</span><span><i class="swatch" style="background:#eab87f"></i>Planned tail</span></div>
<p id="edge" role="status" aria-atomic="true"></p>
<table>
<caption>Slow generator output in the final schedules (MW)</caption>
<thead><tr><th scope="col">Snapshot</th><th scope="col">Weight</th><th scope="col">Load (MW)</th><th scope="col">Full</th><th scope="col">Plan</th><th scope="col">With constraint</th></tr></thead>
<tbody id="schedule"></tbody></table>
<p class="hint">The blue marks identify snapshots in the selected window. The table shows final recorded values and the completed prefix of the failed run. A dash means the window failed before that output was committed. Load and weight are inputs.</p>
</div>
<details><summary>How the weighted examples differ</summary>
<p>These 38 cases cover horizons of one to six snapshots, including 24 cases with overlap. Objective and energy weights repeat 0.5, 1, 2, 1.5. The ramp limit is per step. The slow unit’s capacity is 1 MW. Its last output must be 0 MW for the down case or 1 MW for the up case.</p>
<p>Each case is constructed to expose a conflict. The counts are evidence of possibility and say nothing about frequency in real systems.</p>
</details>
</section>
<section id="scope">
<div class="tag">03 &nbsp; Scope and checks</div>
<h2>What these cases establish</h2>
<p class="lead">Across the 32 two-snapshot and 38 weighted cases, the unmodified plan failed in 62. All 70 full solves were feasible. The experiment matched the full cost in all 70 cases. HiGHS 1.15.1 and 1.16.1 were checked separately on the same inputs.</p>
<p class="hint">The experiment assumes fixed capacities, one-step ramp limits and unchanged data. It does not handle unit commitment, storage state, changing forecasts or other intertemporal constraints. This is a diagnostic study on a personal fork. It does not modify PyPSA.</p>
</section>
</main>
<footer class="wrap">
<p>Study of <a href="https://github.com/PyPSA/PyPSA/pull/2285">PyPSA PR #2285</a> at <a href="https://github.com/PyPSA/PyPSA/commit/e46ee0d1db4a5c6d7e9f51f64fb30641b21b92aa">e46ee0d</a>. The first solver run supplies the displayed numbers. See README.md for the derivation, cross-checks and source files.</p>
<p>OpenAI Codex prepared the code, analysis, tests and report. No external assets are required.</p>
</footer>
<script type="application/json" id="records">@@MEASUREMENTS@@</script>
<script>
"use strict";
{
const by = id => document.getElementById(id);
const rows = JSON.parse(by("records").textContent);
const show = (id,text) => {by(id).textContent=text;};
const fmt = n => Number(n)===0?"0":Number(n).toLocaleString("en-US",{maximumFractionDigits:8});
const pick = (id) => by(id).value;
function el(tag,text="",kind=""){
  const item=document.createElement(tag);
  item.textContent=text;
  if(kind)item.className=kind;
  return item;
}
function choose(id,pairs,preferred){
  const sel=by(id);
  sel.replaceChildren(...pairs.map(([label,value])=>new Option(label,String(value))));
  if(pairs.some(p=>String(p[1])===String(preferred)))sel.value=String(preferred);
}
const names={full:"Full horizon",bound:"Bound",plan:"Plan",bridge:"Plan + ramp check"};
function selectLimits(){
  const down=pick("direction")==="down";
  const i=by("limit").selectedIndex;
  const levels=[0,.125,.25,.375].map(a=>[fmt(down?a:1-a),a]);
  show("limit-name",down?"Hour 1 maximum · MW":"Hour 1 minimum · MW");
  choose("limit",levels,levels[Math.max(0,i)][1]);
  selectRates();
}
function selectRates(){
  const a=Number(pick("limit"));
  const i=Math.max(0,by("rate").selectedIndex);
  const rates=rows.family.filter(r=>r.case[0]===pick("direction")&&r.case[1]===a)
     .map(r=>[fmt(r.case[2]),r.case[2]]);
  choose("rate",rates,rates[i][1]);
  renderPair();
}
function renderPair(){
  const a=Number(pick("limit")),rate=Number(pick("rate")),side=pick("direction");
  const r=rows.family.find(s=>s.case[0]===side&&s.case[1]===a&&s.case[2]===rate);
  const down=side==="down", load=down?1:2, limit=down?a:1-a;
  const first=r.plan.p[0][1],reachable=first+(down?-rate:rate);
  const margin=down?reachable-limit:limit-reachable;
  const failed=r.plan.status==="infeasible";
  by("pair-notice").classList.toggle("ok",!failed);
  show("diagnosis",failed?"Plan fails in hour 1 · "+fmt(margin)+" MW gap":"Plan succeeds exactly at the ramp limit");
  show("reason","At hour 0 the slow unit produces "+fmt(first)+" MW. It can "+
    (down?"fall only to ":"rise only to ")+fmt(reachable)+" MW at hour 1. Its "+
    (down?"maximum":"minimum")+" then is "+fmt(limit)+" MW.");
  const target=r.plan.plan[1][1],bound=target+(down?rate:-rate);
  show("condition","The experimental check keeps hour 0 slow output "+(down?"at or below ":"at or above ")+
    fmt(bound)+" MW so the unit can reach the planned "+fmt(target)+" MW in hour 1.");
  show("load","Demand is "+load+" MW in both hours. The quota unit can supply "+
    (down?"at most":"at least")+" 1 MWh across the two hours.");
  const figures=[],panels=[];
  for(const [mode,name] of Object.entries(names)){
    const outcome=r[mode],solved=outcome.status==="optimal";
    const stat=el("div","","result"+(solved?(mode==="bridge"?" good":""):" bad"));
    stat.append(el("span",name,"minor"),el("strong",solved?fmt(outcome.cost):"Infeasible"),
      el("small",solved?"Total cost":"No total cost"));
    figures.push(stat);
    const panel=el("div");
    panel.append(el("h3",name));
    for(let t=0;t<2;t++){
      const row=outcome.p[t], slot=el("div","","slot"),bar=el("div","","bar");
      const label=el("span","t = "+t,"tick");
      const track=el("div","",row?"track":"skip");
      track.setAttribute("aria-hidden","true");
      bar.append(label,track);
      slot.append(bar);
      if(row){
        row.forEach((v,i)=>{
          const segment=el("span","",["q","s","f"][i]);
          segment.style.width=(100*v/load)+"%";track.append(segment);
        });
        slot.append(el("div",row.map((v,i)=>["Q","S","F"][i]+" "+fmt(v)).join("  ·  "),"values"));
      }else{
        slot.append(el("div","No feasible dispatch","values stopped"));
      }
      panel.append(slot);
    }
    panels.push(panel);
  }
  by("costs").replaceChildren(...figures);
  by("dispatch").replaceChildren(...panels);
  show("prices",down?
    "The marginal costs per MWh are 1 for quota and 2 for slow. Flexible costs 3 at hour 0 and 10 at hour 1. Each unit has 1 MW of capacity.":
    "This case complements each dispatch about 1 MW. Marginal costs are 10 for quota and 9 for slow. Flexible costs 8 at hour 0 and 1 at hour 1. Each unit has 1 MW of capacity.");
  show("formula","Let a be "+(down?"the second-hour maximum":"one minus the second-hour minimum")+
    " and d the ramp limit, in MW for this one-step comparison. The gap is 1 − 2a − d = 1 − 2 × "+fmt(a)+" − "+fmt(rate)+" = "+fmt(margin)+" MW.");
}
let selected, step=0;
function selectWindows(){
  const items=rows.overlap.filter(r=>r.case[0]===pick("side"));
  const choice=by("scenario").selectedIndex;
  choose("scenario",items.map(({case:[,h,o,n]},i)=>[n+" steps · "+h+" wide · "+o+" shared",i]),choice<0?8:choice);
  renderWindows();
}
function renderWindows(){
  selected=rows.overlap.filter(r=>r.case[0]===pick("side"))[Number(pick("scenario"))];
  step=0;
  const r=selected, [side,h,o,n]=r.case;
  const down=side==="down", [first,last]=r.plan.failed_window;
  const previous=r.plan.p[first-1][1], final=down?0:1;
  const steps=n-first, travel=steps*r.rate, required=Math.abs(previous-final);
  show("overlap-failure","Plan fails on snapshots "+first+"–"+last+" · "+fmt(required-travel)+" MW gap");
  show("overlap-reason","At snapshot "+(first-1)+" the committed slow output is "+fmt(previous)+
    " MW. It must reach "+final+" MW by snapshot "+last+". With "+steps+" remaining "+
    (steps===1?"step":"steps")+" at "+fmt(r.rate)+" MW per step, it can move only "+fmt(travel)+" MW.");
  show("outcome","The full solve and the experimental schedule both cost "+fmt(r.full.cost)+
    ". The rolling run makes "+r.bridge.pre_solves+" planning solve and "+r.bridge.windows.length+
    " window solves. It adds "+r.edges.length+(r.edges.length===1?" boundary constraint.":" boundary constraints."));
  renderStep();
}
function renderStep(){
  const r=selected,windows=r.bridge.windows,w=windows[step];
  const first=w[0],last=w[w.length-1],n=r.case[3];
  by("previous").disabled=step===0;by("next").disabled=step===windows.length-1;
  show("position","Window "+(step+1)+" of "+windows.length+" · snapshots "+first+"–"+last);
  by("axis").style.gridTemplateColumns="repeat("+n+",minmax(0,1fr))";
  by("axis").replaceChildren(...r.demand.map((_,i)=>el("div",String(i),"block "+(i<first?"done":i>last?"tail":"window"))));
  const edge=r.edges.find(e=>e.last===last);
  const text="Snapshots "+first+"–"+last+". ";
  if(edge){
    const down="upper" in edge;
    show("edge",text+"The planned slow output at snapshot "+edge.next+" is "+fmt(edge.target)+
      " MW. Keep output at snapshot "+edge.last+(down?" ≤ ":" ≥ ")+fmt(down?edge.upper:edge.lower)+" MW.");
  }else{
    show("edge",text+"This window includes the final snapshot. There is no unmodelled tail and no extra ramp constraint.");
  }
  const labels=["Weight","Load (MW)","Full","Plan","With constraint"];
  by("schedule").replaceChildren(...r.demand.map((load,i)=>{
    const row=el("tr","",w.includes(i)?"marked":"");
    const time=el("th","t = "+i);
    time.scope="row";row.append(time);
    const plan=r.plan.p[i];
    const values=[r.weights[i],load,r.full.p[i][1],plan?plan[1]:null,r.bridge.p[i][1]];
    values.forEach((v,k)=>{
      const td=el("td",v===null?"—":fmt(v),v===null?"gap":k===4?"same":"");
      td.dataset.label=labels[k];
      row.append(td);
    });
    return row;
  }));
}
by("direction").addEventListener("change",selectLimits);
by("limit").addEventListener("change",selectRates);
by("rate").addEventListener("change",renderPair);
by("side").addEventListener("change",selectWindows);
by("scenario").addEventListener("change",renderWindows);
by("previous").addEventListener("click",()=>{if(step>0){step--;renderStep();}});
by("next").addEventListener("click",()=>{if(step<selected.bridge.windows.length-1){step++;renderStep();}});
selectLimits();selectWindows();
}
</script>
</body>
</html>
