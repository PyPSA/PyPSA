<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>Writing LPF results · PyPSA experiment</title>
<style>
:root{--paper:#f3f5f2;--ink:#142c38;--sub:#475e68;--rule:#cdd8d6;--card:white;--first:#435a78;--second:#006d65;--copper:#953c1c}
*{box-sizing:border-box;overflow-wrap:anywhere}
body{margin:0;background:var(--paper);color:var(--ink);font:1rem/1.55 system-ui,-apple-system,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:70rem;margin:auto;padding:1.6rem 2rem 4rem}
header{padding:.85rem 0 1.5rem}
a{color:var(--second);text-decoration-thickness:1px;text-underline-offset:.2em}
:focus-visible{outline:3px solid #ad441e;outline-offset:3px}
h1,h2,h3,p{margin:0}
h1{font:normal clamp(2.6rem,7vw,4.3rem)/1.03 Georgia,serif;letter-spacing:-.04em;margin:.6rem 0 .8rem}
h2{font-size:1.33rem;line-height:1.25;letter-spacing:-.025em}
h3{font-size:1rem;line-height:1.35}
.lead{max-width:49rem;font-size:1.08rem;color:var(--sub)}
.overline,.stamp{text-transform:uppercase;font-size:.78rem;line-height:1.45;letter-spacing:.11em;font-weight:700}
.overline{color:var(--second)}
.stamp{color:var(--sub)}
.panel{background:var(--card);padding:1.5rem;border:1px solid var(--rule);border-radius:.9rem;margin:0 0 1.15rem}
.top,.row{display:flex;align-items:center;gap:1rem;justify-content:space-between;flex-wrap:wrap}
.top{padding-bottom:1rem;border-bottom:1px solid var(--rule)}
.selectors,.pair,.split,.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1.05rem}
.selectors{margin:1.1rem 0 .75rem}
label{display:block;color:var(--sub);font-weight:650;font-size:.91rem}
button,select{border-radius:.45rem;border:1px solid #819699;background:white;color:var(--ink);font:inherit;font-weight:550;min-height:2.85rem}
select{width:100%;min-width:0;margin-top:.4rem;padding:.65rem 1.7rem .65rem .65rem;text-overflow:ellipsis}
button{cursor:pointer;padding:.5rem .85rem;font-size:.93rem}
button:hover{background:#eaf6ef}
#download{border-color:var(--second);color:var(--second);font-size:.85rem}
.meta,small,footer{font-size:.88rem;color:var(--sub)}
#description{margin:1rem 0 .15rem;font-size:1.09rem;font-weight:700}
.pair{grid-template-columns:minmax(0,1fr) minmax(0,1.8fr);align-items:center;gap:1.75rem;margin:1.25rem 0}
#ratio{font-size:clamp(2.5rem,6vw,3.65rem);letter-spacing:-.04em;font-weight:650;color:var(--second);line-height:1.15;margin:.25rem 0}
#ratio.slower{color:var(--copper)}
#iqr{margin-top:.2rem}
#fraction{font-size:.92rem;color:var(--sub)}
.track{height:.94rem;background:#eef2f3;border-radius:.25rem;overflow:hidden;margin:.45rem 0 1.1rem}
.fill{height:100%;background:var(--first);min-width:1px}
#rightbar{background:var(--second)}
.graph .row{gap:.25rem;font-size:.94rem}
.graph{padding-top:.85rem}
#context{border-left:4px solid #7aaca0;background:#edf6f3;padding:.82rem 1rem;margin:1rem 0 1.1rem;font-size:.95rem}
#context p+p{margin-top:.4rem}
summary{font-weight:650;cursor:pointer;color:var(--second);padding:.65rem 0;min-height:2.8rem}
.twrap{max-width:100%;overflow:auto;margin-top:.35rem}
table{width:100%;border-collapse:collapse;font-size:.89rem}
th,td{padding:.58rem .6rem;text-align:right;border-bottom:1px solid var(--rule);white-space:nowrap;vertical-align:top}
th{text-align:right;font-weight:650}
thead th{color:var(--sub);font-size:.83rem;background:#f4f6f5}
th:first-child,td:first-child{text-align:left;padding-left:.4rem}
strong em{color:var(--second);font-style:normal}
.btns{display:flex;gap:.4rem;flex-wrap:wrap}
.split .panel{min-width:0}
.split p,.panel>p:not(.meta),footer p{margin:.65rem 0}
.grid{grid-template-columns:repeat(auto-fit,minmax(min(100%,10rem),1fr));gap:.65rem;margin:1rem 0}
.grid div{padding:.8rem;background:#edf4f3;border-radius:.45rem}
.grid b{display:block;font-size:1.35rem;color:var(--second);letter-spacing:-.025em}
.grid span{font-size:.88rem;color:var(--sub)}
footer{border-top:1px solid var(--rule);padding:1.1rem 0}
code{font-size:.92em;white-space:normal}
#caseLabel{max-width:100%}
@media(max-width:52rem){.split{grid-template-columns:1fr;gap:0}.pair{grid-template-columns:1fr;gap:.4rem}.selectors{grid-template-columns:1fr;gap:.65rem}.graph{padding-top:0}main{padding:1rem}.panel{padding:1.25rem}.top{gap:.6rem}}
@media(max-width:30rem){main{padding:.78rem}.panel{padding:.95rem}.row{gap:.55rem}.top{gap:.5rem}.graph .row{gap:.2rem}header{padding:.6rem 0 1rem}.grid{gap:.5rem}button{padding:.5rem .6rem}h1{font-size:2.38rem}.meta,small{font-size:.88rem}}
@media print{main{padding:0}button,.selectors{display:none}.panel{break-inside:avoid;border-radius:0}.twrap{overflow:visible}table{font-size:.72rem}th,td{white-space:normal}}
</style>
</head>
<body>
<main>
<header>
<div class="top"><span class="overline">PyPSA &nbsp; / &nbsp; Linear power flow</span><span class="stamp">31 December 2026</span></div>
<h1>Writing LPF results</h1>
<p class="lead">Two changes affect how pandas writes power flow results. One changes the bus injection values to an array. The other selects all rows with a slice when the requested snapshots exactly match a multi-period index in order.</p>
</header>
<noscript><p>Open README.md for the study and data/summary.json for the numerical results. Interactive controls require JavaScript.</p></noscript>
<section class="panel" aria-labelledby="bench">
<div class="row"><h2 id="bench">Paired measurements</h2><button type="button" id="download">Export all pairs · CSV</button></div>
<div class="selectors">
<div><label for="group">Experiment</label><select id="group"></select></div>
<div id="caseLabel"><label for="scenario">Buses × snapshots and selection</label><select id="scenario"></select></div>
</div>
<div class="row">
<p class="meta" id="environment"></p>
<div class="btns"><button type="button" id="prev" aria-label="Previous case">Previous</button><button type="button" id="next" aria-label="Next case">Next</button></div>
</div>
<div aria-live="polite" aria-atomic="true">
<p id="description"></p><p class="meta" id="method"></p>
<div class="pair">
<div><div class="stamp">Paired speed ratio</div><p id="ratio"></p><p id="fraction"></p><p class="meta" id="iqr"></p></div>
<div class="graph">
<div class="row"><strong id="left"></strong><span id="before"></span></div>
<div class="track" aria-hidden="true"><div class="fill" id="leftbar"></div></div>
<div class="row"><strong id="right"></strong><span id="after"></span></div>
<div class="track" aria-hidden="true"><div class="fill" id="rightbar"></div></div>
<small>Bar length shows the median elapsed time. Shorter is faster.</small>
</div></div>
</div>
<div id="context"><p id="effect"></p><p id="calls"></p></div>
<details id="raw"><summary id="rawLabel">View individual runs</summary>
<div class="twrap" tabindex="0" role="region" aria-label="Individual timing pairs"><table><thead><tr><th>Run</th><th>First</th><th id="rawLeft">Baseline</th><th id="rawRight">Candidate</th><th>Ratio</th></tr></thead><tbody id="rows"></tbody></table></div>
</details>
<p class="meta">Each ratio divides baseline time by candidate time within a pair. The middle 50% spans the first and third quartiles. A ratio below 1 means the candidate took longer. The median of ratios can differ from the ratio of medians.</p>
</section>
<section class="panel" aria-labelledby="again">
<h2 id="again">Repeat measurements on unchanged paths</h2>
<p>Two unmodified processes and one with the standalone patch ran in sequence, with all six orders equally represented. The middle column compares the mean of both baseline times with the candidate in each triplet. The last column compares the two baselines to show timing variability.</p>
<div class="twrap" role="region" tabindex="0" aria-label="Control experiment"><table><thead><tr><th>Network</th><th>Triplets</th><th>Patch ratio · middle 50%</th><th>Baseline ratio · middle 50%</th></tr></thead><tbody id="controls"></tbody></table></div>
</section>
<div class="split">
<section class="panel" aria-labelledby="why">
<h2 id="why">What did pandas do?</h2>
<p>We counted single-column writes across seven LPF outputs separately from timing. The network has 250 buses and one slack generator.</p>
<div class="twrap" tabindex="0" role="region" aria-label="Single-column calls by selection"><table><thead><tr><th>Variant</th><th>Hourly</th><th>Periods</th><th>Subset</th><th>Reverse</th></tr></thead><tbody id="trace"></tbody></table></div>
<p class="meta">An explicit MultiIndex can trigger single-column assignment even with an array. A full slice is only used when every requested row is present in the same order. Subsets and reversed selections retain label lookup.</p>
</section>
<section class="panel" aria-labelledby="coverage">
<h2 id="coverage">What stayed equal?</h2>
<div class="grid" id="metrics"></div>
<p id="checks"></p><p class="meta">The four unscheduled links in the AC/DC example explain the missing entries. A separate run provides explicit schedules. The tests also check untouched rows and compare radial networks with analytically derived results.</p>
</section>
</div>
<section class="panel" aria-labelledby="interpret">
<h2 id="interpret">How to read these results</h2>
<p><strong>Original and array.</strong> The array experiment follows <a href="https://github.com/PyPSA/PyPSA/issues/2330">DionEngels’ proposal in #2330</a>. It removes implicit alignment at a single assignment. The checks require the order of the values to match both selected axes.</p>
<p><strong>Full slice.</strong> The <a href="https://github.com/Hezhaoqi/PyPSA/commit/f3aedcb9df47e8d62098c6ba57e2fa7914306165">independent patch</a> retains the labelled injection frame. The combined experiment measures the extra effect of selecting complete periods after applying the array change.</p>
<p><strong>Scope.</strong> These are synthetic rings with chords, measured on a shared Linux x86-64 host. Timing workers shared one logical CPU and ran sequentially. Runs alternate order. The recorded values describe this workload and environment. They cannot predict another network’s latency or peak memory use.</p>
</section>
<footer><p>Prepared and tested with OpenAI Codex. The source, patches and raw measurements are in the accompanying archive. The report works offline. Project links open GitHub.</p><p>Use <code>python -B audit.py</code> from the archive directory to verify the report data.</p></footer>
</main>
<script type="application/json" id="measurements">@@MEASUREMENTS@@</script>
<script>
'use strict';
const byId = id => document.getElementById(id);
const data = JSON.parse(byId('measurements').textContent);
const group = byId('group'), scenario = byId('scenario');
const number = (x,digits=0) => x.toLocaleString('en-US',{minimumFractionDigits:digits,maximumFractionDigits:digits});
const speed = x => number(x,2)+'×';
const durations = ms => number(ms,2)+' ms';
const set = (id,text) => byId(id).textContent = text;
const generator = {one:'one generator',middle:'slack at midpoint',all:'one per bus',none:'no generators'};
const selection = {warm:'all rows',full:'all rows with setup',partial:'every other row',reversed:'reversed order',fragmented:'fragmented output',sub:'subnetwork call'};
const kinds = {hour:'hourly',period:'two periods'};
const title = ([size,time,density,mode,kind]) => number(size)+' buses · '+time+' snapshots · '+kinds[kind]+' · '+generator[density]+' · '+selection[mode];
function shortTitle([size,time,density,mode,kind],group){
  const keys=[number(size)+' × '+time];
  if(group.entries.some(r=>r.case[4]!==kind))keys.push(kind==='hour'?'hourly':'periods');
  if(density!=='one')keys.push(({all:'all generators',middle:'midpoint',none:'no generator'})[density]);
  if(mode!=='warm')keys.push(({full:'with setup',partial:'subset',reversed:'reversed',fragmented:'split output',sub:'subnetwork'})[mode]);
  return keys.join(' · ');
}
const option = (select,name) => select.add(new Option(name,String(select.options.length)));
const insert = (table,values) => {
  const row=document.createElement('tr');
  for(const [i,value] of values.entries()){
    const el=document.createElement(i===0?'th':'td');
    if(i===0)el.scope='row';
    el.textContent=value;
    row.append(el);
  }
  byId(table).append(row);
};
function render(){
  const g=data.groups[group.selectedIndex], k=scenario.selectedIndex, item=g.entries[k];
  const [size,steps,density,mode,kind]=item.case;
  set('environment','PyPSA '+g.pypsa+' · pandas '+g.stack[0]+' · NumPy '+g.stack[1]);
  set('description',title(item.case));
  const method=mode==='full'?'Includes network preprocessing.':'After one snapshot of setup, with skip_pre=True.';
  set('method',method+' Case '+(k+1)+' of '+g.entries.length+'.');
  set('ratio',speed(item.paired_median));
  byId('ratio').classList.toggle('slower',item.paired_median<1);
  set('fraction',g.candidate+' faster in '+item.faster_pairs+' of '+item.pairs+' pairs');
  set('iqr','Middle 50% · '+item.paired_iqr.map(speed).join(' to '));
  set('left',g.baseline);set('right',g.candidate);
  set('before',durations(item.base_ms));set('after',durations(item.candidate_ms));
  const max=Math.max(item.base_ms,item.candidate_ms);
  byId('leftbar').style.width=100*item.base_ms/max+'%';
  byId('rightbar').style.width=100*item.candidate_ms/max+'%';
  const arrayOnly=g.candidate==='Array', sliced=kind==='period'&&!['partial','reversed'].includes(mode);
  set('effect',arrayOnly?'Only the bus injection assignment changes. Other LPF writes keep their original selectors.':sliced?'This selection covers the complete output index in order. The slice can be used for each matching result frame.':'This selection keeps label lookup. Timing differences here help check the cost of the guard.');
  set('calls',item.writes?'Single-column calls for the bus injection assignment in a separate trace · '+number(item.writes.base.single_column_calls)+' → '+number(item.writes.candidate.single_column_calls)+'.':'No per-column trace was collected for this timing series.');
  if(item.writes&&sliced&&g.candidate==='Full slice'&&item.writes.base.single_column_calls===item.writes.candidate.single_column_calls){
    byId('calls').append(' This count covers only bus injections. Other outputs, including line flows, can still avoid per-column writes. See the seven-output trace below.');
  }
  set('rawLabel','Inspect '+item.pairs+' individual timing pairs');
  set('rawLeft',g.baseline); set('rawRight',g.candidate); byId('rows').replaceChildren();
  item.raw.forEach(([first,left,right],i)=>insert('rows',[i+1,first==='base'?g.baseline:g.candidate,durations(left/1e6),durations(right/1e6),speed(left/right)]));
}
function choose(index=0){
  scenario.replaceChildren();
  const selectionGroup=data.groups[group.selectedIndex];
  selectionGroup.entries.forEach(row=>option(scenario,shortTitle(row.case,selectionGroup)));
  scenario.selectedIndex=index;render();
}
function move(d){
  scenario.selectedIndex=(scenario.selectedIndex+d+scenario.length)%scenario.length;
  render();
}
data.groups.forEach(g=>option(group,g.title));
group.addEventListener('change',()=>choose());scenario.addEventListener('change',render);
byId('prev').addEventListener('click',()=>move(-1));byId('next').addEventListener('click',()=>move(1));
choose(2);
const interval=q=>speed(q[1])+' · '+speed(q[0])+' to '+speed(q[2]);
for(const r of data.controls)insert('controls',[title(r.case),r.trials,interval(r.speed_quartiles),interval(r.control_quartiles)]);
for(const [key,name] of [['base','Original'],['alt','Array'],['alone','Full slice'],['rows','Both']]){
  const row=data.traces[key];insert('trace',[name,...['plain','period','subset','reversed'].map(k=>number(row[k]))]);
}
const checks=Object.values(data.checks), first=checks[0];
for(const [value,what] of [[data.pairs,'timed pairs'],[data.caseCount,'timing cases'],[checks.length,'correctness comparisons'],[first.cases,'cases per comparison']]){
  const el=document.createElement('div'),v=document.createElement('b'),label=document.createElement('span');
  v.textContent=number(value);label.textContent=what;el.append(v,label);byId('metrics').append(el);
}
set('checks','Each comparison matched '+number(first.frames)+' nonempty frames and '+number(first.cells)+' cells, including '+number(first.missing_cells)+' expected missing entries. Checks cover ordered labels, dtypes and numeric bits.');
function csv(){
  const rows=[['experiment','baseline','candidate','pandas','numpy','buses','snapshots','generators','selection','index','trial','first','baseline_ns','candidate_ns','speed_ratio']];
  data.groups.forEach(g=>g.entries.forEach(e=>e.raw.forEach(([order,t,u],i)=>rows.push([g.key,g.baseline,g.candidate,...g.stack,...e.case,i+1,order,t,u,t/u]))));
  return rows.map(r=>r.join(',')).join('\r\n')+'\r\n';
}
byId('download').addEventListener('click',()=>{
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob([csv()],{type:'text/csv;charset=utf-8'}));
  link.download='pypsa-lpf-pairs.csv';document.body.append(link);link.click();link.remove();
  setTimeout(()=>URL.revokeObjectURL(link.href),2000);
});
</script>
</body>
</html>
