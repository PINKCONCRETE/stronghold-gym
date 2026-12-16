"use strict";
(() => {
const $ = id => document.getElementById(id);
const data = window.BENCH;
const fmt = (x, digits = 1) => x.toLocaleString("en-US", { maximumFractionDigits: digits });
const pct = n => (n * 100).toFixed(2) + "%";
const num = n => String(n).padStart(2, "0");
const esc = x => String(x).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
const pressed = bool => `aria-pressed="${bool}"`;
const unitName = i => String.fromCharCode(i + 65);
const number = (n, max = Number.MAX_SAFE_INTEGER) => Number.isSafeInteger(n) && n >= 0 && n <= max;
const quick = "uv run --no-sync ";
const verify = quick + "python arena/team.py --verify ";
const run = quick + "python arena/team.py --policy custom ";
const commands = {
  setup: [
    "git clone --recurse-submodules https://github.com/PINKCONCRETE/stronghold-gym.git",
    "cd stronghold-gym",
    "npm ci --prefix third_party/stronghold-protocol --omit=dev --ignore-scripts",
    "uv sync --locked --python 3.11 --extra sim --extra data --extra dev",
    "uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu",
    "uv pip install tensorboard"
  ].join("\n"),
  test: run + "--smoke --out runs/smoke.jsonl",
  run: run + "--out runs/open32.jsonl",
  check: verify + "runs/open32.jsonl"
};
function showCode(id, cmd) {
  $(id).innerHTML = `<div class="codebox"><pre><code>${esc(cmd)}</code></pre><button class="copy" type="button">复制命令</button></div>`;
  const button = $(id).querySelector("button");
  button.onclick = async () => {
    try { await navigator.clipboard.writeText(cmd); button.textContent = "已复制"; }
    catch {
      const range = document.createRange();
      range.selectNodeContents($(id).querySelector("code"));
      const sel = window.getSelection();
      sel.removeAllRanges(); sel.addRange(range);
      button.textContent = "请手动复制";
    }
    setTimeout(() => button.textContent = "复制命令", 1800);
  };
}
$("snippet").onchange = () => showCode("terminal", commands[$("snippet").value]);
$("snippet").onchange();

// Draw the actual 9 × 4 slot coordinates, projected onto two fixed axes.
function diagram(id, t, selected, direction = null, gone = -1) {
  const hero = id === "banner";
  const project = slot => [209 + 56 * (slot % 9) - 45 * Math.floor(slot/9),
                            77 + 14 * (slot % 9) + 32 * Math.floor(slot/9)];
  const defs = `<defs>
    <linearGradient id="${id}tile" x1="0" x2="1" y1="0" y2="1"><stop stop-color="#3a525a"/><stop offset="1" stop-color="#1e2d35"/></linearGradient>
    <linearGradient id="${id}wall" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#18282f"/><stop offset="1" stop-color="#0b1419"/></linearGradient>
    <linearGradient id="${id}beam" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#bcff51" stop-opacity="0"/><stop offset="1" stop-color="#bcff51" stop-opacity=".44"/></linearGradient>
    <radialGradient id="${id}glow"><stop stop-color="#bdff51" stop-opacity=".55"/><stop offset="1" stop-color="#bdff51" stop-opacity="0"/></radialGradient>
    <filter id="${id}shadow" x="-40%" width="180%" y="-60%" height="230%"><feGaussianBlur stdDeviation="12"/></filter>
  </defs>`;
  let ground = `<path d="M202 78 706 204 528 332 22 206Z" fill="#01070a" opacity=".85" filter="url(#${id}shadow)"/>
    <path d="M202 42 730 174 540 315 12 182Z" stroke="#4b6769" stroke-opacity=".5" stroke-dasharray="4 8" fill="none"/>`;
  const unitSlots = t.units.map(u => u.slot);
  const slots = Array.from({length:36}, (_,i) => i).sort((a,b) => project(a)[1] - project(b)[1]);
  let tokens = "";
  for (const i of slots) {
    const [x, y] = project(i), n = unitSlots.indexOf(i);
    const on = n === selected && n >= 0, usable = t.layout[i] !== "-", high = t.layout[i] === "r";
    const top = on ? "#7ba845" : high ? "#51476c" : usable ? `url(#${id}tile)` : "#152127";
    const border = on ? "#d2ff89" : high ? "#8479a3" : usable ? "#50646d" : "#2c3e46";
    const h = high ? 9 : 0;
    ground += `<g transform="translate(${x} ${y-h})">
      <path d="M-49 9 5 22 5 ${38+h} -49 ${25+h}Z" fill="url(#${id}wall)" stroke="#28383d"/>
      <path d="M5 22 49 -9 49 ${7+h} 5 ${38+h}Z" fill="#0e1a20" stroke="#1c2d34"/>
      <path d="M-49 9 -5 -22 49 -9 5 22Z" fill="${top}" stroke="${border}" stroke-width="1.35"/>
      ${!usable ? '<path d="M-6 0H6M0 -3V3" stroke="#486067" opacity=".68"/>' : '<path d="M-37 8 -7 -14 35 -6" stroke="#e7ffff" stroke-width=".8" fill="none" opacity=".12"/>'}
      ${i>=27 ? '<path d="M-42 16 -25 20" stroke="#5d7983"/>' : ""}
    </g>`;
    if (n < 0 || n === gone) continue;
    const u = t.units[n];
    const light = on ? "#c7ff66" : u.gold ? "#c6afff" : "#b8dedc";
    const side = on ? "#51791c" : u.gold ? "#6e5a93" : "#52717c";
    const front = on ? "#90d235" : u.gold ? "#9985cb" : "#83a9b0";
    const grad = on ? "#f0ffca" : u.gold ? "#efe7ff" : "#d9f1f5";
    const rot = {right:19, left:199, up:-44, down:136}[on && direction ? direction : u.direction];
    tokens += `<g transform="translate(${x} ${y-h})">
      ${on ? `<ellipse rx="94" ry="54" fill="url(#${id}glow)"/>
        <path d="M-33 2 -26 -82 H26 L33 2Z" fill="url(#${id}beam)"/>
        <path d="M-29 -5 V-60 M28 2 V-68 M-14 -32V-77" stroke="url(#${id}beam)" stroke-width="1.5"/>` : ""}
      <ellipse cy="1" rx="34" ry="15.5" fill="#081114" stroke="${light}" stroke-width="${on?2:1}"/>
      <ellipse cy="-3" rx="29" ry="12" fill="#23313b" stroke="${side}" stroke-width="3"/>
      <path d="M-19 -32 -16 -4 2 3 2 -27Z" fill="${front}"/>
      <path d="M2 -27 2 3 17 -5 20 -33Z" fill="${side}"/>
      <path d="M-19 -31 -17 -22 2 -16 18 -22 20 -31Z" fill="#0a131b" opacity=".47"/>
      <path d="M-22 -37 -9 -46 10 -46 22 -37 18 -25 2 -20 -17 -25Z" fill="${light}" stroke="${grad}" stroke-width="1.6"/>
      <text x="0" y="-26" style="font:800 21px Arial,sans-serif" text-anchor="middle" fill="#0b1419">${unitName(n)}</text>
      <g transform="scale(1 .74) rotate(${rot})"><path d="M31 -9 51 0 31 9 35 0Z" stroke="#0a191e" stroke-width="1.5" fill="${light}"/></g>
    </g>`;
  }
  const label = t.units.map((u,i) => unitName(i)+" "+u.name+" 在格 "+u.slot+(i===gone?" 已撤回":i===selected?" 已选择":"")).join("，");
  $(id).innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 740 348" role="img" aria-label="${esc(label)}">${defs}${ground}${tokens}</svg>`;
}
diagram("banner", data.tasks.r14_equip, 7);
const glyph = id => {
  const path = {scan:"M3 5h18M3 12h12M3 19h7",center:"M12 2v20M2 12h20M6 6h12v12H6z",tiny:"M3 15l5-7 5 9 7-13M3 20h18",local:"M4 4h16v16H4zM8 12h8M12 8v8"}[id];
  return `<span class="glyph ${id}"><svg width="23" height="23" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" aria-hidden="true"><path d="${path}"/></svg></span>`;
};

const panels=data.panels;
const sum=a=>a.reduce((s,x)=>s+x,0);
const mean=a=>a.length?sum(a)/a.length:null;
const med=a=>{a=a.filter(Number.isFinite).sort((x,y)=>x-y);return a.length?(a[Math.floor(a.length/2)]+a[Math.floor((a.length-1)/2)])/2:null;};
const ratio=x=>x==null?"—":pct(x);
const value=x=>x==null?"—":fmt(x,2);
const secs=x=>x==null?"—":fmt(x,2)+" s";
const charts={
  team:{groups:["team64","team32"],cols:[["团队通关","win",ratio],["四席到场","all",ratio],["全员通关","clean",ratio]]},
  solo:{groups:["alphadev","alphagym","solo64"],cols:[["主 Boss","win",ratio],["主战到场","reach",ratio],["隐秘核心","hidden",ratio]]},
  broadcast:{groups:["mix","expert","vanilla"],cols:[["平均占比","share",ratio],["独占第一","lead",value],["有输出","positive",ratio]]},
  efficiency:{groups:["alphadev","alphagym"],cols:[["主战击杀率","win",ratio],["击杀中位","time",secs],["隐秘中位","htime",secs]]},
  layers:{groups:["team32","alphadev","alphagym"],cols:[["主战中位","layers",value],["主战到场","reach",ratio],["最高层数","peak",value]]}
};
const config={
  team64:["四席研究组 · 64 局","ABYSS 历史复测 · 同组开局",
    "每支队伍独立决策四个席位。原生规则与网络使用的观察接口和计算预算不同，开启预演会增加推理耗时。",
    "研究记录按原始清单逐局核对。到场指进入主 Boss，全员通关还要求四席都存活。","team64"],
  team32:["Open 32 · 四席自控","终极模拟 · 公开动作可复放",
    "从第 1 回合开始，四席各用一份独立策略。可上传本地 JSONL 到浏览器预览，文件不会离开设备。",
    "公开开发集，使用固定的 Node 裁判 f25db976。两条简单规则是接入示例，均已逐步复验。",null],
  alphadev:["AlphaArk · 作者指定版","单人规程 20 · 8772b8fc",
    "本项目在 AlphaArk 指定的规则版本复测完整模型。所有 100 个开局均计入，原项目与本项目独立。",
    "这是指定版本下的模拟成绩。不能外推到其他版本、多人对局或实机。","alpha-dev"],
  alphagym:["AlphaArk · Gym 版","单人规程 20 · f25db976",
    "同一套 AlphaArk 模型，在 Gym 固定裁判上独立复测。切换组别可查看作者指定版。",
    "两个裁判的机制存在差异，仅作同策略跨版本复测。","alpha-gym"],
  solo64:["历史单人适配 · 64 局","单人 20 难 · confirmC",
    "叙拉古和维多利亚来自 bluenight258 的 v8.0-2.8.01 单人 ONNX。这里测的是我们做的动作与观测适配，原项目完整部署逻辑没有接入。",
    "领袖、辅助、早期裁判倍率和动作空间都有差异。这组数据只评价当时的适配方案，不能作为原项目胜率。","solo64"],
  mix:["四策略混编","64 局 · 每席各 16 局"],
  expert:["四种原生策略 · 开预演","64 局 · 每席各 16 局"],
  vanilla:["四种原生策略 · 关预演","64 局 · 每席各 16 局"]
};
const fieldNames={coverage:"Coverage",neural_stock:"Neural Stock",student:"Student",market_repeat:"Market Repeat",legacy:"Legacy",adaptive:"Adaptive",ioleta:"Ioleta","ioleta-adaptive":"Ioleta Adaptive"};
const allMetric={win:"通关",all:"全员到场",clean:"全员通关",share:"占比",lead:"独占第一",positive:"有输出",hidden:"隐秘核心",time:"击杀秒数",htime:"隐秘击杀秒数",layers:"生效层数",peak:"最高层数",reach:"主战到场"};
const outOf=(games,fn)=>games.filter(fn).length/games.length;
let view="team", group="team64", current=null, local=null, rows=[], idx=0;
function metrics(e){
  const g=e.games, layers=g.map(x=>x.layers).filter(Number.isFinite);
  return {...e,win:outOf(g,x=>x.win),reach:outOf(g,x=>x.reach>0),all:outOf(g,x=>x.reach===4),
    clean:outOf(g,x=>x.win&&x.alive===4),hidden:g.some(x=>x.hidden!=null)?outOf(g,x=>x.hidden):null,
    time:med(g.map(x=>x.seconds)),htime:med(g.map(x=>x.hiddenTime)),layers:med(layers),peak:layers.length?Math.max(...layers):null,
    share:mean(g.map(x=>x.share??0)),positive:outOf(g,x=>x.own>0),lead:g.filter(x=>x.lead).length};
}
function broadcast(key){
  const team=panels.team64.entries.find(e=>e.id===key);
  return team.games[0].order.map(id=>{
    const games=team.games.map(g=>{
      const slot=g.order.indexOf(id),own=g.damage[slot],total=sum(g.damage);
      const others=g.damage.filter((_,i)=>i!==slot),rival=Math.max(...others);
      return {...g,slot,own,total,share:total?own/total:0,lead:rival>0&&own>rival};
    });
    return {id,name:fieldNames[id],kind:"四席轮换",games,note:"同一组内每种策略每局只控制一个位置，四种策略一起上场。"};
  });
}
function success(g){
  return view==="broadcast"?g.lead:view==="layers"?g.reach>0:g.win;
}
function hover(g){
  return `开局 ${g.seed} · ${g.win?"通关":"未通关"}`+(view==="broadcast"?` · ${g.slot+1} 号位 · 占比 ${pct(g.share)}`:view==="team"?` · ${g.reach} 人到场`: ` · ${g.reach?"到场":"未到场"}`)+(g.layers!=null?` · ${g.layers} 层`:"");
}
function bars(e,big){
  return e.games.map((g,i)=>`<button title="${hover(g)}" aria-label="${hover(g)}" class="${success(g)?"yes":""} ${big&&i===idx?"active":""}" data-i="${i}" ${big?pressed(i===idx):'tabindex="-1"'}>${big?num(i+1):""}</button>`).join("");
}
function choose(v){
  view=v;current=null;
  const groups=charts[v].groups.filter(k=>panels[k]||v==="broadcast");
  $("group").innerHTML=groups.map(k=>`<option value="${k}">${config[k][0]}</option>`).join("");
  group=groups[0];
  $("sort").innerHTML=charts[v].cols.map(([name,k])=>`<option value="${k}">${name}</option>`).join("");
  document.querySelectorAll("[data-view]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.view===view));
  paint();
}
function paint(){
  const isRadio=view==="broadcast",c=config[group],order=$("sort").value;
  const club=isRadio?broadcast(group):panels[group].entries;
  const cfg=charts[view], len=club[0].games.length;
  const lower=order==="time"||order==="htime";
  rows=club.map(metrics).sort((a,b)=>a[order]==null?1:b[order]==null?-1:lower?a[order]-b[order]:b[order]-a[order]);
  const offer=group==="team32"&&view==="team";
  $("import").hidden=!offer;
  if(local&&offer)rows.push(metrics(local));
  $("summary").textContent=c[1]+" · 每项 "+len+" 局";
  $("explain").textContent=isRadio?"四种策略同场轮换。按全样本平均 Boss 伤害占比排序。至少两席有输出且本席严格最高，才计一次独占第一。":view==="layers"?"以主 Boss 开战时的生效层数结算。四人取全队之和，单人取个人层数。只计算实际到场的局。":view==="efficiency"?"战斗时间按评测程序折算为秒，越短越快。仅对成功击杀的局取中位数，通关率仍以全部开局为分母。":c[2];
  $("caution").textContent=isRadio?"历史记录按四席结算伤害统计，可能含后续隐藏阶段。零伤害局占比计 0。":c[3];
  const legend=isRadio?["独占第一","其余对局"]:view==="layers"?["到场","未到场"]:["通关","未通关"];
  $("legend").innerHTML=`<span><i class="yes"></i>${legend[0]}</span><span><i></i>${legend[1]}</span>`;
  const src=isRadio?"team64":c[4], project=panels[group]?.external;
  $("source").innerHTML=(project?`<a class="link" href="${project}">模型出处</a>　`:"")+(src?`<a class="link" href="archive/${src}.json" download>下载数值记录</a>`:'<a class="link" href="#enter">提交四席策略</a>');
  $("columns").innerHTML=`<tr><th>名次</th><th>策略</th>${cfg.cols.map(([name,k])=>`<th class="${k===order?"lit":""}">${name}</th>`).join("")}<th class="stripcol">逐局结果</th></tr>`;
  $("rankingRows").innerHTML=rows.map((e,i)=>{
    const rank=e.id==="local"||e[order]==null?0:1+rows.findIndex(t=>t[order]===e[order]);
    const cols=cfg.cols.map(([name,k,f])=>{
      const x=e[k],isRate=f===ratio;
      return `<td class="metric ${k===order?"lit":""}">${f(x)}${x===null?"":isRate?`<small>${Math.round(x*len)}/${len}</small>`:k==="lead"?`<small>共 ${len} 局</small>`:""}</td>`;
    }).join("");
    return `<tr data-id="${e.id}" class="${rank===1?"first":""} ${current===e.id?"on":""}"><td class="rank">${rank?num(rank):"—"}</td><td><button class="policy" aria-expanded="${current===e.id}" aria-controls="details">${glyph(["scan","center","tiny"][i%3])}<span>${esc(e.name)}<small>${esc(e.kind)}</small></span></button></td>${cols}<td><div class="strip n${len}">${bars(e,false)}</div></td></tr>`;
  }).join("");
  $("feedback").hidden=!offer;
  detail();
}

function detail(){
  const e=rows.find(t=>t.id===current);
  if(!e){$("details").replaceChildren();return;}
  const g=e.games[idx], n=e.games.length;
  const head=view==="broadcast"?`独占第一 ${e.lead} / ${n} 局，平均占比 ${ratio(e.share)}。`:`主战到场 ${Math.round(e.reach*n)} 局，主 Boss 通关 ${Math.round(e.win*n)} 局。`;
  $("details").innerHTML=`<div class="rowflex"><h3>${esc(e.name)}</h3><button class="link" id="closeDetails">收起</button></div>
    <p>${esc(e.note)}${head}</p>
    <div class="squares">${bars(e,true)}</div>
    <div class="rowflex"><b>第 ${num(idx+1)} 局 · 逐项对照</b><span class="mono">SEED ${g.seed}</span></div>
    <div class="comparison">${rows.map(t=>{
      const x=t.games[idx];
      let info=view==="broadcast"?`${x.slot+1} 号位 · 个人占比 ${ratio(x.share)}<span>${fmt(x.own)} / ${fmt(x.total)} 伤害</span>`:
       `${x.win?"主 Boss 通关":"主 Boss 未通关"}<span>${view==="team"||group==="team32"?x.reach+" 人到场 · "+x.alive+" 人存活":x.reach?"主战到场":"未到场"}</span>`;
      if(x.seconds!=null)info+=`<span>主战 ${secs(x.seconds)} · 隐秘 ${secs(x.hiddenTime)}</span>`;
      if(x.layers!=null)info+=`<span>主战生效层数 ${x.layers}</span>`;
      if(x.damage && view!=="broadcast") info+=`<span>结算伤害 ${fmt(sum(x.damage))}</span>`;
      return `<div><b>${esc(t.name)}</b>${info}</div>`;
    }).join("")}</div>
    ${group==="team32" && e.id!=="local"?`<div class="idline"><a class="link" href="results/team-${e.id}.jsonl" download>下载 32 局动作记录</a></div><div id="recheck"></div>`:""}`;
  if($("recheck"))showCode("recheck",verify+"arena/web/results/team-"+e.id+".jsonl");
  $("closeDetails").onclick=()=>{current=null;paint()};
  $("details").querySelector(".squares").onclick=ev=>{
    const b=ev.target.closest("[data-i]");if(!b)return;
    idx=Number(b.dataset.i);detail();
    if(ev.detail===0)$("details").querySelector(".active").focus({preventScroll:true});
  };
}
$("rankingRows").onclick=ev=>{
  const tr=ev.target.closest("tr");if(!tr)return;
  const key=tr.dataset.id,b=ev.target.closest("[data-i]");
  const e=rows.find(t=>t.id===key);
  idx=b?Number(b.dataset.i):Math.max(0,e.games.findIndex(success));
  current=!b&&key===current?null:key;
  paint();
  if(ev.detail===0) $("rankingRows").querySelector('[data-id="'+key+'"] .policy').focus({preventScroll:true});
  if(current&&$("details").getBoundingClientRect().top>window.innerHeight-120)$("details").scrollIntoView({block:"nearest"});
};
$("sort").onchange=paint;
$("group").onchange=()=>{current=null;group=$("group").value;paint();};
$("division").onclick=ev=>{const b=ev.target.closest("[data-view]");if(b)choose(b.dataset.view);};
async function loadLocal(file){
  if(!file)return;
  try{
    if(file.size>16*1024*1024)throw Error();
    const records=(await file.text()).trim().split(/\r?\n/).map(s=>JSON.parse(s)).sort((a,b)=>a.seed-b.seed);
    if(records.length!==32)throw Error();
    const games=records.map((x,i)=>{
      if(x.protocol!=="open32-team-v1"||x.seed!==data.start+i||x.rules!==data.rules||x.encoding!==data.encoding
        ||JSON.stringify(x.controlled_seats)!=="[0,1,2,3]" || typeof x.victory!=="boolean" || x.seats.length!==4
        || !Array.isArray(x.actions)||!x.actions.length||x.actions.length>16384
        || !x.actions.every(a=>Array.isArray(a)&&a.length===4&&number(a[0],3)&&number(a[1],127)&&number(a[2],35)&&number(a[3],3))
        || !x.seats.every(s=>typeof s.alive==="boolean"&&number(s.damage)) || !Array.isArray(x.phases))throw Error();
      const start=x.phases.find(p=>p.kind==="boss");
      if(start && (!Array.isArray(start.active)||start.active.length!==4||!number(start.gate)||!start.active.every(v=>v===null||number(v))))throw Error();
      return {seed:x.seed,win:x.victory,reach:start?start.active.filter(n=>n!==null).length:0,alive:x.seats.filter(s=>s.alive).length,
        damage:x.seats.map(s=>s.damage),layers:start?.gate};
    });
    local={id:"local",name:"我的策略",kind:"本地预览",note:"未经裁判复验，不参与排名。",games};
    current="local";idx=0;paint();
    $("feedback").textContent="本地对比完成，未上传。";
  }catch{$("feedback").textContent="请使用 Open 32 四席协议的完整 32 局 JSONL，最大 16 MiB。"}
  if(local){const b=document.createElement("button");b.className="link";b.textContent="移除本地记录";
    b.onclick=()=>{local=null;current=null;$("feedback").replaceChildren();paint()};$("feedback").append(b);}
  $("file").value="";
}
$("import").onclick=()=>$("file").click();
$("file").onchange=()=>loadLocal($("file").files[0]);
$("ranking").ondragover=ev=>{if(group==="team32")ev.preventDefault()};
$("ranking").ondrop=ev=>{ev.preventDefault();if(group==="team32"&&view==="team")loadLocal(ev.dataTransfer.files[0]);};
function route(){const key=location.hash.slice(1);if(charts[key]){choose(key);$("ranking").scrollIntoView();}}
choose("team");route();window.addEventListener("hashchange",route);
// Exact, precomputed, one-decision alternatives. Never interpolate unplayed actions.
const catalog={
  facing:["朝向","换个朝向，伤害能差多少？","两人原本都朝右。选择一名干员原地转向，另一人不动。比较本席在这一波造成的总伤害。"],
  economy:["升本","只操作一次，怎样升本并留钱？","你有 5 金，升本需要 4 金。目标是立刻升本并且至少保留 1 金。"],
  alliance_defense:["联防","队友撤空防线，你能守住吗？","1 号座位已撤走防守干员。你控制 2 号位，选择是否撤回一人，目标是让其他三名队友合计掉血最少。"],
  r14_equip:["装备","同一件装备，给谁更好？","把装备交给场上八人中的一人。比较这一波结束时团队对共享 Boss 血池的推进比例。"]
};
let task="facing", actor=1, pick=-1;
const directions=["right","up","down","left"];
function selectTask(key) { task=key;actor=key==="facing"?1:-1;pick=-1;draw(); }
function draw() {
  const t=data.tasks[task], facing=task==="facing", equip=task==="r14_equip", defense=task==="alliance_defense";
  $("tabs").innerHTML=Object.entries(catalog).map(([key,c])=>`<button data-task="${key}" ${pressed(task===key)}>${c[0]}</button>`).join("");
  $("prompt").textContent=catalog[task][1];
  $("condition").textContent=equip?"把「"+t.item+"」交给场上八人中的一人。比较这一波结束时团队对共享 Boss 血池的推进比例。":catalog[task][2];
  $("boardmeta").textContent="R"+num(t.round)+"  /  SEED "+t.seed+"  /  "+(t.seat+1)+" 号位";
  $("boardfoot").textContent=equip?"紫色代表已晋升 · 绿色代表当前选择":facing?"绿色为当前干员 · 三角标记表示朝向":defense?"展示当前座位的布阵":"当前 1 本 · 升级价格 "+t.upgrade+" 金";
  $("actors").innerHTML=facing?[0,1].map(n=>`<button data-unit="${n}" ${pressed(actor===n)}>${unitName(n)} · ${esc(t.units[n].name)}</button>`).join(""):"";
  const opts=t.options.filter(o=>!facing || o.action[0]===47+actor);
  const chosen=opts[pick], answer=!!chosen;
  const best=Math.max(...opts.map(o=>o.score));
  const score=o=>facing?fmt(o.score):equip?pct(o.score):defense?(-o.score)+" 点损失":o.funds+" 金";
  const title=(o,i)=>facing?["朝上","朝下","朝左"][i]:equip?unitName(i)+" · "+esc(t.units[i].name)+(t.units[i].gold?"（金）":""):defense?i===0?"直接就绪":"撤回 "+unitName(i-1)+" · "+esc(t.units[i-1].name):["买"+esc(t.first_offer),"刷新","升本"][i];
  $("options").className=equip?"eight":defense?"five":"";
  $("options").innerHTML=opts.map((o,i)=>`<button data-pick="${i}" ${pressed(i===pick)}>${title(o,i)}${answer?`<span>${score(o)}</span>`:""}</button>`).join("");
  diagram("board",t,equip?pick:actor,answer && facing?directions[chosen.action[2]]:null,defense && answer?pick-1:-1);
  let hint="";
  if(answer) {
    if(facing) {
      const min=Math.min(...opts.map(o=>o.score));
      const delta=best-min;
      hint=delta<.001?"三个方向伤害相同。试一下另一名干员。":
        "朝上和朝下并列，比朝左多打 "+fmt(delta)+"，相对朝左提高 "+pct(delta/min)+"。";
    } else if(equip) {
      const top=unitName(opts.findIndex(o=>o.score===best));
      hint="这八名在场干员中，"+top+"（"+esc(t.units[opts.findIndex(o=>o.score===best)].name)+"）的推进最高，为 "+pct(best)+"。差距仅代表本局面。";
    } else if(defense) {
      hint="五种选择下队友都没有掉血。这一题区分不了它们的强弱。";
    } else {
      hint=chosen.score===1?"升本后剩余 1 金，两个条件都达成。":"虽然留有金币，但没有在这一步升本。";
    }
  }
  const result=answer?(facing?"本席伤害 "+score(chosen):equip?"血池推进 "+score(chosen):defense?"队友合计损失 "+(-chosen.score)+" 点生命":(chosen.score?"达成":"未达成")+" · 剩 "+score(chosen)):"";
  $("answer").innerHTML=answer?`<b>${result}</b>${hint}`:"选一个动作，揭晓这组候选的实测结果。";
  if(answer) showCode("command",quick+"ash-stronghold-bench --puzzle "+task+" --action "+chosen.action.join(" "));
  else $("command").innerHTML='<div class="codebox"><span class="sub">选好动作后，这里会显示对应的本地复验命令。</span></div>';
}
for(const [container,field,handler] of [
  ["tabs","task",selectTask],["actors","unit",v=>{actor=Number(v);pick=-1;draw();}],
  ["options","pick",v=>{pick=Number(v);draw();}]
]) {
  $(container).onclick=ev=>{
    const b=ev.target.closest("button");if(!b)return;
    const value=b.dataset[field];handler(value);
    if(ev.detail===0) $(container).querySelector('[aria-pressed="true"]').focus({preventScroll:true});
  };
}
$("clear").onclick=()=>{pick=-1;draw();};
$("teaser").onclick=()=>selectTask("r14_equip");
draw();
})();
