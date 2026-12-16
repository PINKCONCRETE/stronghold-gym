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
  check: verify + "runs/open32.jsonl",
  official: run + "--panel official --out runs/s01.jsonl",
  certify: verify + "runs/s01.jsonl"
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

const fields={
  team:["四人协作","团队通关率","四席到场率","全员通关率","四席独立决策，每局记录全队胜负、到场和存活情况。"],
  solo:["单人挑战","主 Boss","隐秘核心","主战到场率","按难度与裁判版本分组，分别记录主 Boss 与隐秘核心。"],
  broadcast:["播报榜","个人 DPS ↑","击杀用时 ↓","团队击杀率","按席位统计主 Boss 秒伤。团队击杀用时取成功局中位数，单位为秒。"],
  efficiency:["击杀效率","主战击杀率","主战用时","隐秘用时","分别统计主战与隐秘核心的击杀用时中位数，单位为秒。"],
  layers:["叠层榜","中位层数","最高层数","主战到场率","主 Boss 开战时，统计所有存活席位的生效层数。"]
};
const suites={
  official:{name:"正式组 · Frozen 256",protocol:data.official,seeds:data.frozen,limit:128},
  quick:{name:"快测 · Open 32",protocol:"open32-team-v1",seeds:Array.from({length:32},(_,i)=>data.start+i),limit:16}
};
let view="team",panel="official",bond="total";
const loaded=new Map();
const canPreview=()=>view!=="solo";
for(const core of [true,false]){
  const group=document.createElement("optgroup");
  group.label=core?"核心盟约":"其他羁绊";
  for(const [id,[label,main]] of Object.entries(data.bonds)){
    if(main===core)group.append(new Option(label,id));
  }
  $("bond").append(group);
}
function median(a){
  if(!a.length)return null;
  const v=a.slice().sort((a,b)=>a-b),n=v.length>>1;
  return v.length%2?v[n]:v[n-1]/2+v[n]/2;
}
function phases(x,kind){
  const matches=x.phases.filter(p=>p.kind===kind);
  if(matches.length>1)throw Error();
  return matches[0];
}
function counter(x){
  if(!number(x))throw Error();
  return x;
}
function layersOf(boss,strict){
  if(!Array.isArray(boss.active)||boss.active.length!==4)throw Error();
  const total=boss.active.reduce((s,v)=>s+(v===null?0:counter(v)),0);
  if(!number(total)||total!==boss.gate)throw Error();
  if(!Object.hasOwn(boss,"byBond")&&!strict)return {total,detail:null};
  if(!Array.isArray(boss.byBond)||boss.byBond.length!==4)throw Error();
  const detail=Object.create(null);
  boss.byBond.forEach((parts,i)=>{
    if(boss.active[i]===null){
      if(parts!==null)throw Error();
      return;
    }
    if(!parts||typeof parts!=="object"||Array.isArray(parts))throw Error();
    let sub=0;
    for(const [key,value] of Object.entries(parts)){
      if(!Object.hasOwn(data.bonds,key))throw Error();
      sub+=counter(value);
      detail[key]=(detail[key]??0)+value;
    }
    if(sub!==boss.active[i])throw Error();
  });
  return {total,detail};
}
function summarize(records,spec){
  const n=spec.seeds.length,totals=[0,0,0],rates=[[],[],[],[]],times=[],hidden=[],layers=[];
  const first = records[0];
  if(!first || ![[data.rules, data.encoding], ...data.legacyPins].some(pair =>
    pair && first.rules===pair[0] && first.encoding===pair[1])) throw Error();
  records.forEach((x,i)=>{
    if(x.protocol!==spec.protocol||x.seed!==spec.seeds[i]||x.rules!==first.rules||x.encoding!==first.encoding
      ||JSON.stringify(x.controlled_seats)!=="[0,1,2,3]"||typeof x.victory!=="boolean"
      ||!Array.isArray(x.seats)||x.seats.length!==4||!x.seats.every(s=>typeof s.alive==="boolean"&&number(s.damage))
      ||!Array.isArray(x.actions)||!x.actions.length||x.actions.length>16384
      ||!x.actions.every(a=>Array.isArray(a)&&a.length===4&&number(a[0],3)&&number(a[1],127)&&number(a[2],35)&&number(a[3],3))
      ||!Array.isArray(x.phases))throw Error();
    const boss=phases(x,"boss"),end=phases(x,"bossEnd"),extra=phases(x,"hiddenEnd");
    if(boss)layers.push(layersOf(boss,spec===suites.official));
    totals[0]+=Number(x.victory);
    totals[1]+=Number(!!boss&&boss.active.every(v=>v!==null));
    totals[2]+=Number(x.victory&&x.seats.every(s=>s.alive));
    if(!end&&!x.victory&&!boss&&!extra)return;
    if(!end||typeof end.killed!=="boolean"||end.killed!==x.victory)throw Error();
    if(extra){
      if(!end.killed||typeof extra.killed!=="boolean")throw Error();
      if(extra.seconds!=null&&(!Number.isFinite(extra.seconds)||extra.seconds<0))throw Error();
      if(extra.killed&&extra.seconds>0)hidden.push(extra.seconds);
    }
    if(end.seconds==null||end.seconds===0)return;
    if(!Number.isFinite(end.seconds)||end.seconds<0)throw Error();
    if(end.killed)times.push(end.seconds);
    if(end.damage==null)return;
    if(!Array.isArray(end.damage)||end.damage.length!==4)throw Error();
    end.damage.forEach((d,j)=>{
      if(d==null)return;
      if(!number(d)||!Number.isFinite(d/end.seconds))throw Error();
      rates[j].push(d/end.seconds);
    });
  });
  return {n,team:totals.map(v=>v/n),kills:totals[0],layers,times,hidden,rates};
}
const val=x=>x==null?"—":Number.isFinite(x)?fmt(x,2):esc(x);
const metric=(v,sub="")=>'<td class="metric">'+v+(sub?'<small>'+sub+'</small>':'')+'</td>';
const timed=a=>metric(a.length?val(median(a))+" s":"—",a.length+" 局");
function preview(local){
  const {team,n,kills,rates,times,hidden,layers}=local;
  const row=(name,body)=>'<tr><td>—</td><td>'+esc(name)+'<small>本地预览</small></td>'+body+'</tr>';
  const killRate=metric(pct(kills/n),kills+"/"+n);
  if(view==="team")return row("四人协作",team.map(v=>metric(pct(v))).join(""));
  if(view==="broadcast")return rates.map((a,i)=>row("席位 "+(i+1),metric(a.length?val(a.reduce((s,x)=>s+x/a.length,0)):"—",a.length+" 局")+timed(times)+killRate)).join("");
  if(view==="efficiency")return row("击杀效率",killRate+timed(times)+timed(hidden));
  if(view==="layers"){
    const values=bond==="total"?layers.map(l=>l.total):layers.filter(l=>l.detail!==null).map(l=>l.detail[bond]??0);
    return row(bond==="total"?"总层数":data.bonds[bond][0],metric(val(median(values)),values.length+" 局")+metric(values.length?val(Math.max(...values)):"—")+metric(pct(layers.length/n),layers.length+"/"+n));
  }
  return "";
}
function board(){
  const f=fields[view],local=canPreview()?loaded.get(panel):null;
  const approved=data.entries.filter(x=>x.view===view&&(view==="solo"||x.panel===panel)&&(view!=="layers"||x.bond===bond));
  $("summary").textContent="已公开 "+approved.length+" 项";
  $("groupTitle").textContent=view==="layers"?(bond==="total"?"全队总层数":data.bonds[bond][0]+" · 全队层数"):f[0];
  $("explain").textContent=f[4];
  $("switches").hidden=!canPreview();
  $("bondbox").hidden=view!=="layers";
  $("import").hidden=!canPreview();
  $("feedback").hidden=!canPreview();
  $("columns").innerHTML='<tr><th>名次</th><th>策略</th><th>'+f.slice(1,4).join('</th><th>')+'</th></tr>';
  document.querySelectorAll("[data-view]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.view===view));
  document.querySelectorAll("[data-suite]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.suite===panel));
  $("rankingRows").innerHTML=approved.map(e=>'<tr><td class="rank">'+val(e.rank)+'</td><td>'+esc(e.name)+'</td>'+e.metrics.map(v=>metric(val(v))).join("")+'</tr>').join("")+(local?preview(local):"");
  $("blank").hidden=approved.length>0||!!local;
  $("blankTitle").textContent="首批成绩待发布";
  $("blankDesc").textContent=view==="team"?"导入一份完整的对局记录，预览你的队伍表现。":view==="solo"?"按规则版本与难度分组。":"可以导入四席记录，预览这一项的统计。";
  $("feedback").replaceChildren();
  if(local){
    let msg=suites[panel].name+" · "+local.n+" 局，仅自己可见。";
    if(view==="layers"&&bond!=="total"&&local.layers.some(l=>!l.detail))msg+=" 旧记录缺少盟约明细，已从分项统计中跳过。";
    if(view==="broadcast")msg+=" 四席共享团队击杀时间。";
    const b=document.createElement("button");b.className="link";b.textContent="移除本地记录";
    b.onclick=()=>{loaded.delete(panel);board()};
    $("feedback").append(msg,b);
  }
}
function choose(v){view=v;board();}
$("division").onclick=ev=>{const b=ev.target.closest("[data-view]");if(b)choose(b.dataset.view)};
$("switches").onclick=ev=>{const b=ev.target.closest("[data-suite]");if(b){panel=b.dataset.suite;board();}};
$("bond").onchange=()=>{bond=$("bond").value;board();};
async function loadLocal(file){
  if(!file)return;
  try{
    if(file.size>128*1024*1024)throw Error();
    const lines=(await file.text()).trim().split(/\r?\n/);
    const key=lines.length===32?"quick":lines.length===256?"official":null;
    if(!key||file.size>suites[key].limit*1024*1024)throw Error();
    const records=lines.map(s=>{if(s.length>1024*1024)throw Error();return JSON.parse(s)}).sort((a,b)=>a.seed-b.seed);
    const stats=summarize(records,suites[key]);
    loaded.set(key,stats);
    panel=key;
    board();
  }catch{
    board();
    $("feedback").prepend("导入失败。请检查 32 或 256 局的种子、版本及字段。 ");
  }
  $("file").value="";
}
$("import").onclick=()=>$("file").click();
$("file").onchange=()=>loadLocal($("file").files[0]);
$("ranking").ondragover=ev=>ev.preventDefault();
$("ranking").ondrop=ev=>{ev.preventDefault();if(canPreview())loadLocal(ev.dataTransfer.files[0]);};
function route(){const key=location.hash.slice(1);if(Object.hasOwn(fields,key)){choose(key);$("ranking").scrollIntoView();}}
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
