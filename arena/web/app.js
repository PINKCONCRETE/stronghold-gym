"use strict";
(() => {
const $ = id => document.getElementById(id);
const data = window.BENCH, size = data.size;
const fmt = (x, digits = 1) => x.toLocaleString("en-US", { maximumFractionDigits: digits });
const pct = n => (n * 100).toFixed(2) + "%";
const num = n => String(n).padStart(2, "0");
const esc = x => String(x).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
const pressed = bool => `aria-pressed="${bool}"`;
const unitName = i => String.fromCharCode(i + 65);
const number = (n, max = Number.MAX_SAFE_INTEGER) => Number.isSafeInteger(n) && n >= 0 && n <= max;
const quick = "uv run --no-sync ";
const verify = quick + "python arena/verify.py ";
const run = quick + "python arena/panel.py --policy custom ";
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

// One displayed contribution per trial, including zero-contribution eliminations.
function contribution(g) { return g.boss && g.alive && g.total ? g.damage/g.total : 0; }
function summarize(e) {
  const mean = fn => e.games.reduce((s,g) => s+Number(fn(g)),0) / size;
  return {...e, alive:mean(g=>g.alive), share:mean(contribution), win:mean(g=>g.win)};
}
function wilson(p) {
  const z=1.96, denom=1+z*z/size, mid=(p+z*z/(2*size))/denom;
  const rad=z*Math.sqrt((p*(1-p)+z*z/(4*size))/size)/denom;
  return pct(Math.max(0,mid-rad))+" – "+pct(Math.min(1,mid+rad));
}
const glyph = id => {
  const path = {scan:"M3 5h18M3 12h12M3 19h7",center:"M12 2v20M2 12h20M6 6h12v12H6z",tiny:"M3 15l5-7 5 9 7-13M3 20h18",local:"M4 4h16v16H4zM8 12h8M12 8v8"}[id];
  return `<span class="glyph ${id}"><svg width="23" height="23" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" aria-hidden="true"><path d="${path}"/></svg></span>`;
};
const truth = data.entries.map(summarize);
let local = null, selected = null, index = 0;
const results = () => local ? [...truth,local] : truth;
const label = g => `种子 ${g.seed}，座位 ${g.seat+1}，个人${g.alive?"存活":"淘汰"}，团队${g.win?"通关":"未通关"}，Boss 占比 ${pct(contribution(g))}`;
const bits = (e, big) => e.games.map((g,i) => `<button data-i="${i}" class="${g.alive?'yes ':''}${g.win?'win ':''}${big && i===index?'active':''}" title="${label(g)}" aria-label="${label(g)}" ${big?pressed(i===index):'tabindex="-1"'}>${big ? num(i+1) : ""}</button>`).join("");
const n = truth.length;
$("summary").textContent = `${n} 条基线 · ${size*n} 局已复验 · 四席轮换`;
$("panelinfo").textContent = `公开种子 ${data.start} 至 ${data.start+size-1}，每个种子只跑一局，按顺序轮换 1 至 4 号座位。文件中座位从 0 编号。`;
$("hash").textContent = "rules "+data.rules+"  /  encoding "+data.encoding;
function ranking() {
  const order = $("sort").value;
  document.querySelectorAll("[data-k]").forEach(th => {
    th.classList.toggle("lit",th.dataset.k===order);
    th.setAttribute("aria-sort",th.dataset.k===order ? "descending":"none");
  });
  const sorted = [...truth].sort((a,b) => b[order]-a[order]);
  if(local) sorted.push(local);
  $("rankingRows").innerHTML = sorted.map(e => {
    const rank = e.id==="local"?0:sorted.findIndex(t => t[order]===e[order])+1;
    const cols = ["alive","share","win"].map(k => {
      const text = k==="share"?"全局平均":Math.round(e[k]*size)+" / "+size+" 局";
      return `<td class="metric ${order===k?'lit':''}" title="${text}">${pct(e[k])}<span class="bar"><b style="width:${e[k]*100}%"></b></span></td>`;
    }).join("");
    return `<tr data-id="${e.id}" class="${rank===1?'first ':''}${e.id===selected?'on':''}">
      <td class="rank">${rank?num(rank):"—"}</td>
      <td><button class="policy" aria-controls="details" aria-expanded="${e.id===selected}">${glyph(e.id)}<span>${esc(e.name)}<small>${esc(e.kind)}</small></span></button></td>
      ${cols}<td><div class="strip">${bits(e,false)}</div></td></tr>`;
  }).join("");
  showDetails();
}
$("sort").onchange = ranking;
$("rankingRows").onclick = ev => {
  const row=ev.target.closest("tr");
  if(!row) return;
  const cell=ev.target.closest("[data-i]"), key=row.dataset.id;
  if(cell) index=Number(cell.dataset.i);
  else if(selected!==key) index=Math.max(0,results().find(e=>e.id===key).games.findIndex(g=>g.win || g.alive));
  selected = !cell && selected===key ? null : key;
  ranking();
  if(ev.detail===0) $("rankingRows").querySelector('[data-id="'+key+'"] .policy').focus({preventScroll:true});
  if(selected && $("details").getBoundingClientRect().top>window.innerHeight-150) $("details").scrollIntoView({block:"nearest"});
};
function showDetails() {
  if(!selected) { $("details").replaceChildren(); return; }
  const e=results().find(t=>t.id===selected);
  const g=e.games[index];
  const rivals=results().filter(t=>t.id!==selected).map(t=>{
    const alone=e.games.filter((x,i)=>x.alive&&!t.games[i].alive).length;
    const other=e.games.filter((x,i)=>!x.alive&&t.games[i].alive).length;
    return `<div><b>与「${esc(t.name)}」配对</b>仅本策略存活 ${alone} 局 · 仅对方存活 ${other} 局<span>存活结果相同 ${size-alone-other} 局</span></div>`;
  }).join("");
  const perSeat=[0,1,2,3].map(i=>e.games.filter(x=>x.seat===i && x.alive).length+"/8").join(" · ");
  $("details").innerHTML=`
    <div class="rowflex"><h3>${esc(e.name)} · 逐局详情</h3><button class="link" id="closeDetails">收起</button></div>
    <p>${esc(e.note)}终局存活 ${e.alive*size}/${size}，团队通关 ${e.win*size}/${size}。<br>各席存活（1 至 4）　${perSeat}<br>存活率 Wilson 95% 区间　${wilson(e.alive)}</p>
    <div class="comparison pairs">${rivals}</div><div class="squares">${bits(e,true)}</div>
    <div class="rowflex"><b>第 ${num(index+1)} 局 · ${g.seat+1} 号座位</b><span class="mono">SEED ${g.seed}</span></div>
    <div class="comparison">${results().map(t=>{
      const x=t.games[index];
      return `<div><b>${esc(t.name)}</b>${x.alive?"个人存活":"个人淘汰"} · ${x.win?"团队通关":"未通关"}<span>Boss 占比 ${pct(contribution(x))} · ${x.actions} 步</span><span>本席 / 全队伤害　${fmt(x.damage)} / ${fmt(x.total)}</span></div>`;
    }).join("")}</div>
    ${e.id==="local"?'<p>本地结果未经引擎复验，不参与公开排名。</p>':`<div class="idline"><a class="link" href="results/${e.id}.jsonl" download>下载 32 局动作记录</a><span class="mono" title="${e.sha256}">SHA-256 · ${e.sha256.slice(0,16)}…</span></div><div id="recheck"></div>`}
  `;
  if(e.id!=="local") showCode("recheck",verify+"arena/web/results/"+e.id+".jsonl");
  $("closeDetails").onclick=()=>{const k=selected;selected=null;ranking();$("rankingRows").querySelector('[data-id="'+k+'"] .policy').focus({preventScroll:true});};
  $("details").querySelector(".squares").onclick=ev=>{
    const cell=ev.target.closest("[data-i]");
    if(!cell) return;
    index=Number(cell.dataset.i);showDetails();
    $("details").querySelector(".squares .active").focus({preventScroll:true});
  };
}
ranking();

// This is a local preview, never a substitute for arena/verify.py.
async function preview(file) {
  if(!file) return;
  if(file.size>4*1024*1024) throw Error("文件超过 4 MiB。");
  const lines=(await file.text()).trim().split(/\r?\n/);
  if(lines.length!==size) throw Error("需要完整的 32 局 JSONL，每局一行。");
  const seen = new Set();
  const games=lines.map((line,i)=>{
    const check=ok=>{if(!ok)throw Error("第 "+(i+1)+" 行不符合 Open 32 的记录格式。");};
    let r;
    try { r=JSON.parse(line); } catch { check(false); }
    check(r && number(r.seed) && r.seed>=data.start && r.seed<data.start+size && !seen.has(r.seed));
    seen.add(r.seed);
    const seat=(r.seed-data.start)%4;
    check(r.learner_seat===seat && r.opponent==="bot" && Array.isArray(r.controlled_seats)
      && r.controlled_seats.length===1 && r.controlled_seats[0]===seat
      && r.rules===data.rules && r.encoding===data.encoding);
    check(Array.isArray(r.actions) && r.actions.length===r.decisions && r.decisions>0 && r.decisions<=4096
      && r.actions.every(a=>Array.isArray(a) && a.length===4 && a[0]===seat && number(a[1],127) && number(a[2],35) && number(a[3],3)));
    check(typeof r.victory==="boolean" && Array.isArray(r.seats) && r.seats.length===4 && r.seats.every(s=>s && typeof s.alive==="boolean" && typeof s.reached_boss==="boolean" && number(s.damage) && number(s.total_damage) && s.damage<=s.total_damage));
    const t=r.seats[seat];
    check(r.seats.every(x=>x.total_damage===t.total_damage) && r.seats.reduce((s,x)=>s+x.damage,0)===t.total_damage);
    return {seed:r.seed,seat,alive:t.alive,boss:t.reached_boss,damage:t.damage,total:t.total_damage,win:r.victory,actions:r.decisions};
  }).sort((a,b)=>a.seed-b.seed);
  return summarize({id:"local",name:"我的策略",kind:"本地预览",games,note:"仅浏览器初检。"});
}
async function readFile(file) {
  if(!file) return;
  try {
    local = await preview(file);
    selected = "local";index=0;ranking();
    $("feedback").textContent="已在浏览器读取 32 局。仅供对比，未上传、未复验。";
  } catch(err) {
    $("feedback").textContent = err instanceof Error ? err.message : "无法读取该文件。";
  }
  if(local) {
    const btn=document.createElement("button");
    btn.className="link";btn.textContent="移除本地记录";
    btn.onclick=()=>{local=null;selected=null;ranking();$("feedback").replaceChildren();};
    $("feedback").append(btn);
  }
  $("file").value="";
}
$("import").title="选择或拖入 32 局 JSONL，仅在本地读取";
$("import").onclick=()=>$("file").click();
$("file").onchange=()=>readFile($("file").files[0]);
$("ranking").ondragover=ev=>{if(ev.dataTransfer.types.includes("Files"))ev.preventDefault();};
$("ranking").ondrop=ev=>{ev.preventDefault();readFile(ev.dataTransfer.files[0]);};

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
