"use strict";
const $ = id => document.getElementById(id);
function add(parent,tag,text,cls) {
  const el=document.createElement(tag);
  if (text!=null) el.textContent=text;
  if (cls) el.className=cls;
  parent.append(el);
  return el;
}
function cutBar(box,total,label,n,style){
  add(box,"div",label+"　"+n+" ＋ "+(total-n)+" 語形");
  const el=add(box,"div",null,"cutBar "+style);
  el.setAttribute("aria-hidden","true");
  add(el,"span").style.flex=n;
  add(el,"span").style.flex=total-n;
}
function placementLine(box,label,values,expected,cls=""){
  add(box,"div",label,"muted");
  const grid=add(box,"div",null,"blockOrder "+cls);
  values.forEach((v,i)=>{
    const style=v===null?"blank":!expected?"":v===expected[i]?"good":"bad";
    const cell=add(grid,"span",v===null?"–":cls?v.toFixed(3):v+1,style);
    if(expected)cell.title=v===null?"保留":v===expected[i]?"正解":"誤答";
  });
}
const states={verified:"検証済み",tentative:"暫定採用",withdrawn:"撤回",held:"保留",untested:"未検証"};
const reasons={no_alignment:"文書対応を裏づける証拠が不足",chance:"資料群内の偶然の共起を排除できず",separated:"競合候補との差と支持数が基準を満たした",
  replicated:"別の文書で再現",limited:"支持は限定的",contradiction:"既知の分類・数量と矛盾",counterevidence:"反例のみ",
  weak:"支持不足または反例が多い",no_check:"独立した検証例なし",ambiguous:"複数候補が競合",derived_position:"述語の位置を集計",
  consistent:"式の解が一致",conflict:"数値が競合",cycle:"循環または未解決の依存",insufficient:"入力値または演算子が未確定",lost_basis:"前提となる証拠が消失"};
const title=n=>n.word+" → "+(n.meaning??"未定");
const adopted=n=>["verified","tentative"].includes(n.state);
const pct=x=>x==null?"—":(x*100).toFixed(1)+"%";
let db,active,metrics,request=0;
for(const [key,name] of Object.entries(states)) add($("filter"),"option",name).value=key;
function detailJSON(parent,title,data) {
  const d=add(parent,"details");
  add(d,"summary",title);
  add(d,"pre",JSON.stringify(data,null,2));
}
function selectNode(n,scroll=false) {
  active=n;
  const box=$("detail");
  box.replaceChildren();
  if (!n) {
    add(box,"p","該当する仮説はありません。構造の観察を確認するか、別の文書や対応する資料を追加してください。");
    return;
  }
  add(box,"p",states[n.state]+"　/　"+(n.role||"役割未定"),"eyebrow");
  add(box,"h2",title(n));
  add(box,"p",(reasons[n.reason]||n.reason)+"　・　支持 "+n.support.length+" 件　反証 "+n.against.length+" 件");
  add(box,"p","発見時の指標 "+n.strength+"　/　"+(n.kind==="lexical"?"出現文書の類似度。正解確率ではありません。":"支持資料の件数"),"muted");
  if(n.contrast){
    const c=n.contrast;
    add(box,"h3","文書対応の検査");
    add(box,"p",c.blocks+" 群で共起 "+c.observed+" 件 ／ 偶然の期待値 "+c.expected.toFixed(2)+" 件");
    add(box,"p","片側 p 値 "+c.p.toPrecision(3)+"（個別・未補正）　類似度 "+c.score+(c.margin!=null?"　競合との差 "+c.margin:""));
    add(box,"p","再判定前　"+states[c.prior_state]+" · "+(reasons[c.prior_reason]||c.prior_reason),"muted");
  }
  if(n.kind==="lexical" && db.spelling?.notes.some(item=>item.word===n.word)){
    add(box,"button","この語の別版候補と反証を見る ↑").onclick=()=>openReadings(n.word);
  }
  add(box,"h3","依存関係　上流から下流へ");
  const flow=add(box,"div",null,"flow");
  const parents=db.nodes.filter(x=>n.depends.includes(x.id));
  const children=db.nodes.filter(x=>x.depends.includes(n.id));
  function link(x){add(flow,"button",title(x)+" · "+states[x.state]).onclick=()=>selectNode(x,true)}
  parents.forEach(link);
  if(parents.length) add(flow,"span","↓");
  add(flow,"b",title(n));
  if(children.length) add(flow,"span","↓");
  children.forEach(link);
  if(!parents.length&&!children.length) add(flow,"span","他の仮説への依存なし","muted");
  add(box,"h3","判断の履歴");
  for(const h of n.history) add(box,"div","第"+h.revision+"版　"+states[h.state]+" · "+(reasons[h.reason]||h.reason)+(h.meaning!=null?"　"+h.meaning:""));
  add(box,"h3","証拠と出典");
  if (n.training) detailJSON(box,"候補発見に使った文書",n.training);
  detailJSON(box,"支持証拠　"+n.support.length,n.support);
  detailJSON(box,"反証　"+n.against.length,n.against);
  if(n.rivals) detailJSON(box,"競合する語",db.nodes.filter(x=>n.rivals.includes(x.id)).map(title));
  add(box,"h3","次に必要な資料");
  const advice=n.kind==="quantity"?"別の帳簿の合計と、演算記号を判別できる既知の数量。":
    n.kind==="grammar"?"述語が異なる位置に現れる文と、その役割を確認できる対訳。":
    n.reason==="no_alignment"||n.reason==="chance"?"同じ資料群で、一方の語だけが出る章も含めて対応関係を独立に確認できる資料。":
    n.reason==="lost_basis"?"撤回された上流の仮説を検証できる独立した文書。":
    n.against.length?"競合する語や数詞を区別できる文脈。片側しか現れなかった文書の欠損も確認してください。":
    "同じ語が別の話題で現れる対応文書。既存の写しや上流で検証済みの文書は除いてください。";
  add(box,"p",advice);
  for(const button of $("list").children) button.setAttribute("aria-pressed",button.dataset.id===n.id);
  if(scroll && innerWidth<=700) box.scrollIntoView({block:"start"});
}
function list(){
  if(!db)return;
  const filter=$("filter").value, query=$("search").value.toLowerCase();
  const rows=db.nodes.filter(n=>(!filter||filter===n.state||(filter==="active"&&adopted(n))||
    (filter==="chain"&&n.depends.length))&&title(n).toLowerCase().includes(query));
  $("list").replaceChildren();
  for(const n of rows){
    const b=add($("list"),"button");
    b.dataset.id=n.id;
    add(b,"strong",title(n));
    add(b,"span",states[n.state]+"　支持 "+n.support.length+" / 反証 "+n.against.length,"muted");
    b.onclick=()=>selectNode(n,true);
  }
  selectNode(rows.includes(active)?active:rows[0]);
}
function display(data){
  if(!["5.0","5.1","5.2"].includes(data.version)||!Array.isArray(data.nodes)||!data.inputs||!data.structure) throw Error("v5.0〜5.2 の知識 JSON が必要です");
  db=data;
  $("search").value=$("filter").value="";
  $("message").textContent="第"+db.revision+"版　発見 "+db.inputs.train.length+" 文書 ／ 検証 "+db.inputs.check.length+" 文書";
  if(db.contrast) $("message").textContent+="　v5.1 · "+db.contrast.blocks+" 群 ／ 初期候補 "+db.contrast.root_tests+" 件 · "+(db.contrast.signal?"対応の証拠あり":"対応の証拠不足");
  if($("dataset").value==="wrong") $("message").textContent+="　対照試験のため採用語はすべて誤検出です。";
  $("readings").hidden=!db.spelling;
  $("readings").open=false;
  if(db.spelling){
    const total=Object.keys(db.spelling.proposals).length;
    $("message").textContent+="　別版の注記 "+total+" 語形";
    $("readingCount").textContent="異綴りの証拠　注記 "+total+" ／ 保留 "+(db.spelling.notes.length-total);
    $("readingFilter").value="all";
    readingOptions();
  }
  $("stats").replaceChildren();
  for(const [label,n] of [["採用中の語",Object.keys(db.dictionary).length],["仮説",db.nodes.length],["未検証・保留",(db.summary.untested||0)+(db.summary.held||0)],["撤回",db.summary.withdrawn||0]]){
    const tile=add($("stats"),"div",null,"stat card");
    add(tile,"b",n); add(tile,"span",label);
  }
  $("structure").replaceChildren();
  add($("structure"),"p",db.structure.tokens+" 語 ／ "+db.structure.types+" 語形");
  if (!db.nodes.length) $("structure").parentElement.open=true;
  detailJSON($("structure"),"頻出の組・形態・周期",db.structure);
  detailJSON($("structure"),"数量と計算の根拠",db.numbers);
  detailJSON($("structure"),"除外した文書",db.inputs.excluded);
  list();
}
async function load(local,showNotes=false){
  const ticket=++request;
  try {
    const data=local?JSON.parse(await local.text()):await (await fetch("data/chain-"+$("dataset").value+".json")).json();
    if(ticket===request){display(data);if(showNotes)openReadings()}
  } catch(err){$("message").textContent="読み込み失敗　"+err.message}
}
$("dataset").onchange=()=>load();
$("file").onchange=e=>{if(e.target.files.length){$("dataset").selectedIndex=-1;load(e.target.files[0])}};
$("filter").onchange=$("search").oninput=list;
function showRates(card,m){
  const bar=add(card,"div",null,"bar");
  add(bar,"i").style.width=pct(m.accuracy);
  add(bar,"i").style.width=pct(m.error);
  add(card,"div","正解 "+m.right+"　誤答 "+m.wrong+"　保留 "+m.held+" ／ "+m.n);
  add(card,"div","回答中の正解率 "+pct(m.precision)+"　回答率 "+pct(m.coverage));
  add(card,"div","全体の正解率 "+pct(m.accuracy)+"　誤答率 "+pct(m.error)+"　保留率 "+pct(m.abstain),"muted");
  if(m.incorrect_items.length) detailJSON(card,"不一致だった項目",m.incorrect_items);
}
function compare(){
  if(!metrics)return;
  const box=$("comparison"), r=metrics[$("phase").value][$("task").value];
  box.replaceChildren();
  for(const [key,name] of [["v44","v4.4"],["root","v5 連鎖なし"],["v5","v5 連鎖あり"]]){
    const data=r[key], m=data[$("metric").value];
    const card=add(box,"div",null,"card");
    add(card,"strong",name+"　全対応候補 "+data.claims+" 件");
    if(m) showRates(card,m);
    else add(card,"p",data.false_positives!=null?"誤検出 "+data.false_positives+" 件":"この条件の採点対象外");
    if(data.seconds!=null) add(card,"span",data.seconds+" 秒 ／ "+(data.peak_bytes/1048576).toFixed(2)+" MiB","muted");
  }
}
function tasks(){
  $("task").replaceChildren();
  const names={latin:"ラテン語",artificial:"独立人工言語",few:"少量対訳",none:"対訳なし",noise:"欠損・誤字",unspaced:"境界なし",wrong:"誤った対応"};
  const keys=Object.keys(metrics[$("phase").value]);
  for(const k of ["latin",...keys.filter(k=>k!=="latin")]) add($("task"),"option",names[k]||k).value=k;
  compare();
}
$("phase").onchange=tasks;
$("task").onchange=$("metric").onchange=compare;
load();
fetch("data/chain-metrics.json").then(r=>r.json()).then(data=>{metrics=data;tasks()}).catch(()=>{$("comparison").textContent="集計を読み込めませんでした"});

function contrastStudy(data){
  const report=data[$("contrastPhase").value], field=$("contrastField").value;
  const box=$("contrastResults"), paired=report.paired;
  box.replaceChildren();
  add(box,"p","対応資料 "+paired.documents+" 章");
  for(const key of ["v50","v51"]){
    const controls=Object.entries(report).filter(([k])=>k!=="paired").map(([,r])=>r[key].claims);
    const card=add(box,"div",null,"card");
    add(card,"strong",(key==="v50"?"v5.0":"v5.1")+"　全対応候補 "+paired[key].claims+" 件");
    showRates(card,paired[key][field]);
    add(card,"p","誤対応での誤検出 "+controls.filter(x=>x>0).length+" / "+controls.length+" 試行　計 "+controls.reduce((a,b)=>a+b,0)+" 語");
  }
  const delta=paired[field+"_changes"];
  for(const [name,items] of [["正解",delta.correct_items],["誤答",delta.incorrect_items]]){
    add(box,"div",name+"の追加　"+(items.added.join("、")||"なし")+"　／　除外　"+(items.lost.join("、")||"なし"));
  }
}
fetch("data/chain-contrast-metrics.json").then(r=>r.json()).then(data=>{
  $("contrastPhase").onchange=$("contrastField").onchange=()=>contrastStudy(data);
  contrastStudy(data);
}).catch(()=>{$("contrastResults").textContent="集計を読み込めませんでした"});

function readingProof(){
  const box=$("readingProof"), key=$("readingSelect").value;
  box.replaceChildren();
  if(!key){add(box,"p","該当する綴りの候補はありません。");return}
  const note=db.spelling.notes[Number(key)];
  const message={replicated:"別の章で再現",conflict:"別の読みも存在",sparse:"再確認できた章が不足",isolated:"同じ文字の変化を示す他の語が不足"};
  add(box,"h3",note.word+" → "+note.reading);
  add(box,"p",(note.reason==="replicated"?"注記":"保留")+" · "+message[note.reason]+"　／　"+note.edit.map(x=>x||"∅").join(" → "));
  add(box,"p","発見 "+note.training.length+" 章　支持 "+note.support.length+" 章　反証 "+note.against.length+" 件");
  if(note.peers.length) add(box,"p","同じ変化が見られた語の例　"+note.peers.join("、"));
  detailJSON(box,"発見・支持・反証の出典（行と位置は0から）",{発見:note.training,支持:note.support,反証:note.against});
}
function readingOptions(word){
  const picker=$("readingSelect"), filter=$("readingFilter").value;
  picker.replaceChildren();
  db.spelling.notes.forEach((n,i)=>{
    const accepted=n.reason==="replicated";
    if(filter==="all"||(filter==="accepted")===accepted){
      const option=add(picker,"option",n.word+" → "+n.reading+" · "+(accepted?"注記":"保留"));
      option.value=String(i);
      if(word===n.word) option.selected=true;
    }
  });
  picker.disabled=!picker.options.length;
  readingProof();
}
function openReadings(word){
  $("readings").open=true;
  $("readingFilter").value=word?"all":"accepted";
  readingOptions(word);
  $("readings").scrollIntoView({block:"start"});
}
$("readingFilter").onchange=()=>readingOptions();
$("readingSelect").onchange=readingProof;
$("openReadings").onclick=()=>{
  $("dataset").value="witness-"+$("copyPhase").value;
  load(null,true);
};
function copyReport(data){
  const box=$("copyReport"), result=data[$("copyPhase").value];
  const r=result.spelling.copy;
  box.replaceChildren();
  const card=add(box,"div",null,"card");
  add(card,"strong","別版との一致率　"+pct(result.raw.copy.agreement)+" → "+pct(r.agreement));
  add(card,"p",result.documents+" 章 ／ 採点 "+r.tokens.toLocaleString("ja-JP")+" 語 ／ 除外 "+r.excluded_lines+" 節（原資料 "+r.excluded_tokens+" 語）");
  add(card,"div","変更 "+r.changed+" 箇所のうち改善 "+r.improved+"　悪化 "+r.damaged+"　変更後も不一致 "+r.still_wrong);
  add(card,"div","元の不一致 "+r.different+" 箇所のうち解消 "+pct(r.recall));
  add(card,"div","校合先を1章ずらした対照　提案 "+result.control.copy.all_changes+" 箇所","muted");
  const scores=add(box,"details",null,"card");
  add(scores,"summary","同じ辞書で綴りだけを変えた場合の採点");
  add(scores,"p","辞書の意味と回答数は固定。照合表に一致した項目の変化です。");
  for(const [arm,name] of [["raw","原綴り"],["spelling","注記を仮に適用"]]){
    for(const [key,field] of [["meaning","意味"],["numbers","数詞"]]){
      add(scores,"h3",name+" · "+field);
      showRates(scores,result[arm][key]);
    }
  }
}
fetch("data/chain-witness-metrics.json").then(r=>r.json()).then(data=>{
  $("copyPhase").onchange=()=>copyReport(data);
  copyReport(data);
}).catch(()=>{$("copyReport").textContent="集計を読み込めませんでした"});

function alignReport(data){
  const box=$("alignReport"),result=data[$("alignPhase").value][$("alignCase").value];
  const names={join:"結合",split:"分割",swap:"隣接交換",same:"1対1"};
  box.replaceChildren();
  for(const [key,title] of [["v53","v5.3　記号列で照合"],["known","正しい文書が既知 · 同じ行番号"],["position","文書順と行番号のみ"]]){
    const arm=result[key];
    if(!arm)continue;
    const card=add(box,"div",null,"card");
    add(card,"strong",title);
    for(const [field,label] of [["docs","文書"],["lines","行"]]){
      const m=arm[field];
      add(card,"div",label+"　正解 "+m.correct+"　誤採用 "+m.wrong+"　未回収 "+m.missed);
    }
    if(arm.lines.recall==null){
      add(card,"p","対応する原文がないため、採用したものはすべて誤検出です。","muted");
      continue;
    }
    const m=arm.lines;
    add(card,"p","行の適中率 "+pct(m.precision)+"　再現率 "+pct(m.recall)+"　F1 "+m.f1.toFixed(4));
    if(key==="v53")for(const [kind,row] of Object.entries(arm.by_kind)){
      add(card,"div",names[kind]+"　"+row.hits+" / "+row.total+" 組を回収","muted");
    }
  }
}
function showAlignment(edition){
  const box=$("alignExample");
  box.replaceChildren();
  function row(labels,changed){
    const line=add(box,"div",null,changed?"linkrow changed":"linkrow");
    for(const text of labels)add(line,"span",text);
  }
  row(["原資料","","別版","類似度"]);
  for(const link of edition.example){
    const left=link.left.join("・"),right=link.right.join("・");
    row([left,"→",right,pct(link.dice)],left!==right);
  }
  add(box,"p","色付きの行は節番号が変わった箇所です。類似度は共通する語の並びから求めた値で、正解の確率を表しません。","muted");
}
fetch("data/realign.json").then(r=>r.json()).then(data=>{
  $("alignPhase").onchange=$("alignCase").onchange=()=>alignReport(data);
  alignReport(data);
  showAlignment(data.editions);
}).catch(()=>{$("alignReport").textContent="集計を読み込めませんでした"});
