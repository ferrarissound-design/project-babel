"use strict";
function preserveReview({summary,studies,thresholds}){
  const el=key=>$("preserve"+key);
  const phase=el("Phase"), mode=el("Mode"), filter=el("Filter"), picker=el("Pair");
  const cases={early:"前行を短縮",late:"後行を短縮",clean:"未加工",swap:"行交換",disorder:"複雑な乱れ",wrong:"別章",random:"無作為化"};
  const labels={blocked:"未加工で防いだ誤提案",remains:"未加工で残った誤提案",lost:"完全一致を失った例",
    close:"±2語形の修正を保留",far:"それ以外の誤答を保留",kept:"完全一致を維持",
    miss:"不一致のまま提案",held:"以前から保留",control:"その他の対照",all:"加工例すべて"};
  function distance(e){
    if(!e.gold||e.position!==e.gold[0])return null;
    const k=e.decisions.pair, observed=e.counts[e.position-12];
    return (k>observed)===(e.case==="early")?Math.abs(k-e.gold[1]):null;
  }
  function tag(e){
    if(!e.decisions)return "held";
    const stop=e.decisions[mode.value]==null;
    if(e.case==="clean")return stop?"blocked":"remains";
    if(!e.gold)return "control";
    const d=distance(e);
    if(!stop)return d===0?"kept":"miss";
    return d===0?"lost":d!=null&&d<=2?"close":"far";
  }
  function show(e){
    const box=el("Trace"), method=mode.value.replace("shuffle_","");
    box.replaceChildren();
    add(box,"h3",labels[tag(e)]+"　／　"+cases[e.case]);
    function draw(j){
      const a=e.counts[j-12], total=a+e.counts[j-11];
      add(box,"strong","右側の "+(j+1)+"・"+(j+2)+" 行目");
      cutBar(box,total,"元の位置",a,e.case==="clean"?"expected":"");
      if(j===e.position){
        cutBar(box,total,"第1案",e.decisions.pair,distance(e)===0?"expected":"miss");
        if(method==="both"&&e.joint!==e.decisions.pair)cutBar(box,total,"比較用の別案",e.joint,"");
      }
      if(j===e.gold?.[0])cutBar(box,total,"正解",e.gold[1],"expected");
    }
    if(e.decisions)draw(e.position);
    if(e.gold&&e.position!==e.gold[0])draw(e.gold[0]);
    if(!e.decisions){add(box,"p","以前から修正の提案がなく、再検証の対象外です。");return;}
    const shuffled=mode.value.startsWith("shuffle_"), trace=shuffled?e.shuffled:e.witness;
    add(box,"h3",e.decisions[mode.value]==null?"修正を保留":"第1案の提案を継続");
    add(box,"p",(shuffled?"語順を無作為化した資料C":"資料C")+"で、元の位置の得点が"+
      (method==="both"?"両案を":"第1案を")+thresholds[method]+" 以上上回ると保留します。");
    if(method==="both"&&!trace.joint)add(box,"div","両案は同じ位置なので1回だけ比較しました。");
    for(const k of method==="both"&&trace.joint?["pair","joint"]:["pair"]){
      const r=trace[k], label=k==="pair"?"第1案":"別案";
      if(r.status!=="compared"){
        add(box,"div",label+"　"+{overlap:"対象行と重複",empty:"資料Cに使える行がない",same:"元と同じ位置"}[r.status]);
        continue;
      }
      add(box,"strong","元の位置 − "+label+"　"+r.delta);
      for(const [name,t] of [["元の位置",r.other],[label,r.first]]){
        add(box,"div",name+"　行末 "+t.end_count+"/"+t.end_total+" 回　行頭 "+t.start_count+"/"+t.start_total+" 回");
        add(box,"div","行末・行頭の加点 "+t.edge_bonus+"　隣接語の減点 "+t.pair_penalty,"muted");
      }
    }
    if(!e.gold)add(box,"p","この対照では切れ目の修正は不要です。");
    else if(distance(e)==null)add(box,"p","提案した行対または修正方向が異なります。");
    else add(box,"p","第1案と正解のずれ　"+distance(e)+" 語形");
  }
  function render(){
    const m=mode.value, study=studies[phase.value], before=study.totals.pair, s=study.totals[m];
    const box=el("Report"), final=summary.totals[m], clean=summary.controls.clean;
    el("Summary").textContent="最終 "+final.n+" 例で完全一致 "+summary.totals.pair.exact+" → "+final.exact+
      " 件。未加工 "+clean.pair.n+" 例への誤提案 "+clean.pair.answered+" → "+clean[m].answered+
      " 件。両方式とも未加工での削減数が採用条件の3件に届きませんでした。";
    box.replaceChildren();
    add(box,"p","参照行対　A "+study.lines[0]+" 組、B "+study.lines[1]+" 組、C "+study.lines[2]+" 組。加工 "+s.n+" 例でv6.8と比較。");
    const cards=add(box,"div",null,"contextCards");
    function card(name,key,detail){
      const c=add(cards,"div",null,"card");
      add(c,"strong",name+"　"+before[key]+" → "+s[key]+" 件");
      add(c,"div",detail,"muted");
    }
    card("修正提案","answered","保留 "+before.held+" → "+s.held+" 件");
    card("完全一致","exact","全例の "+pct(s.exact/s.n)+"　提案の "+pct(s.exact/s.answered));
    card("±2語形以内","near","5語形以上のずれ "+before.far+" → "+s.far+" 件");
    card("新たな保留","suspended","うち完全一致 "+s.lost+" 件、不一致 "+s.prevented+" 件");
    add(box,"p","対照での提案数（各 "+study.controls.clean.pair.n+" 例）");
    add(box,"p",Object.entries(study.controls).map(([k,v])=>cases[k]+" "+v.pair.answered+" → "+v[m].answered).join("　"));
    const matches=(e,k)=>k==="all"?!!e.gold:tag(e)===k;
    filter.replaceChildren();
    for(const [k,label] of Object.entries(labels)){
      const n=study.examples.filter(e=>matches(e,k)).length;
      if(n)add(filter,"option",label+" · "+n+"件").value=k;
    }
    filter.onchange=()=>{
      const rows=study.examples.filter(e=>matches(e,filter.value));
      picker.replaceChildren();
      for(const e of rows)add(picker,"option","例 "+(e.index+1)+" · "+cases[e.case]);
      picker.onchange=()=>show(rows[picker.selectedIndex]);
      picker.onchange();
    };
    filter.onchange();
  }
  phase.onchange=mode.onchange=render;
  render();
}
fetch("data/preserve.json").then(r=>r.json()).then(preserveReview).catch(()=>{
  $("preserveReport").textContent="元の位置との比較を読み込めませんでした。";
});
