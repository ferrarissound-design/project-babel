"use strict";
function alternativeReview({summary,studies,thresholds}){
  const el=key=>$("alternative"+key);
  const phase=el("Phase"), mode=el("Mode"), filter=el("Filter"), picker=el("Pair");
  const cases={early:"前行を短縮",late:"後行を短縮",clean:"未加工",swap:"行交換",disorder:"複雑な乱れ",wrong:"別章",random:"無作為化"};
  const labels={won:"第2候補が正解",redundant:"正しい第1候補に誤候補を追加",miss:"両方とも不一致",
    lost:"正しい別案を除外",removed:"誤った別案を除外",same:"2方式が同じ位置",held:"保留",control:"対照での提案",all:"加工例すべて"};
  const right=(e,n)=>e.gold&&e.position===e.gold[0]&&n===e.gold[1];
  function tag(e){
    if(!e.gold)return "control";
    if(!e.choices)return "held";
    const [first,second]=e.choices[mode.value];
    if(second!=null)return right(e,second)?"won":right(e,first)?"redundant":"miss";
    if(e.choices.all.length===1)return "same";
    return right(e,e.choices.all[1])?"lost":"removed";
  }
  function show(e){
    const box=el("Trace");
    box.replaceChildren();
    add(box,"h3",labels[tag(e)]+"　／　"+cases[e.case]);
    function draw(j){
      const a=e.counts[j-12], total=a+e.counts[j-11];
      add(box,"strong","右側の "+(j+1)+"・"+(j+2)+" 行目");
      cutBar(box,total,"観測",a,"");
      if(e.position===j){
        const [one,two]=e.choices.all, kept=e.choices[mode.value].length===2;
        cutBar(box,total,"第1候補",one,right(e,one)?"expected":"miss");
        if(two!=null)cutBar(box,total,kept?"第2候補":"除外した別案",two,right(e,two)?"expected":"miss");
      }
      if(e.gold?.[0]===j)cutBar(box,total,"正解",e.gold[1],"expected");
    }
    if(e.choices)draw(e.position);
    if(e.gold&&e.gold[0]!==e.position)draw(e.gold[0]);
    if(!e.choices){add(box,"p","従来方式が保留したため、候補を追加しません。");return;}
    if(!e.gold)add(box,"p","対照では切れ目の修正は不要です。");
    if(mode.value==="all"){add(box,"p","資料Cで絞り込まず、異なる位置をすべて提示します。");return;}
    const shuffled=mode.value.startsWith("shuffle_"), trace=shuffled?e.shuffled:e.witness;
    if(trace.status!=="compared"){
      add(box,"p",{same:"第1候補と別案が同じ位置です。",empty:"資料Cに使える行がありません。",overlap:"対象行と重なるため検証できません。"}[trace.status]);
      return;
    }
    const threshold=thresholds[mode.value.replace("shuffle_","")];
    add(box,"h3",shuffled?"語順を無作為化した資料C":"資料Cでの比較");
    for(const [k,label] of [["first","第1候補"],["other","別案"]]){
      const r=trace[k];
      add(box,"div",label+"　行末 "+r.end_count+"/"+r.end_total+" 回　行頭 "+r.start_count+"/"+r.start_total+" 回");
      add(box,"div","行末・行頭の加点 "+r.edge_bonus+"　隣接語の減点 "+r.pair_penalty,"muted");
    }
    add(box,"p","別案の得点差 "+trace.delta+" （基準 "+threshold+" 以上）　"+(e.choices[mode.value].length===2?"追加":"見送り"));
  }
  function render(){
    const study=studies[phase.value], s=study.totals[mode.value], box=el("Report");
    box.replaceChildren();
    add(box,"p","参照行対　A "+study.lines[0]+" 組、B "+study.lines[1]+" 組、C "+study.lines[2]+" 組。加工 "+s.n+" 例のうち回答 "+s.answered+"、保留 "+s.held+"。");
    const cards=add(box,"div",null,"contextCards");
    function card(label,n,detail){
      const c=add(cards,"div",null,"card");
      add(c,"strong",label+"　"+n);
      add(c,"div",detail,"muted");
    }
    card("第1候補の正解",s.first+" 件","全例の "+pct(s.first/s.n)+"　回答の "+pct(s.first/s.answered));
    card("候補内一致",s.included+" 件","全例の "+pct(s.included/s.n)+"　回答の "+pct(s.included/s.answered));
    card("追加の正解",s.won+" 件","追加の誤候補 "+s.extra_wrong+" 件　追加分の正解率 "+pct(s.double?s.won/s.double:null));
    card("平均候補数",(s.candidates/s.answered).toFixed(2),"単独回答 "+s.single+" 件　2候補回答 "+s.double+" 件");
    add(box,"p","対照での提案数と追加候補数（各 "+study.controls.clean.pair.n+" 例）");
    add(box,"p",Object.entries(study.controls).map(([k,v])=>cases[k]+" "+v[mode.value].answered+"（追加 "+v[mode.value].double+"）").join("　"));
    const matches=(e,k)=>k==="all"?!!e.gold:tag(e)===k;
    filter.replaceChildren();
    for(const [k,label] of Object.entries(labels)){
      const n=study.examples.filter(e=>matches(e,k)).length;
      if(n)add(filter,"option",label+" · "+n+"件").value=k;
    }
    filter.onchange=()=>{
      const chosen=study.examples.filter(e=>matches(e,filter.value));
      picker.replaceChildren();
      for(const e of chosen)add(picker,"option","例 "+(e.index+1)+" · "+cases[e.case]);
      picker.onchange=()=>show(chosen[picker.selectedIndex]);
      picker.onchange();
    };
    filter.onchange();
    const final=summary.totals[mode.value], clean=summary.controls.clean[mode.value];
    el("Summary").textContent="最終 "+final.n+" 例の合計　　第1候補の正解 "+final.first+" 件、候補内一致 "+final.included+" 件。平均 "+
      (final.candidates/final.answered).toFixed(2)+" 候補。未加工 "+clean.n+" 例での追加は "+clean.double+" 件。主比較と厳格方式は平均1.35候補以下、未加工での追加1%以下の両条件を満たさず、採用を見送りました。";
  }
  phase.onchange=mode.onchange=render;
  render();
}
fetch("data/alternative.json").then(r=>r.json()).then(alternativeReview).catch(()=>{
  $("alternativeReport").textContent="第2候補の比較結果を読み込めませんでした。";
});
