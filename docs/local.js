"use strict";
function localReview({summary,studies,margin}){
  const el=k=>$("local"+k);
  const mode=el("Mode"),phase=el("Phase"),filter=el("Filter"),picker=el("Pair");
  const labels={won:"新たに完全一致",lost:"正解を失った",other:"変更後も不一致",worse:"5語形以上のずれが発生",better:"5語形以上のずれを回避"};
  const names={combined:"CとDの併用",edges:"Cのみ",words:"Dのみ",shuffle:"Cの語順を無作為化",rotate:"Dの対応をずらす"};
  const exact=(e,k)=>e.aligned&&e.cuts[k]===e.gold[1];
  function outcome(e){
    if(e.cuts.pair===e.cuts[mode.value])return "";
    return exact(e,mode.value)?"won":exact(e,"pair")?"lost":"other";
  }
  function crosses(e,m,kind){
    if(!e.aligned)return false;
    const far=k=>Math.abs(e.cuts[k]-e.gold[1])>=5;
    return kind==="worse"?!far("pair")&&far(m):far("pair")&&!far(m);
  }
  function trace(e){
    const box=el("Trace"),m=mode.value;
    box.replaceChildren();
    if(!e){box.textContent="該当する変更はありません。";return;}
    add(box,"h3",labels[outcome(e)]+" · "+(e.position+1)+"行目と次の行");
    cutBar(box,e.size,"観測",e.observed,"");
    for(const k of ["pair",m])cutBar(box,e.size,k==="pair"?"v6.8":names[m],e.cuts[k],exact(e,k)?"expected":"miss");
    if(e.position===e.gold[0])cutBar(box,e.size,"加工前",e.gold[1],"expected");
    if(!e.aligned)add(box,"p","対象の行か移動方向が違います。加工前は "+(e.gold[0]+1)+" 行目の "+e.gold[1]+" 語形目が切れ目です。");
    if(e.aligned)add(box,"p","加工前からのずれ　"+Math.abs(e.cuts.pair-e.gold[1])+" → "+Math.abs(e.cuts[m]-e.gold[1])+" 語形");
    add(box,"h3","他の位置を選んだ根拠");
    add(box,"p","v6.8の位置からの得点差が "+margin+" 以上で最大の候補を選びます。CとDは重みを掛ける前の差です。","muted");
    for(const o of e.options){
      const details=["A "+o.base.toFixed(4)];
      if(m!=="words")details.push("C "+(o[m==="shuffle"?"shuffle":"edges"]??"除外"));
      if(m!=="edges"&&m!=="shuffle")details.push("D "+(o[m==="rotate"?"rotate":"words"]??"除外"));
      add(box,"div",o.cut+" 語形目　"+(o.scores[m]??"対象外")+(o.cut===e.cuts[m]?"　✓ 選択":""),o.cut===e.cuts[m]?"note":"");
      add(box,"div",details.join("　"),"muted");
    }
  }
  function detail(){
    const study=studies[phase.value],m=mode.value,s=study.totals[m],base=study.totals.pair;
    const box=el("Report");
    box.replaceChildren();
    add(box,"p","加工 "+s.n+" 例の完全一致　"+base.exact+" → "+s.exact+" 件。位置を変えた "+s.changed+" 件を確認できます。");
    const prev=filter.value;
    filter.replaceChildren();
    const sets={};
    for(const [k,label] of Object.entries(labels)){
      sets[k]=study.examples.filter(e=>k==="worse"||k==="better"?crosses(e,m,k):outcome(e)===k);
      if(sets[k].length)add(filter,"option",label+" · "+sets[k].length+" 件").value=k;
    }
    if(sets[prev]?.length)filter.value=prev;
    filter.onchange=()=>{
      const rows=sets[filter.value]||[];
      picker.replaceChildren();
      filter.disabled=picker.disabled=!rows.length;
      for(const e of rows)add(picker,"option","例 "+(e.index+1)+" · "+e.cuts.pair+" → "+e.cuts[m]);
      picker.onchange=()=>trace(rows[picker.selectedIndex]);
      picker.onchange();
    };
    filter.onchange();
  }
  function render(){
    const box=el("Summary"),m=mode.value,s=summary.totals[m];
    box.replaceChildren();
    add(box,"p","最終3言語対の加工 "+s.n+" 例。提案 "+s.answered+" 件（"+pct(s.answered/s.n)+"）、保留 "+(s.n-s.answered)+" 件。");
    const cards=add(box,"div",null,"contextCards");
    for(const k of ["pair",m]){
      const card=add(cards,"div",null,"card"),r=summary.totals[k];
      add(card,"strong",k==="pair"?"v6.8":names[k]);
      add(card,"div","完全一致 "+r.exact+" 件 · 全例の "+pct(r.exact/r.n));
      add(card,"div","提案中の一致率 "+pct(r.exact/r.answered));
      add(card,"div","±2語形以内 "+r.near+" 件　5語形以上のずれ "+r.far+" 件","muted");
    }
    add(box,"p","新たに正解 "+s.won+" 件、失った正解 "+s.lost+" 件。未加工 "+summary.controls.clean[m].n+" 記事への誤提案は "+summary.controls.clean[m].answered+" 件です。");
    const final=Object.entries(studies).filter(([p])=>p!=="en-it").flatMap(([,v])=>v.examples);
    const count=k=>final.filter(e=>crosses(e,m,k)).length;
    add(box,"p","5語形以上のずれを "+count("better")+" 件防ぎ、別の "+count("worse")+" 件で新たに生じました。");
    add(box,"div",summary.selected?names[summary.selected]+"が採用条件を満たしました。":"CとDの併用では5語形以上のずれが増え、採用を見送りました。利用者向けにはv6.8を維持します。","note");
    detail();
  }
  phase.onchange=detail;
  mode.onchange=render;
  render();
}
fetch("data/local.json").then(r=>r.json()).then(localReview).catch(()=>{
  $("localSummary").textContent="切れ目の比較を読み込めませんでした。";
});
