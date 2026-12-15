"use strict";
(() => {
  const names={v66:"v6.6",style:"表記の手掛かり",local:"3行の長さ",both:"3行と表記"};
  const labels={all:"全例",won:"新たに一致",lost:"正解を失った例",kept:"一致を維持",miss:"どちらも不一致",held:"保留",veto:"Bが新候補を支持せず"};
  function tag(e,mode){
    if(!e.cuts)return "held";
    const [i,n]=e.gold, before=e.position===i&&e.cuts.v66===n, after=e.position===i&&e.cuts[mode]===n;
    return before?(after?"kept":"lost"):(after?"won":"miss");
  }
  function show(e,mode){
    const box=$("cutTrace"), [i,n]=e.gold;
    box.replaceChildren();
    add(box,"h3",labels[tag(e,mode)]+"　／　"+(e.case==="early"?"前行を短く加工":"後行を短く加工"));
    function pair(j,answer,gold){
      const a=e.counts[j-12], total=a+e.counts[j-11];
      add(box,"strong","右側の "+(j+1)+"・"+(j+2)+" 行目");
      cutBar(box,total,"観測",a,"");
      if(answer){
        for(const key of ["v66",mode])cutBar(box,total,names[key],e.cuts[key],gold&&e.cuts[key]===n?"expected":"miss");
      }
      if(gold)cutBar(box,total,"正解",n,"expected");
    }
    if(e.cuts)pair(e.position,true,i===e.position);
    if(e.position!==i)pair(i,false,true);
    if(!e.cuts)add(box,"p","元の診断で区切りを提示できず、再推定の対象外です。");
    else if(e.veto[mode]!=null)add(box,"p","前行を "+e.veto[mode]+" 語形とする案は資料Bの支持が足りず、v6.6 の候補を残しました。");
    else if(e.position!==i)add(box,"p","最初に選んだ行の組が違うため、切れ目だけでは修正できません。");
    else add(box,"p","正解からのずれ　"+Math.abs(e.cuts.v66-n)+" → "+Math.abs(e.cuts[mode]-n)+" 語形");
  }
  function render(study){
    const mode=$("cutMode").value, rows=study.examples, m=study.metrics;
    const box=$("cutReport"), filter=$("cutFilter"), picker=$("cutPair");
    const count=(key,k)=>m.early[key][k]+m.late[key][k];
    box.replaceChildren();
    add(box,"p",rows.length+" 例のうち回答 "+count("v66","answered")+" 例、保留 "+(rows.length-count("v66","answered"))+" 例。全方式で共通です。");
    const cards=add(box,"div",null,"contextCards");
    for(const [k,label] of Object.entries(names)){
      const card=add(cards,"div",null,"card");
      add(card,"strong",label);
      add(card,"div","完全一致 "+count(k,"exact")+"（"+pct(count(k,"exact")/rows.length)+"）　±2語形 "+count(k,"near"));
      if(k!=="v66")add(card,"div","新たに一致 "+count(k,"won")+"　失った正解 "+count(k,"lost"),"muted");
    }
    add(box,"p","対照での提案数（各 "+m.clean.v66.n+" 例）　未加工 "+m.clean.v66.answered+"　交換 "+m.swap.v66.answered+"　複雑な乱れ "+m.disorder.v66.answered+"　別章 "+m.wrong.v66.answered+"　無作為化 "+m.random.v66.answered);
    if(study.removal){
      const r=study.removal;
      add(box,"p","追加試験 · 表記を一部消したときの完全一致（全 "+rows.length+" 例）");
      add(box,"div","小文字に統一 "+r.lower+"　記号と数字を除去 "+r.unmarked+"　両方を除去 "+r.plain);
      add(box,"p","検出済みの行対を固定し、採点後に表記への依存を調べた結果です。","muted");
    }
    const matches=(e,k)=>k==="all"||tag(e,mode)===k||(k==="veto"&&e.veto?.[mode]!=null);
    filter.replaceChildren();
    for(const [k,label] of Object.entries(labels)){
      const n=rows.filter(e=>matches(e,k)).length;
      if(n)add(filter,"option",label+" · "+n+"件").value=k;
    }
    filter.onchange=()=>{
      picker.replaceChildren();
      const chosen=rows.filter(e=>matches(e,filter.value));
      for(const e of chosen)add(picker,"option","例 "+(e.index+1)+" · "+labels[tag(e,mode)]);
      picker.onchange=()=>show(chosen[picker.selectedIndex],mode);
      picker.onchange();
    };
    if(rows.some(e=>matches(e,"won")))filter.value="won";
    filter.onchange();
  }
  fetch("data/cut.json").then(r=>r.json()).then(({studies,summary})=>{
    const k=summary.selected||"both", before=summary.totals.v66, after=summary.totals[k];
    $("cutSummary").textContent="最終 "+before.n+" 例での完全一致は、v6.6 の "+before.exact+" 例から「"+names[k]+"」で "+after.exact+" 例。"+(summary.selected?"この方式を任意機能として選択しました。":"採用基準には届きませんでした。");
    const phase=$("cutPhase"), mode=$("cutMode");
    mode.value=k;
    phase.onchange=mode.onchange=()=>render(studies[phase.value]);
    phase.onchange();
  }).catch(()=>{$("cutReport").textContent="切れ目の比較結果を読み込めませんでした。";});
})();
