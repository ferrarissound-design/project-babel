"use strict";
function cutComparison(id,names,baseline,fallback){
  const el=key=>$(id+key);
  const labels={all:"全例",won:"新たに一致",lost:"正解を失った例",kept:"一致を維持",miss:"どちらも不一致",held:"保留",veto:"Bが新候補を支持せず"};
  function tag(e,mode){
    if(!e.cuts)return "held";
    const [i,n]=e.gold, before=e.position===i&&e.cuts[baseline]===n, after=e.position===i&&e.cuts[mode]===n;
    return before?(after?"kept":"lost"):(after?"won":"miss");
  }
  function show(e,mode){
    const box=el("Trace"), [i,n]=e.gold;
    box.replaceChildren();
    add(box,"h3",labels[tag(e,mode)]+"　／　"+(e.case==="early"?"前行を短く加工":"後行を短く加工"));
    function pair(j,answer,gold){
      const a=e.counts[j-12], total=a+e.counts[j-11];
      add(box,"strong","右側の "+(j+1)+"・"+(j+2)+" 行目");
      cutBar(box,total,"観測",a,"");
      if(answer){
        for(const key of [baseline,mode])cutBar(box,total,names[key],e.cuts[key],gold&&e.cuts[key]===n?"expected":"miss");
      }
      if(gold)cutBar(box,total,"正解",n,"expected");
    }
    if(e.cuts)pair(e.position,true,i===e.position);
    if(e.position!==i)pair(i,false,true);
    if(!e.cuts)add(box,"p","元の診断で区切りを提示できず、再推定の対象外です。");
    else if(e.veto[mode]!=null)add(box,"p","前行を "+e.veto[mode]+" 語形とする案は資料Bの支持が足りず、"+names[baseline]+" の候補を残しました。");
    else if(e.position!==i)add(box,"p","最初に選んだ行の組が違うため、切れ目だけでは修正できません。");
    else add(box,"p","正解からのずれ　"+Math.abs(e.cuts[baseline]-n)+" → "+Math.abs(e.cuts[mode]-n)+" 語形");
    const evidence=e.evidence?.[mode];
    if(evidence){
      add(box,"h3","資料Aでの候補位置の根拠");
      if(mode!=="pair"){
        add(box,"div","直前の語が行末に出た回数　"+evidence.end_count+" / "+evidence.end_total);
        add(box,"div","直後の語が行頭に出た回数　"+evidence.start_count+" / "+evidence.start_total);
      }
      if(mode!=="edge"){
        add(box,"div","候補をまたぐ語の組　"+evidence.adjacent+" 回（独立とした期待値 "+evidence.expected.toFixed(2)+" 回）");
        add(box,"div","この組を切ることによる減点　"+evidence.pair_penalty.toFixed(4));
        if(mode==="pair")add(box,"div","以前の位置での減点　"+e.priorPenalty.toFixed(4),"muted");
      }
      if(mode==="shuffled")add(box,"p","無作為に並べた語順での集計です。","muted");
    }
  }
  function render(study){
    const mode=el("Mode").value, rows=study.examples, m=study.metrics;
    const box=el("Report"), filter=el("Filter"), picker=el("Pair");
    const count=(key,k)=>m.early[key][k]+m.late[key][k];
    box.replaceChildren();
    add(box,"p",rows.length+" 例のうち回答 "+count(baseline,"answered")+" 例、保留 "+(rows.length-count(baseline,"answered"))+" 例。全方式で共通です。");
    const cards=add(box,"div",null,"contextCards");
    for(const [k,label] of Object.entries(names)){
      const card=add(cards,"div",null,"card");
      add(card,"strong",label);
      add(card,"div","完全一致 "+count(k,"exact")+"（"+pct(count(k,"exact")/rows.length)+"）　±2語形 "+count(k,"near"));
      if(k!==baseline)add(card,"div","新たに一致 "+count(k,"won")+"　失った正解 "+count(k,"lost"),"muted");
    }
    add(box,"p","対照での提案数（各 "+m.clean[baseline].n+" 例）　未加工 "+m.clean[baseline].answered+"　交換 "+m.swap[baseline].answered+"　複雑な乱れ "+m.disorder[baseline].answered+"　別章 "+m.wrong[baseline].answered+"　無作為化 "+m.random[baseline].answered);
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
  fetch("data/"+id+".json").then(r=>r.json()).then(({studies,summary})=>{
    const k=summary.selected||fallback, before=summary.totals[baseline], after=summary.totals[k];
    el("Summary").textContent="最終 "+before.n+" 例での完全一致は、"+names[baseline]+" の "+before.exact+" 例から「"+names[k]+"」で "+after.exact+" 例。"+(summary.selected?"この方式を任意機能として選択しました。":"採用基準には届きませんでした。");
    const phase=el("Phase"), mode=el("Mode");
    mode.value=k;
    phase.onchange=mode.onchange=()=>render(studies[phase.value]);
    phase.onchange();
  }).catch(()=>{el("Report").textContent="切れ目の比較結果を読み込めませんでした。";});
}
cutComparison("cut",{v66:"v6.6",style:"表記の手掛かり",local:"3行の長さ",both:"3行と表記"},"v66","both");
cutComparison("lexical",{style:"v6.7",pair:"隣接語のみ",edge:"行頭・行末のみ",joint:"行頭・行末と隣接語",shuffled:"参照語順を無作為化"},"style","joint");
