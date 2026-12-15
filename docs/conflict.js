"use strict";
(() => {
  const methods={v60:"v6.0 · 再検査前",local_only:"候補の2行だけ",surroundings_only:"周囲の行だけ",v61:"v6.1 · 両方"};
  const pair=p=>(p+1)+"行と"+(p+2)+"行";
  const fmt=x=>x==null?"計算不可":(x>0?"+":"")+x.toFixed(6);
  function trace(e,condition){
    const box=$("conflictTrace");
    box.replaceChildren();
    const gold=e.actual==null?{clean:"未加工",wrong:"別章",random:"行順を無作為化"}[condition]:pair(e.actual)+"を交換";
    const held=e.reasons.length>0, hit=e.actual===e.position;
    add(box,"p","試験条件　"+gold);
    add(box,"strong",pair(e.position)+"の交換を"+(held?"保留":"維持")+"　／　"+
        (hit?(held?"正解を失った":"正解を維持"):(held?"誤答を保留に戻した":"誤検出が残った")));
    const grid=add(box,"div",null,"contextChoices");
    for(const [name,value,rule] of [
      ["候補の2行",e.lexical_delta,"交換後と元の語対応の差が −0.020 以下なら反証"],
      ["周囲の "+e.surrounding_rows+" 行",e.surrounding_margin,"前後にずらした対照との差が +0.005 以下、または6行未満なら裏付け不足"]
    ]){
      const card=add(grid,"div");
      add(card,"div",name);
      add(card,"strong",fmt(value));
      add(card,"div",rule,"muted");
    }
    if(e.reasons.includes("lexical_conflict"))add(box,"p","語対応が元の順序を支持しています。別の対訳資料でこの2行の語形を確認してください。");
    if(e.reasons.includes("insufficient_surrounding_support"))add(box,"p","周囲の対応が弱いため、文書の組み合わせと行境界を先に確認してください。");
    if(!held)add(box,"p","保留条件に該当しませんでした。この検査だけで交換の正しさは保証できません。");
  }
  function render(studies){
    const study=studies[$("conflictPhase").value], key=$("conflictCase").value;
    const stats=study.metrics[key], box=$("conflictReport"), picker=$("conflictPair");
    const examples=key==="near"?study.examples.swap.filter(s=>s.near):study.examples[key];
    box.replaceChildren();
    add(box,"p","対象 "+stats.v60.n+" 件 ／ 交換候補 "+examples.length+" 件 ／ 保留に戻した候補 "+(examples.length-stats.v61.local)+" 件");
    const cards=add(box,"div",null,"contextCards");
    for(const [id,label] of Object.entries(methods)){
      const row=stats[id], card=add(cards,"div",null,"card");
      add(card,"strong",label);
      if(key!=="random"){
        add(card,"div","正解 "+row.correct+"　誤答 "+row.wrong+"　保留 "+row.held);
        add(card,"div","回答率 "+pct(1-row.held/row.n)+"　失った正解 "+row.lost,"muted");
      }
      if(!["swap","near"].includes(key))add(card,"div","交換の誤検出 "+row.local+" 件　"+pct(row.local/row.n));
    }
    $("conflictPanel").hidden=!examples.length;
    picker.replaceChildren();
    examples.forEach((e,i)=>add(picker,"option","例 "+(e.index+1)+" · "+(e.reasons.length?"保留":"維持")+" · "+pair(e.position)).value=i);
    picker.onchange=()=>trace(examples[picker.selectedIndex],key);
    if(examples.length)picker.onchange();
    else add(box,"p","再検査の対象となる交換候補はありません。");
  }
  fetch("data/conflict.json").then(r=>r.json()).then(({studies})=>{
    const total=(key,method,field)=>["vi-uk","hr-ht"].reduce((n,p)=>n+studies[p].metrics[key][method][field],0);
    const values=(key,field)=>["v60","v61"].map(m=>total(key,m,field)+"件").join(" → ");
    $("conflictSummary").textContent="最終2群 "+total("swap","v60","n")+" 章。行順を無作為化した対照の誤検出は "+values("random","local")+
      "。交換位置の正解は "+values("swap","correct")+"、保留は "+values("swap","held")+"。";
    $("conflictPhase").onchange=$("conflictCase").onchange=()=>render(studies);
    render(studies);
  }).catch(()=>{$("conflictReport").textContent="再検査の結果を読み込めませんでした";});
})();
