"use strict";
(() => {
  const labels={v61:"v6.1 · 基準",gain:"得点の差だけ",mutual:"双方向も検査",v62:"v6.2 · 周囲も検査"};
  const failures={low_gain:"改善幅が小さい",close_rival:"次点と僅差",weak_match:"他の行も有力",opposed_match:"片方の裏付けが弱い",
    weak_surroundings:"周囲の裏付けが弱い",unusable_tail:"重複・参照行の再利用・語形の欠落"};
  const pair=i=>(i+1)+"行と"+(i+2)+"行";
  function matrix(box,e){
    const table=add(box,"table",null,"recoveryMatrix");
    add(table,"caption","左の行（縦） × 右の行（横）");
    const row=add(table,"tr");
    add(row,"th","行");
    for(let i=13;i<=18;i++)add(row,"th",i).scope="col";
    const max=Math.max(1,...e.matrix.flat());
    e.matrix.forEach((values,i)=>{
      const tr=add(table,"tr");
      add(tr,"th",i+13).scope="row";
      values.forEach((v,j)=>{
        const mark=Math.min(i,j)===e.position-12&&Math.abs(i-j)===1;
        const td=add(tr,"td",v,mark?"candidate":i===j?"original":"");
        td.style.background="color-mix(in srgb, var(--ok) "+(36*v/max)+"%, var(--bg))";
        if(mark)td.setAttribute("aria-label","交換候補 "+v);
      });
    });
    add(box,"p","語対応得点を1,000倍して丸めた値です。濃いほど対応が強く、点線は元の順序、実線は最有力の交換候補です。","muted");
  }
  function trace(e,key,accidental){
    const box=$("recoveryTrace");
    box.replaceChildren();
    const actual=e.actual==null?{clean:"未加工",wrong:"別章",random:"行順を無作為化",rotate:"後続全体を2行移動"}[key]:pair(e.actual)+"を交換";
    add(box,"p","試験条件　"+actual);
    add(box,"strong",e.adopted?pair(e.position)+"に変更　／　"+(e.actual===e.position?"位置まで正解":"誤検出"):"未加工の判定を維持");
    const extra=accidental.find(a=>a.index===e.index);
    if(extra)add(box,"p","採点後に確認すると、無作為化した後続6行が偶然 "+pair(extra.position)+" だけを交換した並びでした。採点は変更していません。");
    if(e.reasons.length)add(box,"p","変更しなかった理由　"+e.reasons.map(r=>failures[r]).join("、"));
    if(!e.matrix)return;
    matrix(box,e);
    const fmt=x=>x==null?"計算不可":x.toFixed(6);
    add(box,"div","交換による改善 "+fmt(e.gain)+"　次点差 "+fmt(e.runner_gap));
    add(box,"div","双方向の差 "+fmt(e.mutual_gap)+"　弱い組の差 "+fmt(e.weaker_gap));
    add(box,"div","周囲 "+e.surrounding_rows+" 行の差 "+fmt(e.surrounding_margin));
  }
  function render(studies){
    const study=studies[$("recoveryPhase").value], key=$("recoveryCase").value;
    const box=$("recoveryReport"), picker=$("recoveryPair"), report=study.metrics[key];
    const examples=key==="near"?study.examples.swap.filter(e=>e.near):study.examples[key];
    box.replaceChildren();
    add(box,"p","対象 "+report.v61.n+" 件 ／ 未加工判定 "+examples.length+" 件 ／ 交換に変更 "+report.v62.added+" 件");
    const cards=add(box,"div",null,"contextCards");
    for(const [id,label] of Object.entries(labels)){
      const r=report[id], card=add(cards,"div",null,"card");
      add(card,"strong",label);
      if(!["random","rotate"].includes(key)){
        add(card,"div","正解 "+r.correct+"　誤答 "+r.wrong+"　保留 "+r.held);
        add(card,"div","全体正解率 "+pct(r.correct/r.n)+"　回答率 "+pct(1-r.held/r.n),"muted");
      }
      if(["swap","near"].includes(key))add(card,"div","新たな正解 "+r.new_correct+"　失った正解 "+r.lost);
      else add(card,"div","交換の誤検出 "+r.local+" 件　"+pct(r.local/r.n));
    }
    $("recoveryPanel").hidden=!examples.length;
    picker.replaceChildren();
    examples.forEach((e,i)=>add(picker,"option","例 "+(e.index+1)+" · "+(e.adopted?pair(e.position)+"を交換":"未加工を維持")).value=i);
    picker.onchange=()=>trace(examples[picker.selectedIndex],key,study.accidental);
    if(examples.length)picker.onchange();
    else add(box,"p","旧版で未加工と判定された例はありません。");
  }
  fetch("data/recovery.json").then(r=>r.json()).then(({studies})=>{
    const sum=(k,m,f)=>["pt-mg","sq-sl"].reduce((s,p)=>s+studies[p].metrics[k][m][f],0);
    const sequence=(k,f)=>["v61","v62"].map(m=>sum(k,m,f)+"件").join(" → ");
    $("recoverySummary").textContent="最終 "+sum("swap","v61","n")+" 章。交換位置の正解は "+sequence("swap","correct")+
      "。未加工での誤検出は "+sequence("clean","local")+"、無作為化での誤検出は "+sequence("random","local")+"。";
    $("recoveryPhase").onchange=$("recoveryCase").onchange=()=>render(studies);
    render(studies);
  }).catch(()=>{$("recoveryReport").textContent="交換の見落としの試験結果を読み込めませんでした";});
})();
