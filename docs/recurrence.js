"use strict";
(() => {
  function matrix(parent,name,values,n,peaks) {
    const panel=add(parent,"div");
    add(panel,"h3",name);
    const map=add(panel,"div",null,"repeatMap");
    map.style.gridTemplateColumns="repeat("+(n+1)+",minmax(0,1fr))";
    map.setAttribute("role","img");
    map.setAttribute("aria-label",name+"の反復分布。枠で示した行の組は図の下に記載しています。");
    add(map,"span","");
    for(let i=1;i<=n;i++)add(map,"span",i);
    const max=Math.max(...values,0.001);
    for(let i=0;i<n;i++){
      add(map,"span",i+1);
      for(let j=0;j<n;j++){
        const tile=add(map,"span",null,"tile");
        if(i===j)continue;
        const a=Math.min(i,j), b=Math.max(i,j);
        const value=values[a*(2*n-a-1)/2+b-a-1];
        const amount=Math.round(7+86*Math.max(0,value/max));
        tile.style.background="color-mix(in srgb, var(--ok) "+amount+"%, var(--card))";
        if(peaks.some(([x,y])=>a===x&&b===y))tile.classList.add("hot");
        tile.title=(i+1)+"行と"+(j+1)+"行　標準化した値 "+value;
      }
    }
  }
  function plot(example,phase){
    const box=$("repeatPlot"), row=example.link;
    const labels=phase==="final"?["日本語","スペイン語"]:["英語","ラテン語"];
    box.replaceChildren();
    add(box,"p","長さの相関 "+row.length.toFixed(3)+"　反復位置の相関 "+row.repeat.toFixed(3)+"　次点との差 "+row.margin.toFixed(3));
    const maps=add(box,"div",null,"repeats");
    ["left","right"].forEach((side,i)=>matrix(maps,labels[i]+" · "+row[side],example[side],example.size,row.repeated_pairs));
    add(box,"p","両方で反復が強い組　"+row.repeated_pairs.map(([x,y])=>(x+1)+"行と"+(y+1)+"行").join(" ／ "));
  }
  function render(data){
    const phase=$("repeatPhase").value, key=$("repeatCase").value;
    const study=data[phase], stats=study.metrics[key], samples=study.examples[key];
    const box=$("repeatReport"),picker=$("repeatPair");
    box.replaceChildren();
    add(box,"p","左 "+stats.left+" 文書 ／ 右 "+stats.right+" 文書 ／ 正しい組 "+stats.truth);
    for(const [name,label] of [["v55","v5.5　長さと反復位置で追加"],["length","長さだけで追加"],["v54","v5.4　元の照合"]]){
      const m=stats[name], card=add(box,"div",null,"card");
      add(card,"strong",label);
      add(card,"div","正解 "+m.correct+"　誤採用 "+m.wrong+"　未回収 "+m.missed);
      if(stats.truth){
        const bar=add(card,"div",null,"bar");
        add(bar,"i").style.width=pct(m.correct/stats.left);
        add(bar,"i").style.width=pct(m.wrong/stats.left);
        add(card,"div","適中率 "+pct(m.precision)+"　再現率 "+pct(m.recall)+"　F1 "+(m.f1==null?"—":m.f1.toFixed(3)));
      } else add(card,"div","左文書あたりの誤検出率 "+pct(m.wrong/stats.left));
      if(name!=="v54")add(card,"div","追加分　正解 "+m.added_correct+" ／ 誤採用 "+m.added_wrong);
      add(card,"div","保留　左 "+m.held_left+" ／ 右 "+m.held_right,"muted");
      if(key==="partial")add(card,"div","相手のない文書の誤採用　左 "+m.unpaired_left_claims+" ／ 右 "+m.unpaired_right_claims,"muted");
    }
    $("repeatPanel").hidden=!samples.length;
    picker.replaceChildren();
    samples.forEach(({link:m,correct},i)=>add(picker,"option",m.left+" → "+m.right+(correct?" · 正解":" · 誤採用")).value=i);
    if(samples.length){
      picker.onchange=()=>plot(samples[picker.selectedIndex],phase);
      picker.onchange();
    }
  }
  fetch("data/recurrence.json").then(r=>r.json()).then(data=>{
    $("repeatPhase").onchange=$("repeatCase").onchange=()=>render(data);
    render(data);
  }).catch(()=>{$("repeatReport").textContent="集計を読み込めませんでした"});
})();
