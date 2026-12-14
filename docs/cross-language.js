"use strict";
(() => {
  const languages={final:["日本語","スペイン語"],dev:["英語","ラテン語"]};
  function plot(item,alternate){
    const box=$("profilePlot"), m=item.match, names=languages[$("crossPhase").value];
    const toggle=$("profileSwitch");
    toggle.hidden=!item.expected;
    toggle.textContent=alternate?"採用した相手に戻る":"正しい相手と比較";
    box.replaceChildren();
    const a=item.left, b=alternate?item.expected:item.right;
    const x=a.filter((_,i)=>alternate||i!==m.skip_left);
    const y=b.filter((_,i)=>alternate||i!==m.skip_right);
    const id=alternate?item.expected_id:m.right;
    add(box,"p",alternate?"採点後に確認した正しい組":item.correct?"正解表と一致":"誤採用した組");
    add(box,"span",names[0]+" "+m.left+"（実線）","first");
    add(box,"span","　"+names[1]+" "+id+"（破線）","second");
    const ns="http://www.w3.org/2000/svg";
    const svg=document.createElementNS(ns,"svg");
    svg.setAttribute("viewBox","0 0 600 190");
    svg.setAttribute("role","img");
    svg.setAttribute("aria-label","各文書内の最長行を基準に、行の長さの変化を比較");
    for(const [index,values] of [x,y].entries()){
      const max=Math.max(...values,1);
      const line=document.createElementNS(ns,"polyline");
      line.setAttribute("points",values.map((n,i)=>[12+576*i/Math.max(1,values.length-1),176-160*n/max].join(",")).join(" "));
      line.setAttribute("fill","none");
      line.setAttribute("stroke",index?"var(--accent)":"var(--ok)");
      line.setAttribute("stroke-width","3.5");
      if(index)line.setAttribute("stroke-dasharray","9 5");
      svg.append(line);
    }
    box.append(svg);
    add(box,"p","左から順に各行の長さを表示。縦軸は各文書の最長行を基準にしています。","muted");
    if(!alternate){
      const skipped=m.skip_left!=null?names[0]+"の"+(m.skip_left+1)+"行目":m.skip_right!=null?names[1]+"の"+(m.skip_right+1)+"行目":null;
      if(skipped)add(box,"p","照合時に "+skipped+" を除外しました。");
      if(m.best_offsets>1)add(box,"p","欠落位置の候補が複数あるため全行を表示しました。");
      add(box,"div","行の長短の一致 "+m.agree+" / "+m.comparisons+" 組。探索数を考慮した偶然の一致確率の上限 "+m.bound.toExponential(2)+"（行順が無作為の場合）。");
    }
    detailJSON(box,"元の行ごとの文字数",{[names[0]]:a,[names[1]]:b});
  }
  function render(data){
    const phase=$("crossPhase").value, choice=$("crossCase").value;
    const study=data[phase], result=study.metrics[choice], audit=study.cases[choice];
    const box=$("crossReport"), picker=$("profilePair"), examples=audit.examples;
    box.replaceChildren();
    add(box,"p","左 "+result.left+" 文書 ／ 右 "+result.right+" 文書 ／ 正しい組 "+result.truth);
    for(const [id,name] of [["v54","v5.4　行の長短と順序"],["sorted","長さの分布のみ"],["count","行数だけで一意に一致"]]){
      const card=add(box,"div",null,"card"), r=result[id];
      add(card,"strong",name);
      add(card,"div","正解 "+r.correct+"　誤採用 "+r.wrong+"　未回収 "+r.missed);
      if(result.truth)add(card,"div","適中率 "+pct(r.precision)+"　再現率 "+pct(r.recall)+"　F1 "+r.f1.toFixed(3));
      else add(card,"div","左文書に対する誤検出率 "+pct(r.wrong/result.left));
      add(card,"div","保留　左 "+r.held_left+" ／ 右 "+r.held_right,"muted");
      if(choice==="partial")add(card,"div","相手がない文書の誤採用　左 "+r.unpaired_left_claims+" ／ 右 "+r.unpaired_right_claims);
      if(id==="v54"){
        const h=audit.held;
        add(card,"p","左側の保留理由　行数が範囲外 "+(h.length||0)+"　証拠不足 "+(h.insufficient||0)+"　競合 "+(h.ambiguous||0));
        if(result.truth){
          const details=add(card,"details");
          add(details,"summary","行数別の回収結果");
          for(const group of ["0-7","8-14","15-24","25-200"]){
            const [hit,total]=audit.lengths[group];
            add(details,"p",group+" 行　"+hit+" / "+total+" 組");
          }
        }
      }
    }
    $("profilePanel").hidden=!examples.length;
    picker.replaceChildren();
    examples.forEach(({match:m,correct},i)=>add(picker,"option",m.left+" → "+m.right+(correct?" · 正解":" · 誤採用")).value=i);
    if(!examples.length)return;
    let alternate=false;
    picker.onchange=()=>{alternate=false; plot(examples[picker.selectedIndex],alternate)};
    $("profileSwitch").onclick=()=>{alternate=!alternate;plot(examples[picker.selectedIndex],alternate)};
    picker.onchange();
  }
  fetch("data/cross-language.json").then(r=>r.json()).then(data=>{
    $("crossPhase").onchange=$("crossCase").onchange=()=>render(data);
    render(data);
  }).catch(()=>{$("crossReport").textContent="集計を読み込めませんでした"});
})();
