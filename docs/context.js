"use strict";
(() => {
  const methods=["v59","local","unordered","v60"];
  const labels=["v5.9 · 長さ","反復を追加","別資料も使用 · 語順なし","v6.0 · 全特徴"];
  const names={clean:"変更なし",held:"保留",wrong:"別章の疑い",random:"無作為化"};
  const pair=p=>(p+1)+"行と"+(p+2)+"行";
  const answer=([kind,pos])=>kind==="swap"?pair(pos):names[kind];
  function trace(example,condition){
    const box=$("contextTrace"), c=example.contrast;
    box.replaceChildren();
    add(box,"p","試験条件　"+(example.position==null?names[condition]:pair(example.position)+"を交換"));
    const list=add(box,"div",null,"contextChoices");
    example.answers.forEach((row,i)=>{
      const cell=add(list,"div");
      add(cell,"div",labels[i],"muted");
      add(cell,"strong",answer(row));
    });
    if(!c){
      add(box,"p","この例は追加検査の対象外です。v5.9 の判定を維持しました。");
      return;
    }
    add(box,"h3",pair(c.position)+"を入れ替えたときの変化");
    const j=c.position-12;
    for(const [side,label] of [[0,"左"],[1,"右"]]){
      const sizes=example.lengths[side];
      add(box,"div",label+"の観測値　"+sizes[j]+"文字 ／ "+sizes[j+1]+"文字");
    }
    const entries=[["行長",c.length_gain],["反復",.24*c.repeat_gain],["語対応",3*c.lexical_gain]];
    const scale=Math.max(.1,...entries.map(([,v])=>Math.abs(v)));
    const chart=add(box,"div",null,"contextChart");
    for(const [name,v] of entries){
      const line=add(chart,"div",null,"contextLine");
      add(line,"span",name);
      const track=add(line,"div"), bar=add(track,"i");
      const w=50*Math.abs(v)/scale;
      bar.style.width=w+"%";
      bar.style.left=(v<0?50-w:50)+"%";
      bar.style.background=v<0?"var(--bad)":"var(--ok)";
      add(line,"span",(v>0?"+":"")+v.toFixed(3));
    }
    add(box,"strong","合計 "+c.gain.toFixed(3)+"　次点との差 "+c.margin.toFixed(3));
    add(box,"p","右に伸びるほど交換を支持し、左ほど元の順序を支持します。合計0.30以上、次点差0.12以上など複数の条件を満たすときだけ交換を提案します。","muted");
  }
  function render(data){
    const study=data[$("contextPhase").value], key=$("contextCase").value;
    const stats=study.metrics[key], box=$("contextReport"), picker=$("contextPair");
    const samples=key==="near"?study.examples.swap.filter(s=>s.near):study.examples[key];
    box.replaceChildren();
    add(box,"p","対象 "+stats.v60.n+" 件 ／ 別資料 "+study.reference+" 行対 ／ 語形対応候補 "+study.associations+" 組");
    const cards=add(box,"div",null,"contextCards");
    methods.forEach((method,i)=>{
      const m=stats[method], card=add(cards,"div",null,"card");
      add(card,"strong",labels[i]);
      if(key==="random"){
        add(card,"div","交換の誤検出 "+m.local+" 件　"+pct(m.local/m.n));
        return;
      }
      const bar=add(card,"div",null,"bar");
      add(bar,"i").style.width=pct(m.correct/m.n);
      add(bar,"i").style.width=pct(m.wrong/m.n);
      add(card,"div","正解 "+m.correct+"　誤答 "+m.wrong+"　保留 "+m.held);
      add(card,"div","適中率 "+pct(m.held===m.n?null:m.correct/(m.n-m.held))+"　回答率 "+pct(1-m.held/m.n));
      if(i)add(card,"div","旧版から正解に "+m.new_correct+"　正解を喪失 "+m.lost,"muted");
    });
    $("contextPanel").hidden=!samples.length;
    picker.replaceChildren();
    samples.forEach((e,i)=>add(picker,"option","例 "+(e.index+1)+" · "+answer(e.answers[3])).value=i);
    picker.onchange=()=>trace(samples[picker.selectedIndex],key);
    if(samples.length)picker.onchange();
  }
  fetch("data/context.json").then(r=>r.json()).then(data=>{
    const count=method=>["cs-tl","da-et"].reduce((n,k)=>n+data[k].metrics.swap[method].correct,0);
    $("contextSummary").textContent="最終2群の交換位置の正解は、長さのみで"+count("v59")+"件、全特徴で"+count("v60")+"件、語順なしで"+count("unordered")+"件でした。語順の追加効果は確認できませんでした。";
    $("contextPhase").onchange=$("contextCase").onchange=()=>render(data);
    render(data);
  }).catch(()=>{$("contextReport").textContent="文脈の診断結果を読み込めませんでした"});
})();
