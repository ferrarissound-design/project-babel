"use strict";
(() => {
  const names={clean:"変更なし",missing:"欠損",split:"分割",join:"結合",swap:"交換",wrong:"文書の取り違え",held:"保留",random:"無作為化"};
  function label(kind,pos){
    return names[kind]+(pos==null?"":" · 左の"+(pos+1)+"行目");
  }
  function trace(kind,[pos,choice,index,left,right]){
    const box=$("damageTrace");
    box.replaceChildren();
    add(box,"p","診断　"+label(choice,index));
    add(box,"p","試験条件　"+label(kind,pos),"note");
    const sides=add(box,"div",null,"damageSides");
    [left,right].forEach((values,s)=>{
      const column=add(sides,"div",null,"damageColumn");
      add(column,"strong",s?"右 · 観測値":"左 · 基準");
      const rows=values.slice();
      if(s&&kind==="missing")rows.splice(pos-12,0,null);
      rows.forEach((value,i)=>{
        const width=kind==="swap"||(s?kind==="split":kind==="join")?2:1;
        const active=pos!=null&&12+i>=pos&&12+i<pos+width;
        const row=add(column,"div",null,"damageRow"+(active?" mark":""));
        const shifted=s&&kind==="missing"&&12+i>pos;
        add(row,"span",value==null?"—":13+i-Number(shifted));
        if(value!=null)add(row,"i").style.width=pct(value/Math.max(...values));
        else add(row,"span","欠損");
        add(row,"span",value??"—");
      });
    });
  }
  function summarize(data){
    const phase=$("damagePhase").value, kind=$("damageCase").value;
    const study=data[phase], examples=study.samples[kind], panel=$("damageReport");
    panel.replaceChildren();
    const cards=add(panel,"div",null,"damageCards");
    for(const [key,name] of [["fixed","固定位置の対照"],["v59","v5.9 · 行のずれを検査"]]){
      const card=add(cards,"div",null,"card"), m=study.metrics[key][kind];
      add(card,"strong",name);
      if(kind==="random"){
        add(card,"div","局所破損の誤検出 "+m.local+" ／ "+m.n+" 件");
        add(card,"div","誤検出率 "+pct(m.local/m.n));
        continue;
      }
      const answered=m.n-m.held;
      const bar=add(card,"div",null,"bar");
      add(bar,"i").style.width=pct(m.correct/m.n);
      add(bar,"i").style.width=pct(m.wrong/m.n);
      add(card,"div","正解 "+m.correct+"　誤答 "+m.wrong+"　保留 "+m.held);
      add(card,"div","適中率 "+pct(answered?m.correct/answered:null)+"　回答率 "+pct(answered/m.n));
      add(card,"div","全体正解率 "+pct(m.correct/m.n)+"　種類の一致 "+m.type+" 件");
    }
    const picker=$("damageExample");
    picker.replaceChildren();
    examples.forEach(([pos,choice,index],i)=>{
      const outcome=choice==="held"?"保留":kind==="random"?names[choice]:choice===kind&&index===pos?"正解":"誤答";
      add(picker,"option","例 "+(i+1)+" · "+outcome).value=i;
    });
    picker.onchange=()=>trace(kind,examples[picker.selectedIndex]);
    $("damagePanel").hidden=false;
    picker.onchange();
  }
  fetch("data/damage.json").then(r=>r.json()).then(data=>{
    $("damagePhase").onchange=$("damageCase").onchange=()=>summarize(data);
    summarize(data);
  }).catch(()=>{$("damageReport").textContent="行の診断結果を読み込めませんでした"});
})();
