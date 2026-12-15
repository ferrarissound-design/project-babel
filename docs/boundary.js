"use strict";
(() => {
  const cases={clean:"未加工",swap:"隣接交換",disorder:"複雑な乱れ",wrong:"別章",random:"無作為化",early:"前の行を短く加工",late:"後の行を短く加工"};
  const prior={clean:"正常",swap:"隣接交換",block:"区間移動",disorder:"複雑な乱れ",wrong:"別章",held:"保留"};
  const labels={all:"全例",saved:"不要な行移動を撤回し正解",exact:"区切りまで一致",near:"1〜2語形の差",far:"3語形以上の差",error:"行または方向の誤り",held:"保留",control:"対照での提案",veto:"Bで支持不足"};
  const moved=e=>["swap","block","disorder"].includes(e.base);
  function tag(e){
    const c=e.check;
    if(!c)return "held";
    if(!c.supported)return "veto";
    if(!e.gold)return "control";
    if(e.gold[0]!==c.position||(c.cut>c.observed)!==(e.case==="early"))return "error";
    const delta=Math.abs(c.cut-e.gold[1]);
    return delta===0?"exact":delta<=2?"near":"far";
  }
  const matches=(e,k)=>k==="all"||k===tag(e)||(k==="saved"&&moved(e)&&["exact","near","far"].includes(tag(e)));
  function show(e){
    const box=$("boundaryTrace"), c=e.check;
    box.replaceChildren();
    add(box,"h3",cases[e.case]+"　／　"+labels[tag(e)]);
    add(box,"p","v6.5 の判定　"+(prior[e.base]||e.base)+(matches(e,"saved")?"　→　行移動を保留":""));
    function pair(i,answer,gold){
      const a=e.counts[i-12], b=e.counts[i-11];
      add(box,"strong","右側の "+(i+1)+"・"+(i+2)+" 行目");
      function bar(label,n,style){
        add(box,"div",label+"　"+n+" ＋ "+(a+b-n)+" 語形");
        const el=add(box,"div",null,"cutBar "+style);
        el.setAttribute("aria-hidden","true");
        add(el,"span").style.flex=n;
        add(el,"span").style.flex=a+b-n;
      }
      bar("観測",a,"");
      if(answer)bar(c.supported?"推定":"Aの候補（保留）",c.cut,c.supported&&gold!==c.cut?"miss":"");
      if(gold!=null)bar("正解",gold,"expected");
    }
    if(c)pair(c.position,true,e.gold?.[0]===c.position?e.gold[1]:null);
    if(e.gold&&e.gold[0]!==c?.position)pair(e.gold[0],false,e.gold[1]);
    if(c){
      add(box,"p","最善の並べ替えとの得点差　+"+c.order_margin);
      add(box,"div","語の対応の改善　A "+c.lexical_gain+" ／ B "+(c.second_gain??"検査不可"),"muted");
      if(!c.supported)add(box,"p","Bの根拠が不足し、元の判定を維持しました。");
      if(!e.gold)add(box,"p","この対照では区切りを動かしていません。");
    }else add(box,"p","資料Aで並べ替えと区別できるだけの証拠がそろいませんでした。");
  }
  function render(study){
    const m=study.metrics, rows=study.examples, box=$("boundaryReport");
    const filter=$("boundaryFilter"), picker=$("boundaryPair");
    box.replaceChildren();
    add(box,"p",m.early.both.n+" 章 × 2方向　参照行対 A "+study.lines[0]+" ／ B "+study.lines[1]);
    const cards=add(box,"div",null,"contextCards");
    for(const [method,label] of [["primary","Aのみ"],["both","AとBで検証"],["moves","行移動の提案だけ再検証"]]){
      const sum=k=>m.early[method][k]+m.late[method][k];
      const card=add(cards,"div",null,"card");
      add(card,"strong",label);
      add(card,"div","行と方向の正解 "+sum("correct")+" ／ 誤答 "+sum("wrong")+" ／ 保留 "+sum("held"));
      add(card,"div","区切りまで一致 "+sum("exact")+" ／ ±2語形以内 "+sum("near"));
      add(card,"div","不要な行移動 "+sum("moves")+" 件中 "+sum("saved")+" 件を撤回し正解","muted");
    }
    add(box,"p","対照での提案数（Aのみ → AとB → 行移動のみ）　"+["clean","swap","disorder","wrong","random"].map(k=>cases[k]+" "+["primary","both","moves"].map(t=>m[k][t].answered).join("→")).join("　"));
    filter.replaceChildren();
    for(const [k,label] of Object.entries(labels)){
      const n=rows.filter(e=>matches(e,k)).length;
      if(n)add(filter,"option",label+" · "+n+"件").value=k;
    }
    filter.onchange=()=>{
      picker.replaceChildren();
      const chosen=rows.filter(e=>matches(e,filter.value));
      for(const e of chosen)add(picker,"option","例 "+(e.index+1)+" · "+labels[tag(e)]);
      picker.onchange=()=>show(chosen[picker.selectedIndex]);
      picker.onchange();
    };
    if(rows.some(e=>matches(e,"saved")))filter.value="saved";
    filter.onchange();
  }
  fetch("data/boundary.json").then(r=>r.json()).then(({studies,summary})=>{
    const s=summary.shifts.both;
    $("boundarySummary").textContent="最終 "+s.n+" 例で、対象の行と修正方向は "+s.correct+" 例が正解（"+pct(s.correct/s.n)+"）。区切りまで一致したのは "+s.exact+" 例（"+pct(s.exact/s.n)+"）でした。主試験の採用基準は"+(summary.passed?"達成。":"未達。");
    const phase=$("boundaryPhase");
    phase.onchange=()=>render(studies[phase.value]);
    phase.onchange();
  }).catch(()=>{$("boundaryReport").textContent="区切りの検査結果を読み込めませんでした。";});
})();
