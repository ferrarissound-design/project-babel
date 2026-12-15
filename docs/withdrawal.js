"use strict";
(() => {
  const reasons={
    contradicted:"複数の行に反証が残ったため、保留に戻しました。",
    fragile:"差の大きな行が少ないか、最大の差を除くと反証が弱くなるため、保持しました。",
    repeat_support:"初回の反復相関が0.30以上あるため、保持しました。",
    too_short:"比較できる後続行が4行未満のため、保持しました。",
    sparse_batch:"資料全体で一致する組が少ないため、追加撤回を止めました。"
  };
  function trace(item){
    const box=$("withdrawEvidence"), audit=item.audit;
    box.replaceChildren();
    add(box,"p","v5.7　"+item.left+" → "+item.before+"　／　v5.8　"+(item.withdrawn?"保留":item.before));
    add(box,"div","採点後の正解表　"+(item.gold??"相手なし")+"　／　平均差だけなら"+(item.mean?"撤回":"保持"));
    if(!audit){
      add(box,"p","v5.7 で比較に使える後続行がないか、別の判断があったため、追加撤回の対象外です。");
      return;
    }
    add(box,"p",reasons[audit.reason],"note");
    const rows=add(box,"div",null,"withdrawRows");
    const peak=Math.max(...audit.differences);
    const scale=Math.max(peak,.6);
    audit.differences.forEach((value,i)=>{
      const line=add(rows,"div",null,"withdrawLine");
      add(line,"span",(13+i)+"行");
      const track=add(line,"div",null,"withdrawTrack");
      const fill=add(track,"i");
      fill.style.width=pct(value/scale);
      add(track,"b").style.left=pct(.30/scale);
      add(line,"span",value.toFixed(3));
      if(i===audit.differences.indexOf(peak))add(line,"small","最大");
    });
    add(box,"p","縦線は差0.30の位置。各行の文字数の対数から、同じ文書の先頭12行の平均対数文字数を引き、左右で差を取ります。","muted");
    add(box,"div","0.30を超える行　"+audit.hits+" ／ "+audit.differences.length);
    add(box,"div","最大の1行を除いた平均　"+(audit.trimmed==null?"—":audit.trimmed.toFixed(3)));
    add(box,"div","初回の反復相関　"+item.repeat.toFixed(3));
    add(box,"p","比較できる行が4行以上あり、差が0.30を超える行が3行以上、最大を除いた平均が0.32超、反復相関が0.30未満のときだけ撤回します。","muted");
  }
  function render(data){
    const phase=$("withdrawPhase").value, select=$("withdrawCase"), study=data[phase];
    select.disabled=phase==="ja-es";
    if(select.disabled)select.value="full";
    const key=select.value, row=study.metrics[key], detail=study.cases[key];
    const box=$("withdrawReport"), picker=$("withdrawPair");
    box.replaceChildren();
    if(select.disabled)add(box,"p","過去の日西試験の再検査です。最終成績に含めません。");
    if(key==="absent")add(box,"p","先頭の行長が似た文書を誤って組ませ、元の相手を両側から除きました。");
    add(box,"p","左 "+row.left+" 文書　右 "+row.right+" 文書　正しい組 "+row.truth);
    const cards=add(box,"div",null,"reviewCards");
    for(const [method,name] of [["v57","v5.7 の判定"],["mean","平均差だけで撤回"],["v58","v5.8 の判定"]]){
      const m=row[method], card=add(cards,"div",null,"card");
      add(card,"strong",name);
      const bar=add(card,"div",null,"bar");
      add(bar,"i").style.width=pct(m.correct/row.left);
      add(bar,"i").style.width=pct(m.wrong/row.left);
      add(card,"div","正解 "+m.correct+"　誤答 "+m.wrong+"　保留 "+m.held_left);
      add(card,"div","適中率 "+pct(m.precision)+"　再現率 "+pct(m.recall));
      if(method!=="v57"){
        add(card,"p","誤答の撤回 "+m.retracted+"　正解の損失 "+m.lost);
        add(card,"div","誤答撤回率 "+pct(m.retraction_rate));
      }
    }
    add(box,"p","資料全体の合格組 "+detail.reciprocal+" ／ "+Math.max(row.left,row.right)+
      (detail.eligible?"　追加検査を実施":"　20%未満のため追加撤回を停止"));
    const items=detail.samples;
    $("withdrawPanel").hidden=!items.length;
    picker.replaceChildren();
    items.forEach((item,i)=>{
      const outcome=item.gold===item.before?"正解":"誤答";
      add(picker,"option",item.left+" · "+outcome+"を"+(item.withdrawn?"撤回":"保持")).value=i;
    });
    picker.onchange=()=>trace(items[picker.selectedIndex]);
    if(items.length)picker.onchange();
  }
  fetch("data/withdrawal.json").then(r=>r.json()).then(data=>{
    const s=data.summary;
    const losses=["nl-sv","mi-pl"].reduce((n,k)=>n+data[k].metrics.absent.v58.lost,0);
    $("withdrawSummary").textContent="相手を除いた人工試験の2群合計で、誤答"+s.errors+"件中"+s.retracted+
      "件を撤回しました。正解の損失は"+losses+"件です。";
    $("withdrawPhase").onchange=$("withdrawCase").onchange=()=>render(data);
    render(data);
  }).catch(()=>{$("withdrawReport").textContent="撤回試験の結果を読み込めませんでした"});
})();
