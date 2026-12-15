"use strict";
(() => {
  const decisions={
    supported:"後続行でも支持",replaced:"相手を変更",withdrawn:"他の対応と競合し撤回",
    unverified:"十分な候補がなく保持",blocked:"旧対応への反証が足りず保持",
    sparse_batch:"文書群全体で一致が少なく保持",missing_or_reused:"比較可能な未使用行が足りず保持"
  };
  function showEvidence(h){
    const box=$("reviewEvidence");
    box.replaceChildren();
    add(box,"p",decisions[h.decision]);
    const group=add(box,"div",null,"reviewPath");
    for(const [label,value] of [["初回",h.before],["再検査後",h.after],["正解表",h.gold]]){
      const tile=add(group,"div");
      add(tile,"div",label,"muted");
      add(tile,"strong",value??"保留");
      if(value&&value!==h.gold)add(tile,"div","誤答","reviewWrong");
    }
    if(h.length!=null)add(box,"p","旧対応の後続行　長さの相関 "+h.length.toFixed(3)+" ／ 反復の相関 "+h.repeat.toFixed(3));
    if(h.displaced_by)add(box,"p","元の相手は "+h.displaced_by+" と対応");
    if(h.candidate){
      const c=h.candidate;
      add(box,"p","候補 "+c.right+"　長さの相関 "+c.length.toFixed(3)+
        (c.repeat==null?"（長さだけで通過）":" ／ 反復の相関 "+c.repeat.toFixed(3))+" ／ 次点差 "+c.margin.toFixed(3));
      if(c.repeated_pairs)add(box,"p","共通の反復位置　"+c.repeated_pairs.map(([a,b])=>(13+a)+"行と"+(13+b)+"行").join(" ／ "));
    }
  }
  function render(data){
    const study=data[$("reviewPhase").value], key=$("reviewCase").value;
    const report=study.metrics, stats=report[key], samples=study.examples[key];
    const box=$("reviewReport"), picker=$("reviewPair");
    box.replaceChildren();
    add(box,"p",report.truth+" 章 ／ 初回採用 "+(stats.prior.correct+stats.prior.wrong)+" 組");
    if(key==="natural"&&!stats.prior.wrong)
      add(box,"p","初回の誤答が0件のため、自然な誤りの訂正力は判定できません。");
    const cards=add(box,"div",null,"reviewCards");
    for(const [method,name] of [["prior","初回のまま"],["length","長さで再検査"],["v56","長さと反復で再検査"]]){
      const m=stats[method], card=add(cards,"div",null,"card");
      add(card,"strong",name);
      const bar=add(card,"div",null,"bar");
      add(bar,"i").style.width=pct(m.correct/report.truth);
      add(bar,"i").style.width=pct(m.wrong/report.truth);
      add(card,"div","正解 "+m.correct+"　誤答 "+m.wrong+"　保留 "+m.held_left);
      add(card,"div","適中率 "+pct(m.precision)+"　再現率 "+pct(m.recall));
      if(method==="prior")continue;
      add(card,"p",stats.prior.wrong?"訂正 "+m.corrected+" ／ "+stats.prior.wrong+" 件　"+pct(m.correction_rate):"訂正対象なし");
      add(card,"div","正解の損失 "+m.lost+"　保留へ "+m.to_held);
      add(card,"div","別の誤答へ "+m.wrong_to_wrong);
    }
    if(!samples.length&&key==="natural"){
      const button=add(box,"button","15%を交換した試験で変更履歴を見る →");
      button.onclick=()=>{ $("reviewCase").value="stress"; render(data); $("reviewCase").focus(); };
    }
    if(key.startsWith("shuffle"))add(box,"p","右側の後続行を並べ替えた3試行の変更率　"+pct(report.control_change_rate.v56)+" ／ 延べ "+report.control_count+" 組");
    $("reviewPanel").hidden=!samples.length;
    picker.replaceChildren();
    samples.forEach((h,i)=>add(picker,"option",h.left+" · "+(h.after===h.gold?"訂正":h.after?"誤答":"保留")).value=i);
    picker.onchange=()=>showEvidence(samples[picker.selectedIndex]);
    if(samples.length)picker.onchange();
  }
  fetch("data/recheck.json").then(r=>r.json()).then(data=>{
    $("reviewPhase").onchange=$("reviewCase").onchange=()=>render(data);
    render(data);
  }).catch(()=>{$("reviewReport").textContent="再検査結果を読み込めませんでした"});
})();
