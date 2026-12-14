"use strict";
(() => {
  const status={
    replaced:"相手を変更",withdrawn:"競合のため撤回して保留",blocked:"変更に必要な反証が不足",
    missing_or_reused:"比較できる新しい行が不足",unverified:"全条件を満たす候補なし",
    supported:"再検査で支持",sparse_batch:"資料全体の一致が少なく保留"
  };
  const num=x=>x==null?"—":x.toFixed(3);
  function profile(box,h){
    const group=add(box,"div",null,"shortChart");
    const max=Math.max(.01,...h.profiles.flat().map(Math.abs));
    const names=["左の文書","初回の相手","新候補"];
    h.profiles.forEach((values,i)=>{
      const block=add(group,"div");
      add(block,"strong",names[i]);
      for(let j=0;j<6;j++){
        const line=add(block,"div",null,"shortLine");
        add(line,"small",j+13);
        const track=add(line,"span");
        const v=values[j];
        if(v==null){track.textContent="—";continue;}
        const bar=add(track,"i"), width=Math.abs(v)/max*50;
        bar.style.width=width+"%";
        bar.style.left=(v<0?50-width:50)+"%";
        track.title=v.toFixed(3);
        track.setAttribute("role","img");
        track.setAttribute("aria-label",(j+13)+"行の相対長 "+track.title);
      }
    });
    add(box,"p","13〜18行の相対長。中央は先頭12行の対数平均です。左に伸びるほど短く、右ほど長く、横線は比較できない行です。","muted");
  }
  function evidence(h){
    const box=$("shortEvidence");
    box.replaceChildren();
    if(h.names)add(box,"p","日本語 "+h.names[0]+" ／ 初回のスペイン語 "+h.names[1]+" ／ 正解 "+h.names[2]);
    add(box,"p",status[h.decision]);
    const group=add(box,"div",null,"shortPath");
    for(const [label,value] of [["初回",h.before],["再検査後",h.after],["正解表",h.gold]]){
      const tile=add(group,"div");
      add(tile,"div",label,"muted");
      add(tile,"strong",value??"保留");
      if(value&&value!==h.gold)add(tile,"div","誤答","reviewWrong");
    }
    profile(box,h);
    for(const [title,item] of [["旧対応",h.old],["候補",h.candidate],["採点後に確認した正解の組",h.gold_fit]]){
      if(!item||(item===h.gold_fit&&h.candidate?.right===h.gold))continue;
      add(box,"strong",title+(item.right?" · "+item.right:""));
      add(box,"div","共通 "+item.shared+" 行 ／ 差 "+num(item.error)+" ／ 相関 "+num(item.correlation));
      if(item.repeat!=null)add(box,"div","初回の反復相関 "+num(item.repeat),"muted");
    }
    if(h.displaced_by)add(box,"p","初回の相手は "+h.displaced_by+" と対応");
    add(box,"p","差は後続行の相対長の平均絶対差です。候補には差0.26以下、相関0.65以上を含む条件があります。4行未満では相関を算出しません。","muted");
  }
  function render(data){
    const phase=$("shortPhase").value, selector=$("shortCase"), retrospective=phase==="ja-es";
    if(retrospective)selector.value="natural";
    selector.disabled=retrospective;
    const study=data[phase], key=selector.value, row=study.metrics[key], samples=study.examples[key]||[];
    const box=$("shortReport"), picker=$("shortPair");
    box.replaceChildren();
    if(retrospective)add(box,"p","過去の誤対応の再検査です。初回の組が v5.5 と同じことを確認しています。");
    add(box,"p",study.metrics.truth+" 章 ／ 初回採用 "+(row.prior.correct+row.prior.wrong)+" 組");
    const cards=add(box,"div",null,"reviewCards");
    for(const [method,name] of [["v56","従来のまま · v5.6"],["length","反復を除いた場合"],["v57","長さと反復 · v5.7"]]){
      const m=row[method], card=add(cards,"div",null,"card");
      add(card,"strong",name);
      const bar=add(card,"div",null,"bar");
      add(bar,"i").style.width=pct(m.correct/study.metrics.truth);
      add(bar,"i").style.width=pct(m.wrong/study.metrics.truth);
      add(card,"div","正解 "+m.correct+"　誤答 "+m.wrong+"　保留 "+m.held_left);
      add(card,"div","適中率 "+pct(m.precision)+"　再現率 "+pct(m.recall));
      add(card,"p",row.prior.wrong?"訂正 "+m.corrected+" ／ "+row.prior.wrong+" 件":"訂正対象なし");
      add(card,"div","正解の損失 "+m.lost+"　保留へ "+m.to_held);
      add(card,"div","別の誤答へ "+m.wrong_to_wrong);
    }
    if(key==="natural"&&!row.prior.wrong)add(box,"p","初回の誤答がなく、この資料だけでは自然誤答の訂正力を判定できません。");
    if(!["natural","stress"].includes(key))add(box,"p","再検査による変更 "+row.v57.changed+" 件");
    $("shortPanel").hidden=!samples.length;
    picker.replaceChildren();
    samples.forEach((h,i)=>add(picker,"option",h.left+" · "+(h.after===h.gold?"訂正":h.after?"誤答":"保留")).value=i);
    picker.onchange=()=>evidence(samples[picker.selectedIndex]);
    if(samples.length)picker.onchange();
  }
  fetch("data/short-review.json").then(r=>r.json()).then(data=>{
    const s=data.summary;
    $("shortSummary").textContent="最終2群の自然誤答は1件で、再検査で訂正しました。行順を崩した対照の変更は延べ"+s.control_count+"組中"+s.changes+"件です。";
    $("shortPhase").onchange=$("shortCase").onchange=()=>render(data);
    render(data);
  }).catch(()=>{$("shortReport").textContent="短い続きの検査結果を読み込めませんでした"});
})();
