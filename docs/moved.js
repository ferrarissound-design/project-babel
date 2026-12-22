"use strict";
function movedReview({summary,studies,margin}){
  const el=k=>$("moved"+k);
  const mode=el("Mode"), phase=el("Phase"), filter=el("Filter"), picker=el("Pair");
  const labels={restored_exact:"正しい修正が復活",restored_wrong:"誤答が復活",near:"復活した誤答 · 1〜2語形ずれ",
    over:"復活した誤答 · 移しすぎ",under:"復活した誤答 · 移し足りない",other:"復活した誤答 · 行対や方向が違う",
    held_exact:"正解を保留",held_wrong:"誤答を保留",
    clean_added:"未加工の誤提案が復活",clean_removed:"未加工の誤提案を防止",clean:"未加工への全提案"};
  const names={move:"移動先を支持",stay:"移動元を支持",uncertain:"根拠不足",overlap:"対象行の重複で除外"};
  function outcome(e){
    const proposal=e.decisions[mode.value];
    if(proposal===e.decisions.first)return "";
    if(!e.gold)return proposal==null?"clean_removed":"clean_added";
    const ok=e.position===e.gold[0]&&e.gold[1]===e.decisions.pair;
    return (proposal==null?"held_":"restored_")+(ok?"exact":"wrong");
  }
  // Descriptive audit only. It uses the key after scoring, never for decisions.
  function error(e){
    if(outcome(e)!=="restored_wrong")return null;
    const [i,n]=e.gold, k=e.decisions.pair;
    if(i!==e.position||(k-e.observed)*(n-e.observed)<=0)return {kind:"other"};
    const difference=Math.abs(k-e.observed)-Math.abs(n-e.observed);
    return {kind:difference>0?"over":"under",size:Math.abs(difference)};
  }
  function show(e){
    const box=el("Trace"), k=e.decisions.pair, proposal=e.decisions[mode.value];
    box.replaceChildren();
    add(box,"h3",labels[outcome(e)]||"未加工で判断を維持");
    add(box,"p","右側の "+(e.position+1)+"・"+(e.position+2)+" 行目。前行を "+e.observed+" 語形から "+k+
      " 語形に変える案です。"+(k>e.observed?"後行から前行へ":"前行から後行へ")+" "+Math.abs(k-e.observed)+" 語形を移します。");
    const issue=error(e);
    if(issue)add(box,"div",issue.kind==="other"?"対象の行対または修正方向が異なります。":
      "移すべき語形数に対して "+issue.size+" 語形"+(issue.kind==="over"?"多く移しました。":"足りませんでした。"),"note");
    const status=n=>n==null?"保留":"修正を提案";
    add(box,"div","資料Cのみ　"+status(e.decisions.first)+"（元の位置の得点差 "+(e.edge??"比較対象外")+"）");
    add(box,"div","選択した方式　"+status(proposal));
    add(box,"h3","資料D　"+names[e.real.status]);
    if(e.real.delta!=null){
      add(box,"div","移動元 "+e.real.origin+"　移動先 "+e.real.destination+"　差 "+e.real.delta);
      add(box,"div","重複を除いた "+e.real.distinct+" 種類を調べ、移動先から移動元の得点を引きます。+"+margin+
        " 以上で移動先、−"+margin+" 以下で移動元を支持します。","muted");
      add(box,"p","対訳をずらした対照　"+names[e.rotated.status]+"（差 "+e.rotated.delta+"）");
    }
    add(box,"p",e.gold?"加工前の区切りは右側 "+(e.gold[0]+1)+" 行目の "+e.gold[1]+" 語形目です。":"未加工のため、試験上は修正不要です。");
  }
  function render(){
    const box=el("Summary"), m=mode.value, stats=summary.totals, clean=summary.controls.clean;
    box.replaceChildren();
    add(box,"p","最終3言語対の未加工 "+clean.pair.n+" 記事と、同じ記事で前後にずらした "+stats.pair.n+" 例を比較しました。");
    const cards=add(box,"div",null,"contextCards");
    for(const [k,name] of [["pair","v6.8"],["first","資料Cのみ"],[m,"選択した方式"],["rotate_"+m,"Dの対訳をずらした対照"]]){
      const card=add(cards,"div",null,"card"), s=stats[k];
      add(card,"strong",name);
      add(card,"div","未加工への誤提案 "+clean[k].answered+" 件");
      add(card,"div","加工例の完全一致 "+s.exact+" 件（"+pct(s.exact/s.n)+"）");
      add(card,"div","加工例の提案 "+s.answered+" 件　保留 "+s.held+" 件","muted");
    }
    const c=summary.changes[m];
    add(box,"p","資料Cのみと比べ、正解 "+c.restored_exact+" 件と誤答 "+c.restored_wrong+" 件が復活しました。新たに正解 "+c.held_exact+" 件と誤答 "+c.held_wrong+" 件を保留しました。");
    const errors=Object.entries(studies).filter(([p])=>p!=="en-it").flatMap(([,s])=>s.examples.map(error)).filter(Boolean);
    const n=k=>errors.filter(e=>e.kind===k).length;
    add(box,"h3","復活した誤答の内訳（採点後の分析）");
    add(box,"p","移しすぎ "+n("over")+" 件、移し足りない例 "+n("under")+" 件、行対や方向の誤り "+n("other")+
      " 件。行対と方向が合っていて1〜2語形ずれた例は "+errors.filter(e=>e.size<=2).length+" 件です。");
    add(box,"div",summary.selected?"採用条件を満たした方式があります。":"両候補とも採用条件に届かず、利用者向けの判定を維持しました。","note");
    detail();
  }
  function detail(){
    const study=studies[phase.value], box=el("Report"), m=mode.value;
    const base=study.totals.first, s=study.totals[m], clean=study.controls.clean;
    box.replaceChildren();
    add(box,"p","資料Cのみ → 選択した方式　未加工 "+clean.pair.n+" 記事への誤提案 "+clean.first.answered+" → "+clean[m].answered+
      " 件。加工 "+s.n+" 例で完全一致 "+base.exact+" → "+s.exact+" 件、±2語形以内 "+base.near+" → "+s.near+" 件。");
    add(box,"p","参照行対 A・B・C・D 各 "+study.lines.join(" / ")+" 組。Dから学んだ語の対応 "+study.associations[0]+" 組。","muted");
    const matches=(e,k)=>k==="clean"?!e.gold:k==="near"?error(e)?.size<=2:outcome(e)===k||error(e)?.kind===k;
    filter.replaceChildren();
    for(const [k,name] of Object.entries(labels)){
      const n=study.examples.filter(e=>matches(e,k)).length;
      if(n)add(filter,"option",name+" · "+n+"件").value=k;
    }
    filter.onchange=()=>{
      const rows=study.examples.filter(e=>matches(e,filter.value));
      picker.replaceChildren();
      for(const e of rows)add(picker,"option","例 "+(e.index+1)+" · "+(e.decisions[m]==null?"保留":"修正案"));
      picker.onchange=()=>show(rows[picker.selectedIndex]);
      picker.disabled=filter.disabled=!rows.length;
      if(rows.length)picker.onchange();
      else el("Trace").textContent="該当する例はありません。";
    };
    filter.onchange();
  }
  mode.onchange=render;
  phase.onchange=detail;
  render();
}
fetch("data/moved.json").then(r=>r.json()).then(movedReview).catch(()=>{
  $("movedSummary").textContent="移動する語の比較を読み込めませんでした。";
});
