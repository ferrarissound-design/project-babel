"use strict";
function booksReview({summary,studies,thresholds}){
  const el=key=>$("books"+key);
  const phase=el("Phase"), mode=el("Mode"), picker=el("Pair"), filter=el("Filter");
  const title=name=>name.replaceAll("_"," ").replace("-"," / ");
  const languages=Array.from(phase.options).filter(o=>Object.keys(studies[o.value].works).length);
  const gates={clean:"未加工の削減数・割合",shuffled:"無作為化との差",controls:"他対照の非増加",
    exact:"完全一致の維持",balance:"防いだ誤提案と失った正解の差",answers:"提案数の維持",
    near:"±2語形以内の維持",languages:"3言語対以上での改善",works:"作品ごとの符号検定"};
  function render(){
    const box=el("Summary"), m=mode.value, control="shuffle_"+m;
    const s=summary.totals[m], old=summary.totals.pair, clean=summary.controls.clean, sign=summary.sign[m];
    box.replaceChildren();
    const cards=add(box,"div",null,"contextCards");
    function card(name,change,detail){
      const c=add(cards,"div",null,"card");
      add(c,"strong",name+"　"+change);
      add(c,"div",detail,"muted");
    }
    card("未加工の誤提案",clean.pair.answered+" → "+clean[m].answered+" 件",clean.pair.n+" 区間中　防いだ件数 "+clean[m].suspended);
    card("加工例の完全一致",old.exact+" → "+s.exact+" 件",s.n+" 例中　失った正解 "+s.lost+" 件");
    card("加工例の提案率",pct(old.answered/s.n)+" → "+pct(s.answered/s.n),"保留 "+old.held+" → "+s.held+" 件");
    card("±2語形以内",old.near+" → "+s.near+" 件","5語形以上のずれ "+old.far+" → "+s.far+" 件");
    add(box,"h3","未加工で防いだ誤提案と残った誤提案");
    add(box,"div","緑が防いだ件数、赤が残った件数。棒の全長は元の誤提案数です。","muted");
    const max=Math.max(1,...languages.map(o=>studies[o.value].controls.clean.pair.answered));
    for(const o of languages){
      const a=studies[o.value].controls.clean;
      const item=add(box,"div",null,"bookRate");
      add(item,"strong",o.text+"　"+a.pair.n+" 区間");
      add(item,"div","防いだ "+a[m].suspended+" 件　残った "+a[m].answered+" 件");
      const bar=add(item,"div",null,"bar");
      for(const n of [a[m].suspended,a[m].answered])add(bar,"i").style.width=100*n/max+"%";
    }
    add(box,"p","資料Cの語順を無作為化すると、未加工の誤提案は "+clean[control].answered+" 件。通常の語順でより多く防げた作品は "+sign.wins+
      "、同数 "+sign.ties+"、少なかった作品は "+sign.losses+"。片側符号検定 p = "+Number(sign.p.toPrecision(4))+"（基準 0.025 以下）。");
    const failed=Object.entries(summary.tests[m]).filter(([,ok])=>!ok).map(([k])=>gates[k]);
    add(box,"div",failed.length?"採用条件で未達の項目　"+failed.join("、"):"この方式は事前の条件を全て満たしました。","note");
    detail();
  }
  function detail(){
    const box=el("Report"), study=studies[phase.value], m=mode.value;
    const s=study.totals[m], old=study.totals.pair, clean=study.controls.clean;
    box.replaceChildren();
    add(box,"p","未加工 "+clean.pair.n+" 区間の誤提案 "+clean.pair.answered+" → "+clean[m].answered+" 件。加工 "+s.n+
      " 例の提案 "+old.answered+" → "+s.answered+" 件、完全一致 "+old.exact+" → "+s.exact+" 件、±2語形以内 "+old.near+" → "+s.near+" 件。");
    if(Object.keys(study.works).length){
      const list=add(box,"details");
      add(list,"summary","作品別の未加工の結果（"+Object.keys(study.works).length+" 作品）");
      for(const [name,w] of Object.entries(study.works)){
        const row=add(list,"div",null,"bookRate");
        add(row,"div",title(name));
        add(row,"div",w.n+" 区間　誤提案 "+w.pair+" → "+w[m]+" 件　無作為化 "+w["shuffle_"+m]+" 件","muted");
      }
    }
    const outcome=e=>!e.gold?"clean":e.decisions[m]!=null?"unchanged":
      e.position===e.gold[0]&&e.decisions.pair===e.gold[1]?"lost":"held";
    const rows=study.cases.filter(e=>outcome(e)===filter.value);
    picker.replaceChildren();
    picker.disabled=rows.length===0;
    for(const e of rows)add(picker,"option","例 "+(e.index+1)+" · "+(e.decisions[m]==null?"保留":"提案を維持"));
    if(!rows.length)add(picker,"option","該当なし");
    picker.onchange=()=>{
      const trace=el("Trace"), e=rows[picker.selectedIndex];
      trace.replaceChildren();
      if(!e){add(trace,"p","この条件に該当する例はありません。");return;}
      if(e.work)add(trace,"h3",title(e.work));
      add(trace,"p","右側の "+(e.position+1)+"・"+(e.position+2)+" 行目。前行は元の位置で "+e.observed+" 語形、第1案で "+e.decisions.pair+
        " 語形"+(m==="both"?"、別案で "+e.joint+" 語形":"")+"。");
      const score=r=>Object.entries(r).filter(([k])=>k==="pair"||m==="both").map(([k,v])=>
        (k==="pair"?"第1案 ":"別案 ")+(typeof v==="number"?v:"比較対象外")).join(" ／ ");
      add(trace,"div","元の位置から各案の得点を引いた差が全て "+thresholds[m]+" 以上なら保留。同じ位置は一度だけ比較します。");
      add(trace,"div","資料C　"+score(e.witness));
      add(trace,"div","語順無作為化　"+score(e.shuffled),"muted");
      add(trace,"p",e.gold?"加工前は右側の "+(e.gold[0]+1)+" 行目が "+e.gold[1]+" 語形です。":"未加工のため、試験上は修正不要です。");
    };
    picker.onchange();
  }
  mode.onchange=render;
  phase.onchange=filter.onchange=detail;
  render();
}
fetch("data/books.json").then(r=>r.json()).then(booksReview).catch(()=>{
  $("booksSummary").textContent="作品別の検証結果を読み込めませんでした。";
});
