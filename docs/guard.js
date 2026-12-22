"use strict";
function guardReview({summary,studies,margin}){
  const el=k=>$("guard"+k),mode=el("Mode"),phase=el("Phase"),filter=el("Filter"),picker=el("Pair");
  const names={window:"Eで最大5語形を確認",fallback:"Eで不明なときはDも参照"};
  const source=m=>m==="span"?"span":m.startsWith("rotate_")?"rotated":"real";
  const status={move:"伸ばした行を支持",stay:"反対の行を支持",uncertain:"優劣は不明",overlap:"重複のため除外"};
  const same=(e,m)=>e.cuts[m]===e.cuts.combined;
  const distance=(e,m)=>Math.abs(e.cuts[m]-e.gold[1]);
  const hit=(e,m)=>e.aligned&&distance(e,m)===0;
  function show(e){
    const box=el("Trace"),m=mode.value;
    box.replaceChildren();
    if(!e){box.textContent="該当する例はありません。";return;}
    const g=e.guard,check=g[source(m)],front=e.cuts.combined>e.cuts.pair;
    add(box,"h3",same(e,m)?"v7.4の変更を維持":"v6.8の位置に戻す");
    add(box,"p",(e.position+1)+"・"+(e.position+2)+" 行目。観測は前行 "+e.observed+" 語形。v7.4はv6.8から"+(front?"前行":"後行")+"を "+Math.abs(e.cuts.combined-e.cuts.pair)+" 語形伸ばす案です。");
    for(const [k,label] of [["pair","v6.8"],["combined","v7.4"],[m,"再評価後"]]){
      cutBar(box,e.size,label,e.cuts[k],hit(e,k)?"expected":"miss");
    }
    if(e.position===e.gold[0])cutBar(box,e.size,"加工前",e.gold[1],"expected");
    if(!e.aligned)add(box,"p","行対または方向が違います。加工前の切れ目は "+(e.gold[0]+1)+" 行目の "+e.gold[1]+" 語形目です。");
    const title=source(m)==="rotated"?"資料Eの対応をずらした対照":"資料E";
    add(box,"div",title+"　"+status[check.status],"note");
    if(check.delta!=null){
      add(box,"p",check.count+" 語形（重複を除き "+check.distinct+" 種類）。伸ばした行 "+check.destination+" − 反対の行 "+check.origin+" ＝ "+check.delta);
      add(box,"div","差が +"+margin+" 以上なら支持、−"+margin+" 以下なら反証。得点は確率ではありません。","muted");
    }
    if(m.endsWith("fallback"))add(box,"p","資料Dの差 "+g.prior+"。Eで優劣が不明な場合だけ、Dの差が +"+margin+" 以上なら変更を維持します。");
  }
  function detail(){
    const study=studies[phase.value],m=mode.value,r=study.totals[m],t=study.totals,box=el("Report");
    box.replaceChildren();
    add(box,"p","加工 "+r.n+" 例の完全一致（v6.8 → v7.4 → 再評価後）　"+t.pair.exact+" → "+t.combined.exact+" → "+r.exact+" 件。");
    add(box,"p","v7.4で位置が変わった "+t.combined.changed+" 件のうち "+r.changed+" 件を維持しました。");
    const categories=[
      ["kept","変更を維持",e=>same(e,m)],
      ["back","元の案に戻す",e=>!same(e,m)],
      ["won","v6.8から新たに一致",e=>same(e,m)&&hit(e,m)],
      ["lost","v6.8の正解を失う",e=>same(e,m)&&hit(e,"pair")],
      ["prevented","v7.4の大きなずれを防止",e=>e.aligned&&distance(e,"combined")>=5&&distance(e,m)<5],
      ["added","v7.4から大きなずれが発生",e=>e.aligned&&distance(e,"combined")<5&&distance(e,m)>=5]
    ];
    const sets={},last=filter.value;
    filter.replaceChildren();
    for(const [k,title,test] of categories){
      sets[k]=study.examples.filter(test);
      if(sets[k].length)add(filter,"option",title+" · "+sets[k].length+" 件").value=k;
    }
    if(sets[last]?.length)filter.value=last;
    filter.onchange=()=>{
      const rows=sets[filter.value]||[];
      picker.replaceChildren();
      filter.disabled=picker.disabled=!rows.length;
      for(const e of rows)add(picker,"option","例 "+(e.index+1)+" · "+status[e.guard[source(m)].status]);
      picker.onchange=()=>show(rows[picker.selectedIndex]);
      picker.onchange();
    };
    filter.onchange();
  }
  function render(){
    const m=mode.value,t=summary.totals,r=t[m],box=el("Summary");
    box.replaceChildren();
    add(box,"p","最終3言語対で加工 "+r.n+" 例。提案 "+r.answered+" 件（"+pct(r.answered/r.n)+"）、保留 "+(r.n-r.answered)+" 件。");
    const cards=add(box,"div",null,"contextCards");
    for(const [k,label] of [["pair","v6.8"],["combined","v7.4"],[m,"再評価後"]]){
      const card=add(cards,"div",null,"card"),s=t[k];
      add(card,"strong",label);
      add(card,"div","完全一致 "+s.exact+" 件");
      add(card,"div","全例の "+pct(s.exact/s.n)+" · 提案の "+pct(s.exact/s.answered));
      add(card,"div","5語形以上のずれ "+s.far+" 件","muted");
    }
    const large=summary.large[m];
    add(box,"p","v6.8と比べて新たに "+r.won+" 件が一致し、正解を "+r.lost+" 件失いました。5語形以上のずれを "+large.prevented+" 件防ぎ、別の "+large.added+" 件で生じました。");
    add(box,"div",summary.selected?"採用条件を満たした任意機能　"+names[summary.selected]:"採用条件を満たした方式はありません。","note");
    detail();
  }
  if(summary.selected)mode.value=summary.selected;
  phase.onchange=detail;
  mode.onchange=render;
  render();
}
fetch("data/guard.json").then(r=>r.json()).then(guardReview).catch(()=>{
  $("guardSummary").textContent="行の端の検証を読み込めませんでした。";
});
