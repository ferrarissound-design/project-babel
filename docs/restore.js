"use strict";
(() => {
  const status={all:"全例",exact:"6行とも正解",incorrect:"復元順に誤り",partial:"部分回答",none:"無回答"};
  const cases={block:"区間移動",rotate:"全体左2行",swap:"隣接交換",clean:"未加工",wrong:"別章",disorder:"複雑な乱れ",random:"無作為化"};
  const kind=e=>{
    const r=e.result;
    if(!r||!r.original_positions.some(v=>v!==null))return "none";
    if(!r.read_right_in_order)return "partial";
    return r.original_positions.every((v,i)=>v===e.gold[i])?"exact":"incorrect";
  };
  function line(box,label,values,expected,cls=""){
    add(box,"div",label,"muted");
    const grid=add(box,"div",null,"blockOrder "+cls);
    values.forEach((v,i)=>{
      const style=v===null?"blank":!expected?"":v===expected[i]?"good":"bad";
      const cell=add(grid,"span",v===null?"–":cls?v.toFixed(3):v+1,style);
      if(expected)cell.title=v===null?"保留":v===expected[i]?"正解":"誤答";
    });
  }
  function showOrder(box,e){
    add(box,"h3",status[kind(e)]);
    line(box,"観測した順に見た元の行番号（正解）",e.gold);
    if(!e.result){
      add(box,"p","旧版が「複雑な乱れ」と判定しなかったため、行順の復元は行いませんでした。");
      return;
    }
    const r=e.result;
    line(box,"推定した元の行番号（– は保留）",r.original_positions,e.gold);
    line(box,"その位置を禁止したときの得点の低下",r.gaps,null,"gaps");
    add(box,"p","差が0.035未満なら位置を保留します。表示は小数点以下3桁に丸めています。","muted");
    if(r.read_right_in_order){
      line(box,"元の順序に戻すために右側を読む順",r.read_right_in_order,e.gold.map((_,i)=>e.gold.indexOf(12+i)+12));
      if(kind(e)==="incorrect")add(box,"p","赤い番号は正解と異なります。得点差が十分でも、候補を誤ることがあります。");
    }else add(box,"p","位置の確定しない行があるため、読む順番は提示していません。");
  }
  function showEdge(box,e){
    const [i,n,k]=e.interval;
    add(box,"h3",cases[e.case]+"の試験　／　"+(e.held?"保留へ変更":"元の判定を維持"));
    add(box,"div","v6.3 の候補　"+(i+1)+"〜"+(i+n)+"行を左に"+k+"行移動");
    add(box,"div","先頭の差 "+e.deltas[0]+"　末尾の差 "+e.deltas[1]);
    add(box,"p","いずれかが −0.020 以下なら保留する実験です。"+(e.correct===null?"無作為化のため正解率は評価しません。":e.correct?"元の移動候補は正解でした。":"元の移動候補は誤答でした。"));
  }
  function render(data){
    const study=data.studies[$("restorePhase").value], report=study.metrics;
    const order=$("restoreMode").value==="order", box=$("restoreReport"), filter=$("restoreFilter"), picker=$("restorePair");
    box.replaceChildren();
    filter.replaceChildren();
    if(order){
      const {raw,selective:s}=report.restoration;
      add(box,"p","複雑な乱れ "+s.n+" 件 ／ 旧版が検出 "+raw.full+" 件 ／ 完全一致 "+s.exact+" 件");
      const cards=add(box,"div",null,"contextCards");
      for(const [label,r] of [["最高点を常に採用",raw],["v6.4 · 不確かな行を保留",s]]){
        const card=add(cards,"div",null,"card");
        add(card,"strong",label);
        add(card,"div","完全一致 "+r.exact+"　復元順に誤り "+r.incorrect);
        add(card,"div","部分回答 "+r.partial+"　無回答 "+r.none);
        add(card,"div","6行の回答率 "+pct(r.full/r.n)+"　適中率 "+pct(r.full?r.exact/r.full:null),"muted");
      }
      add(box,"p","位置を提示した "+s.placed+" 行のうち "+s.right+" 行が正解。部分回答だけでは "+s.partial_placed+" 行中 "+s.partial_right+" 行が正解です。");
    }else{
      const held=study.edges.filter(e=>e.held);
      add(box,"p","区間移動の候補 "+study.edges.length+" 件 ／ 保留へ変更 "+held.length+" 件 ／ 失った正解 "+held.filter(e=>e.correct).length+" 件");
      add(box,"p","両端の検査は最終2群で誤答の削減につながらず、通常の診断には採用していません。","muted");
    }
    const rows=order?study.examples:study.edges;
    const tag=order?kind:e=>e.held?"held":"kept";
    const labels=order?status:{all:"全例",held:"保留へ変更",kept:"元の判定を維持"};
    for(const [key,label] of Object.entries(labels)){
      const n=key==="all"?rows.length:rows.filter(e=>tag(e)===key).length;
      if(n)add(filter,"option",label+" · "+n+"件").value=key;
    }
    $("restorePanel").hidden=!rows.length;
    filter.onchange=()=>{
      const chosen=rows.filter(e=>filter.value==="all"||tag(e)===filter.value);
      picker.replaceChildren();
      chosen.forEach((e,i)=>add(picker,"option","例 "+(e.index+1)+" · "+labels[tag(e)]).value=i);
      picker.onchange=()=>{
        const trace=$("restoreTrace");
        trace.replaceChildren();
        (order?showOrder:showEdge)(trace,chosen[picker.selectedIndex]);
      };
      if(chosen.length)picker.onchange();
    };
    filter.onchange();
  }
  fetch("data/restore.json").then(r=>r.json()).then(data=>{
    const sum=key=>["sr-tpi","nn-eo"].reduce((n,p)=>n+data.studies[p].metrics.restoration.selective[key],0);
    $("restoreSummary").textContent="最終 "+sum("n")+" 章。6行すべての順番を提示した "+sum("full")+" 章のうち "+sum("exact")+" 章が完全一致。部分回答は "+sum("partial")+" 章、無回答は "+sum("none")+" 章でした。";
    $("restorePhase").onchange=$("restoreMode").onchange=()=>render(data);
    render(data);
  }).catch(()=>{$("restoreReport").textContent="復元の結果を読み込めませんでした";});
})();
