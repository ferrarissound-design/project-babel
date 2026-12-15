"use strict";
(() => {
  const methods={v62:"v6.2",restricted:"区間移動まで",v63:"全720通り",guarded:"v6.3 · 初回の置換検査あり"};
  const names={clean:"未加工",wrong:"別章",random:"無作為化",held:"保留",disorder:"複雑な乱れ"};
  const reasons={weak_prefix:"初回の裏付けが弱い",low_gain:"改善が小さい",poor_fit:"行長のずれが大きい",
    close_rival:"次点と僅差",other_orders:"別の並びが有力",prefix_permutation:"初回の並びを変えても同等以上"};
  function answer([kind,pos]){
    if(kind==="swap")return (pos+1)+"・"+(pos+2)+"行を交換";
    if(kind==="block")return (pos[0]+1)+"〜"+(pos[0]+pos[1])+"行を左に"+pos[2]+"行移動";
    return names[kind];
  }
  function order(box,title,row){
    add(box,"strong",title+"　"+answer(row));
    if(!["swap","block","clean"].includes(row[0])){add(box,"div","行順の指定なし","muted");return;}
    const indices=[13,14,15,16,17,18], grid=add(box,"div",null,"blockOrder");
    if(row[0]!=="clean"){
      const [p,n,k]=row[0]==="swap"?[row[1],2,1]:row[1];
      const part=indices.slice(p-12,p-12+n);
      indices.splice(p-12,n,...part.slice(k),...part.slice(0,k));
    }
    indices.forEach((v,i)=>add(grid,"span",v,v!==i+13?"moved":""));
  }
  function trace(e){
    const box=$("blockTrace"), t=e.trace;
    box.replaceChildren();
    add(box,"p","数字は元の行番号です。太枠は位置の変わった行を示します。","muted");
    order(box,"実際",e.gold);
    order(box,"v6.2",e.answers[0]);
    order(box,"v6.3",e.answers[3]);
    add(box,"div","区間移動まで　"+answer(e.answers[1])+" ／ 全720通り　"+answer(e.answers[2]),"muted");
    if(!t){add(box,"p","追加検査の対象外です。元の判断を残しました。");return;}
    add(box,"h3","最も得点の高い区間移動");
    add(box,"div",answer(["block",t.interval]));
    add(box,"div","未加工・隣接交換の最良との差 "+t.block.gain+"　区間移動の次点との差 "+t.runner_gap);
    add(box,"div","複雑な乱れが単一の移動や未加工を上回る幅 "+t.disorder.gain);
    if(t.control)add(box,"p","初回 "+t.prefix_rows+" 行の語対応と行長の得点は "+t.control.observed+"。行順を変えた255回のうち、同等以上は "+t.control.at_least+" 回でした。");
    if(t.reasons.length)add(box,"p","旧判定を維持した理由　"+t.reasons.map(r=>reasons[r]).join("、"));
  }
  function render(studies){
    const key=$("blockCase").value, study=studies[$("blockPhase").value];
    const stats=study.metrics[key], examples=study.examples[key], box=$("blockReport"), picker=$("blockPair");
    box.replaceChildren();
    add(box,"p","対象 "+stats.v62.n+" 件 ／ 判定例 "+examples.length+" 件");
    const cards=add(box,"div",null,"contextCards");
    for(const [m,name] of Object.entries(methods)){
      const r=stats[m], card=add(cards,"div",null,"card");
      add(card,"strong",name);
      if(key==="random")add(card,"div","行破損の提案 "+r.edits+" 件　"+pct(r.edits/r.n));
      else {
        add(card,"div","正解 "+r.correct+"　誤答 "+r.wrong+"　保留 "+r.held);
        add(card,"div","全体正解率 "+pct(r.correct/r.n)+"　回答率 "+pct(1-r.held/r.n));
      }
      add(card,"div","隣接交換 "+r.local+"　区間移動 "+r.block+"　複雑な乱れ "+r.disorder,"muted");
    }
    $("blockPanel").hidden=!examples.length;
    picker.replaceChildren();
    examples.forEach((e,i)=>add(picker,"option","例 "+(e.index+1)+" · "+answer(e.answers[3])).value=i);
    picker.onchange=()=>trace(examples[picker.selectedIndex]);
    if(examples.length)picker.onchange();
    else add(box,"p","この条件では全方式の判定が一致しました。");
  }
  async function load(){
    try {
      const {studies}=await (await fetch("data/blocks.json")).json();
      const total=(c,m,f)=>["lv-el","he-ko"].reduce((n,p)=>n+studies[p].metrics[c][m][f],0);
      $("blockSummary").textContent="最終 "+total("block","guarded","n")+" 章で、区間移動の位置と移動量まで "+total("block","guarded","correct")+
        " 件が一致。6行全体を2行ずらした例を隣接交換と誤認した件数は "+total("rotate","v62","local")+" 件から "+total("rotate","guarded","local")+" 件になりました。";
      $("blockPhase").onchange=$("blockCase").onchange=()=>render(studies);
      render(studies);
    }catch{$("blockReport").textContent="区間移動の診断結果を読み込めませんでした";}
  }
  if("IntersectionObserver" in window){
    const observer=new IntersectionObserver(entries=>{
      if(entries.some(e=>e.isIntersecting)){observer.disconnect();load();}
    },{rootMargin:"600px"});
    observer.observe($("blocks"));
  }else load();
})();
