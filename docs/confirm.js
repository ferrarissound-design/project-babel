"use strict";
(() => {
  const labels={exact:"完全一致",incorrect:"完全回答に誤り",partial:"部分回答",none:"無回答"};
  const filters={all:"全例",added:"回答を追加",withdrawn:"回答を撤回",error:"行の誤答あり",...labels};
  const errors=e=>e.after.some((v,i)=>v!==null&&v!==e.gold[i]);
  function matches(e,key){
    if(key==="all")return true;
    if(key==="error")return errors(e);
    if(key==="added"||key==="withdrawn")return !!e.review?.[key]?.length;
    return key===e.to;
  }
  function show(e){
    const box=$("confirmTrace"), r=e.review;
    box.replaceChildren();
    add(box,"h3",labels[e.from]+" → "+labels[e.to]);
    placementLine(box,"正解 · 観測した順に見た元の行番号",e.gold);
    placementLine(box,"資料Aのみ · – は保留",e.before,e.gold);
    placementLine(box,"拡張版で再検証した後",e.after,e.gold);
    add(box,"div",e.base==="disorder"?"検出済みのため、限定版でも同じ結果です。":"未検出のため、限定版では元の判定を維持します。","muted");
    if(errors(e)){
      const wrong=e.after.flatMap((v,i)=>v!==null&&v!==e.gold[i]?[i+13]:[]);
      add(box,"p","誤答は観測した右側の "+wrong.join("・")+" 行目です。");
    }
    if(r?.status==="reviewed"){
      if(e.gaps)placementLine(box,"Aの得点差",e.gaps,null,"gaps");
      placementLine(box,"Bの得点差",r.second_gaps,null,"gaps");
      const list=rows=>rows.length?rows.map(i=>i+1).join("・")+"行目":"なし";
      add(box,"p","追加　"+list(r.added)+"　／　撤回　"+list(r.withdrawn));
      add(box,"p","位置の一致 "+r.agrees.filter(Boolean).length+" / 6　初回 "+r.prefix_rows+" 行でのBの対応差 "+r.prefix_margin);
      add(box,"p","得点差はその位置を禁止したときの減点です。表示は小数点以下3桁に丸めています。","muted");
    }else{
      const reason={weak_second_prefix:"資料Bでは初回の行対応を十分に確認できません。",unusable_tail:"追加行に空列、重複、参照行の再使用があります。",prefix_permutation:"初回の行順を無作為に変えても同等以上の得点が出ました。"};
      add(box,"p",reason[r?.status]||"資料Aの判定が再検証の条件を満たさず、元の判定を維持しました。");
    }
  }
  function render(study){
    const box=$("confirmReport"), filter=$("confirmFilter"), picker=$("confirmPair"), m=study.metrics;
    box.replaceChildren();
    add(box,"p","評価 "+m.v65.n+" 章　参照 A "+study.models.primary.lines+" 組 ／ B "+study.models.secondary.lines+" 組（Aと重複した "+study.overlap+" 組を除外）");
    const cards=add(box,"div",null,"contextCards");
    for(const [key,label] of Object.entries({v64:"v6.4 · Aのみ",existing:"限定版 · 検出済みのみ",v65:"拡張版 · 未検出も再検証",shuffled:"Bの行対応を無作為化"})){
      const s=m[key], card=add(cards,"div",null,"card");
      add(card,"strong",label);
      add(card,"div","完全一致 "+s.exact+"（"+pct(s.exact/s.n)+"）　誤った完全回答 "+s.incorrect);
      add(card,"div","部分回答 "+s.partial+"　無回答 "+s.none);
      add(card,"div","行別　正解 "+s.right+"　誤答 "+(s.placed-s.right)+"　保留 "+(6*s.n-s.placed),"muted");
    }
    const cases={clean:"未加工",swap:"隣接交換",rotate:"全体移動",block:"区間移動",wrong:"別章",random:"無作為化"};
    add(box,"p","復元が不要な条件での提案数（v6.4 → 限定版 → 拡張版）　"+Object.entries(m.controls).map(([k,v])=>cases[k]+" "+v.v64+"→"+v.existing+"→"+v.v65).join("　"));
    filter.replaceChildren();
    for(const [key,label] of Object.entries(filters)){
      const count=study.examples.filter(e=>matches(e,key)).length;
      if(count)add(filter,"option",label+" · "+count+"件").value=key;
    }
    filter.onchange=()=>{
      picker.replaceChildren();
      const rows=study.examples.filter(e=>matches(e,filter.value));
      for(const e of rows)add(picker,"option","例 "+(e.index+1)+" · "+labels[e.to]);
      picker.onchange=()=>show(rows[picker.selectedIndex]);
      picker.onchange();
    };
    if(study.examples.some(e=>matches(e,"added")))filter.value="added";
    filter.onchange();
  }
  fetch("data/confirm.json").then(r=>r.json()).then(({studies,summary})=>{
    const {v64:a,existing:c,v65:b}=summary.totals;
    $("confirmSummary").textContent="最終 "+b.n+" 章の完全一致は v6.4で "+a.exact+" 章、限定版で "+c.exact+" 章、拡張版で "+b.exact+" 章。拡張版では "+(b.placed-b.right)+" 行を誤りました。"+(summary.passed?"事前の採用条件を満たしました。":"事前の採用条件に届きませんでした。CLIでは限定版だけを試せます。");
    const phase=$("confirmPhase");
    phase.onchange=()=>render(studies[phase.value]);
    phase.onchange();
  }).catch(()=>{$("confirmReport").textContent="再検証結果を読み込めませんでした。";});
})();
