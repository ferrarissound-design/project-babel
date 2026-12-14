# バベル v4.3　分類仮説の再検証

先頭 2 文書で規則を固定。初期 1 件、最終 1 件。
新規 0 件、撤回 0 件、分類変更 1 件。

追加文書の票がすべて全資料の判定と一致した候補は 1 件。履歴は暫定判定。文番号と語位置は0始まり。

## <code>miro</code>　<code>保留</code> → <code>保留</code>

- <code>C</code>　規則1（文2 語0）　証拠不足 → <code>保留</code>
- <code>D</code>　規則3（文1 語0）　複数の文脈で一致 → <code>人名</code>
- <code>E</code>　規則1（文2 語0）、規則3（文3 語0）　複数の文脈で一致 → <code>人名</code>
- 追加文書の支持数　<code>人名</code> 3 件

全資料で再計算 <code>保留</code>　全資料では根拠不足または競合。

## <code>pela</code>　<code>人名</code> → <code>地名</code>

- <code>C</code>　規則0（文0 語1）　反例1件 → <code>人名</code>
- <code>D</code>　規則2（文0 語1）　根拠が競合 → <code>保留</code>
- <code>E</code>　規則0（文0 語1）、規則2（文1 語1）　別の分類を再確認 → <code>地名</code>
- 追加文書の支持数　<code>地名</code> 3 件

全資料で再計算 <code>地名</code>　追加文書の票と全資料の判定が一致。

## 検証に使った規則

- 規則0　<code>vo</code> … <code>ki</code> → <code>地名</code>　既知語 <code>rava</code>、<code>lofi</code>
- 規則1　<code>文頭</code> … <code>tu</code> → <code>人名</code>　既知語 <code>nemi</code>、<code>saru</code>
- 規則2　<code>ko</code> … <code>nu</code> → <code>地名</code>　既知語 <code>rava</code>、<code>lofi</code>
- 規則3　<code>文頭</code> … <code>ta</code> → <code>人名</code>　既知語 <code>nemi</code>、<code>saru</code>
