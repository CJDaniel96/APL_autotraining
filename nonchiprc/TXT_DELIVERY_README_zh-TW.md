# TXT 結果輸出

設定檔是 `config/deployment.json`；使用外層 Production BAT 時不需要修改 BAT 或 Python 路徑。

- `txt_export.enabled: true`：每份完成的 AOI XML，在 `runtime/txt_output/<板子 GUID>/` 輸出空白 TXT 標記檔。檔名格式為 `<元件>@<板號>_<AOI 缺陷名稱>_<side|top>_<OK|NG>.txt`。資料夾在檔案都寫完後才出現。
- `xml_export.enabled: false`：不產生 AI 回填 XML。若之後需要兩種輸出，將此值設為 `true` 即可。
- `txt_export.output_root`：可填相對於程式包的路徑，例如 `runtime/txt_output`，或完整外部路徑，例如 `E:\AI_Result_TXT`。請使用專用輸出資料夾，不要與 AOI、RS、初始 OK 輸入資料夾重疊。暫存目錄建立在輸出資料夾旁，讓 D 槽程式也能安全地發布到 E 槽。改位置後，新結果寫到新位置；舊結果不會自動搬移或重新輸出。
- `view: "side"` 或 `"top"`：以選用光源的判定同時產生 side、top 兩份標記。`view: ["side", "top"]`：兩份依各自模型結果產生。沒有模型或缺少已選光源的元件標為 NG。
- `stable_seconds: 0`：XML 一到就嘗試驗證並收件；若影像尚未齊、無法讀取，短暫重試。若 AOI 會在影像仍可讀但尚未傳完時送出 XML，仍需現場驗證傳檔順序。沒有選定光源引用的 XML，經短暫確認後記錄為無法處理。

此變更沒有更動模型、分數、threshold 或 RS 更新邏輯。請在實際 AOI 連線環境量測「最後一張影像到輸出 TXT」延遲；目前的測試沒有驗證 2～3 秒時限。
