# finalv6_deploy：KS Carrier 結果與通知

此資料夾是從 `finalv5_deploy_prod_adapters` 複製的純程式隔離版，沒有模型、影像或執行紀錄。原版不受影響。隔離版預設使用 `D:\auto_training_data_v6` 作為資料根目錄，避免與舊版共用模型、佇列或輸出。

KS 接頭從 AOI XML 的 `<Panel Carrier="...">` 取得交付識別碼，不再使用 XML 所在資料夾名稱，也不要求識別碼是 UUID。`txt_export.output_root` 設定元件結果 TXT 的根目錄，實際輸出為 `<根目錄>\<Carrier>\<元件結果>.txt`。單一光源仍輸出 side 與 top 兩份同結果標記；沒有模型的元件維持 NG 標記。來源 XML 沒有 Carrier、Carrier 不是安全檔名、或同一 Carrier 對應不同 XML 時會拒絕交付，不會猜測識別碼或覆蓋舊結果。

`config\deployment.json` 的 `ai_flag_export.enabled` 控制通知；`ai_flag_export.output_root` 指定 AI Flag 根目錄，預設相對於資料根目錄的執行副本：`runtime\AI_Flag_Folder`。所有元件 TXT 已完整輸出後，才建立零位元組的 `<Carrier>.txt`。若通知建立失敗，交付不標記完成；重新執行會核對既有元件結果並補建通知，不會重新推論。TXT 輸出關閉時不能啟用 AI Flag。XML 回填由既有 `xml_export.enabled` 獨立控制。

搬到產線時，先在本包 `config\deployment.json` 設定 Python、DINO、AOI、初始 OK、RS、TXT 與 AI Flag 路徑，再執行外層 `00_Production_Check.bat`。通知目錄與檔名是否符合機台取件契約，仍需在現場以少量真實板子驗收。此版目前只有 KS 接頭；APL 仍需另做接頭。
