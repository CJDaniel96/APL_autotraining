# 板子延遲計時

初始模型訓練期間不必開啟計時工具。準備複製測試板子前，先開 `40_Measure_Latency.bat`，再複製 AOI 影像與 XML；10、20、25 依原流程運作。最後一個 TXT 出現後等約 2 秒，再按 `Ctrl+C` 停止，讓檔案事件寫入報表。這個 BAT 不修改 10、20、25 的推論或更新流程，也不在它們的視窗印逐板計時。

啟動時會顯示 CSV 報表位置，預設在 `reports\latency\latency_<啟動時間>.csv`。每列是一個板子 GUID，主要欄位：

- `last_image_to_txt_seconds`：最後一個影像寫入事件，到 TXT 結果資料夾出現的秒數。這是檔案事件估計值；寫入事件可能早於檔案完全關閉，因此偏向保守估計。
- `xml_to_txt_seconds`：XML 到達事件，到 TXT 結果資料夾出現的秒數。AOI 確實最後才送 XML 時，這是收件、排隊、推論及產出 TXT 的延遲。
- `last_source_to_txt_seconds`：影像與 XML 之中最後一個寫入事件，到 TXT 結果資料夾出現的秒數；不要求 XML 一定最後到。這是整包板子資料到達後的延遲估計。
- `status=MEASURED`：監測期間有影像、XML、TXT 事件，且來源事件都早於 TXT。`NO_IMAGE_EVENT` 或 `NO_XML_EVENT` 通常表示計時工具開得太晚。`IMAGE_AFTER_RESULT` 或 `XML_AFTER_RESULT` 表示輸出後仍收到來源事件，需要個別檢查。`WATCHER_ERROR` 表示檔案事件遺失，應以較小批次重測。

若一次貼上大量歷史資料，Windows 檔案事件可能遺失；請先用少量完整板子驗證 2～3 秒要求。工具只監看啟動之後的事件，沒有掃描或推論歷史資料。
