# APL AOI 自動訓練與推論

本專案接收 AOI XML 與對應影像，依元件 Type 分流到 CHIPRC 或 nonCHIPRC，並由 TRI 整合服務合併兩路結果，輸出機台可讀取的 JSON。CHIPRC 使用手動放置的 YOLO OBB 權重。nonCHIPRC 使用 DINOv2 特徵，預設以 SubspaceAD 建模，支援以人工確認結果更新模型。

## Windows 11 部署

目標環境為 Windows 11 x64、NVIDIA RTX PRO 5000 72GB Blackwell，以及支援該顯示卡的 NVIDIA 驅動程式。CHIPRC 與 nonCHIPRC 共用 Python 3.12 x64、PyTorch `2.7.1+cu128` 和 TorchVision `0.22.1+cu128`。安裝 uv 後，在專案根目錄開啟 PowerShell 並執行下列指令。

```powershell
uv sync --locked
```

套件版本和 CUDA 12.8 安裝來源由 [`pyproject.toml`](pyproject.toml) 和 [`uv.lock`](uv.lock) 管理。uv 會建立 `.venv`，其 Windows Python 路徑是 `.venv/Scripts/python.exe`。

### 放置 CHIPRC 權重

將既有的 `yolo26s-obb_NK_APL_ChipRC_20261102.pt` 複製到 [`chiprc/models/`](chiprc/models/)，然後再執行模型載入檢查。若使用其他路徑，請更新 [`chiprc/config.json`](chiprc/config.json) 的 `inference.model`。原始權重的 SHA-256 記錄在 [`DEPLOY_BUILD.json`](DEPLOY_BUILD.json) 的 `chiprc_weight.sha256`。

### 準備 DINOv2 權重

從 Git clone 後，在專案根目錄執行下列指令。首次下載的權重約 330 MiB。批次檔會從固定版本的 Hugging Face 模型庫下載缺少的檔案，並用 SHA-256 驗證內容。已有且驗證通過的檔案會直接使用。 [Hugging Face 模型檔案](https://huggingface.co/facebook/dinov2-with-registers-base/tree/a1d738ccfa7ae170945f210395d99dde8adb1805)

```powershell
.\00_Download_Backbone.bat
```

離線部署時，可直接將既有的 `model.safetensors` 複製到 `assets/dinov2-with-registers-base/`。Git 已包含所需的 `config.json` 和 `preprocessor_config.json`。執行 `.\00_Download_Backbone.bat --check` 可在本機校驗三個檔案。若站點將 `backbone` 設為其他目錄，可在複製時使用該目錄，或以 `--directory` 指定下載及校驗路徑。

### 設定產線路徑

修改根目錄的 [`deployment_site.json`](deployment_site.json)。Windows 絕對路徑可用 `/` 作為分隔符。

| 欄位 | 用途 |
| --- | --- |
| `python` | 使用 uv 時保留 `.venv/Scripts/python.exe`。 |
| `data_root` | 模型、工作佇列、歸檔與日誌的持久化目錄。預設為專案下的 `data/`。 |
| `aoi_inbox` | 接收 AOI XML 與對應影像的目錄。 |
| `json_output` | 機台讀取合併結果 JSON 的目錄。 |
| `backbone` | DINOv2 模型目錄。預設為 `assets/dinov2-with-registers-base/`。 |
| `manual_review_root`、`initial_ok_root` | 分別存放人工覆判資料與已確認的初始 OK 訓練影像。 |

設定完成後，在服務啟動前執行下列指令。`00_Setup_Paths.bat` 會同步 CHIPRC、nonCHIPRC 及 TRI 所需的路徑。

```powershell
.\00_Setup_Paths.bat
uv run --locked python -B -X utf8 -m apl_autotraining.cli.check_environment --load-models
.\00_Check_All.bat
```

確認環境檢查回報 Python `3.12.x`、CUDA `12.8`、`cuda_available: true`，並通過 CUDA 運算和模型載入檢查。首次上線時，使用少量 AOI 案件驗證分流、推論和機台能否讀取結果 JSON。

## 產線操作

### 常駐服務

在各自的視窗啟動以下批次檔。`05` 接收產線資料並匯流，`10`、`20`、`25` 和 `30` 處理各自的工作。

| 批次檔 | 用途 |
| --- | --- |
| [`05_TRI_Integration.bat`](05_TRI_Integration.bat) | 接收 AOI 輸入，依元件 Type 分流並合併結果 JSON。 |
| [`10_NonChipRC_Receiver.bat`](10_NonChipRC_Receiver.bat) | 接收 nonCHIPRC 任務。 |
| [`20_NonChipRC_Worker.bat`](20_NonChipRC_Worker.bat) | 執行 nonCHIPRC 推論。 |
| [`25_NonChipRC_Updater.bat`](25_NonChipRC_Updater.bat) | 處理人工覆判、初始建模請求和後續模型更新。 |
| [`30_ChipRC_Worker.bat`](30_ChipRC_Worker.bat) | 執行 CHIPRC 推論。 |

### 初始建模及模型更新

1. 執行 [`01_Collect_Initial_OK.bat`](01_Collect_Initial_OK.bat) 匯出初始候選影像供人工確認。若現場已整理好確認為 OK 的訓練影像，可直接放到 `initial_ok_root` 對應的產品與元件分組。
2. 分類完成後，讓 `25` 匯入人工分類資料，或執行 [`07_Import_Review.bat`](07_Import_Review.bat) 手動匯入。
3. 預設每個產品／元件／光源分組收滿 8 張已確認 OK 的影像後，保持 `25` 執行，並執行 [`02_Train_Initial.bat`](02_Train_Initial.bat) 提交初始建模請求。
4. 候選模型由 [`23_Approve_Candidates.bat`](23_Approve_Candidates.bat) 檢視與核准。

### 查詢狀態

- [`33_Check_Output.bat`](33_Check_Output.bat) 顯示 TRI 工作狀態、近期輸出和錯誤。
- [`34_Archive_Status.bat`](34_Archive_Status.bat) 顯示歸檔進度與錯誤。排除錯誤原因後，可加上 `--retry-errors` 重新排程。

## 專案結構

| 路徑 | 內容 |
| --- | --- |
| [`src/apl_autotraining/cli/`](src/apl_autotraining/cli/) | 站點設定、資產下載、環境檢查、輸出與歸檔狀態。 |
| [`src/apl_autotraining/deployment/`](src/apl_autotraining/deployment/) | 程式同步、執行路徑與版本完整性檢查。 |
| [`src/apl_autotraining/tri/`](src/apl_autotraining/tri/) 與 [`contracts/`](src/apl_autotraining/contracts/) | AOI 分流、TRI 結果合併及跨服務資料格式。 |
| [`src/apl_autotraining/chiprc/`](src/apl_autotraining/chiprc/) | CHIPRC 偵測與 AOI 服務。 |
| [`src/apl_autotraining/nonchiprc/`](src/apl_autotraining/nonchiprc/) | 收件、推論、人工覆判、訓練、模型實作與模型登錄。 |
| [`src/apl_autotraining/storage/`](src/apl_autotraining/storage/) | 檔案寫入、快照、資料庫重試與儲存清理。 |
| [`chiprc/`](chiprc/) 與 [`nonchiprc/`](nonchiprc/) | Windows 啟動腳本、產線設定、BOM、權重及隨附的 Ultralytics 套件。 |
| [`assets/`](assets/) | DINOv2 設定，以及下載或手動放置的權重。 |

### 升級既有站點

1. 停止常駐服務，保留既有的 `deployment_site.json`、`data_root` 路徑與本機權重。
2. 更新程式並執行 `uv sync --locked`，再執行 `00_Setup_Paths.bat`。
3. 執行 `00_Check_All.bat`。啟動流程會將新版 Python 套件同步到 `data_root/engine/python/`，並沿用產品設定、模型登錄、SQLite 資料庫和既有輸出。先完成檢查，再重啟常駐服務。

升級前可先讓推論批次處理完畢。中斷批次綁定原推論程式、設定和模型登錄的雜湊，升級後若驗證不相符，系統會保留紀錄並停止自動重播，供現場確認。

## 開發檢查

在專案根目錄使用下列指令檢查第一方 Python 程式。回歸測試使用暫存目錄與替代的 CHIPRC 推論後端，可在未載入實際模型的情況下檢查 XML 發布和歸檔行為。

```powershell
uvx pyink@26.5.1 --check src tests
uvx ruff@0.17.6 check src tests
uv run --locked python -B -m unittest discover -s tests -v
```
