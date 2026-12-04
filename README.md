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
uv run --locked python -B -X utf8 tools/check_environment.py --load-models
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
| [`chiprc/`](chiprc/) | CHIPRC 推論服務、BOM、手動放置權重的目錄與 Ultralytics 套件。 |
| [`nonchiprc/deployment/`](nonchiprc/deployment/) | TRI 整合、收件、人工覆判、推論調度與模型更新服務。 |
| [`nonchiprc/autotraining/`](nonchiprc/autotraining/) | 特徵擷取、訓練、校準及推論程式。 |
| [`assets/`](assets/) | nonCHIPRC 使用的 DINOv2 設定，以及下載或手動放入的權重。 |
| [`tools/`](tools/) | 站點設定、環境檢查、輸出與歸檔狀態工具。 |

首次安裝時，nonCHIPRC 需依現場已確認的 OK 樣本建立模型。模型、人工覆判、推論結果與執行狀態會存入 `data_root`，其中 `data_root/engine/` 是由啟動流程同步的執行目錄。更新程式時請先停止常駐服務，再保留既有 `data_root` 重新部署。

## 開發檢查

在專案根目錄使用下列指令檢查第一方 Python 程式。回歸測試使用暫存目錄與替代的 CHIPRC 推論後端，可在未載入實際模型的情況下檢查 XML 發布和歸檔行為。

```powershell
uvx pyink@26.5.1 --check tools nonchiprc chiprc/aoi_service tests
uvx ruff@0.17.6 check tools nonchiprc chiprc/aoi_service tests
uv run --locked python -B -m unittest discover -s tests -v
```
