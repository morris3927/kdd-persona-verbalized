# 快速開始指南

## 🚀 從零開始

### 1. Clone 專案

```bash
# Clone 專案
git clone https://github.com/morris3927/kdd-persona-verbalized.git
cd kdd-persona-verbalized
```

### 2. 建立虛擬環境

```bash
# 建立虛擬環境
python3 -m venv venv

# 啟動虛擬環境
source venv/bin/activate  # macOS/Linux
# 或
venv\Scripts\activate     # Windows
```

### 3. 安裝依賴套件

```bash
pip install -r requirements.txt
```

---

## ✅ 已完成設定

專案架構已建立完成，包含：
- ✅ 核心模組 (`src/`)
- ✅ 三個實驗腳本 (`experiments/`)
- ✅ 主執行檔 (`main.py`)
- ✅ 清洗後的資料 (`data/ESS_cleaned_sampled.csv` - 12,492 筆)
- ✅ 多 LLM 提供者支援（Gemini 和自訂端點）

## 🚀 立即執行

### 1. 設定 LLM 提供者

#### 選項 A：使用 Gemini

在 `.env` 設定 API Key：
```
GEMINI_API_KEY=your_api_key_here
```

在 `config/experiment_config.json` 設定：
```json
{
  "provider": "gemini",
  "gemini_model": "gemini-2.5-flash",
  "sample_size": 200,
  "country": "UA"
}
```

#### 選項 B：使用自訂端點（如 gpt-oss:120b）

在 `config/experiment_config.json` 設定：
```json
{
  "provider": "custom",
  "custom_endpoint": "http://192.168.1.100:11434/v1/chat/completions",
  "custom_model": "gpt-oss:120b",
  "sample_size": 200,
  "country": "UA"
}
```

### 2. 測試 API 連接

```bash
# 測試自訂端點連接
python test_api.py

# 應該看到：
# ✅ 請求成功！
# 💬 LLM 回應: 3
# ✅ API 測試通過！
```

### 3. 執行實驗

```bash
# 啟動虛擬環境
source venv/bin/activate

# 測試 1 位受測者（10 次預測）
python main.py --exp tabular --sample 1

# 測試 10 位受測者
python main.py --exp all --sample 10

# 執行完整實驗（使用設定檔預設值：200 位 UA 受測者）
python main.py --exp all
```

## 📊 三種實驗說明

### 實驗 1: Tabular
- **輸入**: 問題描述 + 數值
- **範例**: `Approve if healthy people use medicines to loose weight: 5`
- **API 呼叫**: 1 次/預測

### 實驗 2: Template-Persona
- **輸入**: 問題描述 + 文字標籤 + 數值
- **範例**: `Regarding '...': Strongly disagree (score: 5)`
- **API 呼叫**: 1 次/預測

### 實驗 3: LLM-Persona
- **輸入**: LLM 生成的自然語言描述
- **範例**: `"This person has conservative views on medication..."`
- **API 呼叫**: **2 次/預測**（生成 persona + 預測）

詳細說明請參考 [EXPERIMENT_OVERVIEW.md](EXPERIMENT_OVERVIEW.md)

## � 查看結果

結果儲存在 `results/` 目錄：

```bash
# 查看詳細結果
cat results/exp1_tabular_results.csv
cat results/exp2_template_results.csv
cat results/exp3_llm_results.csv

# 查看評估指標
cat results/exp1_tabular_metrics.json
cat results/exp2_template_metrics.json
cat results/exp3_llm_metrics.json
```

## ⏱️ 執行時間估算

以 0.5 秒 API 間隔計算：

| 樣本數 | Tabular/Template | LLM-Persona |
|--------|------------------|-------------|
| 1 位   | ~5 秒            | ~10 秒      |
| 10 位  | ~50 秒           | ~1.5 分鐘   |
| 100 位 | ~8 分鐘          | ~16 分鐘    |
| 200 位 | ~16 分鐘         | ~32 分鐘    |

## � 設定檔參數

`config/experiment_config.json`:

```json
{
  "sample_size": 200,              // 樣本數
  "country": "UA",                 // 國家代碼（可選）
  "delay": 0.5,                    // API 間隔（秒）
  "provider": "custom",            // "gemini" 或 "custom"
  "custom_endpoint": "http://...", // 自訂端點
  "custom_model": "gpt-oss:120b",  // 自訂模型
  "gemini_model": "gemini-2.5-flash" // Gemini 模型
}
```

## 🌍 可用國家

AT, BE, CH, CZ, DE, DK, EE, ES, FI, FR, GB, GR, HU, IE, IS, LU, NL, NO, PL, PT, SE, SI, SK, TR, UA

每國約 500 筆資料（冰島 492 筆）

## 🔧 命令列參數

```bash
# 覆蓋設定檔的參數
python main.py --exp all --sample 50 --country AT --delay 1.0

# 只執行特定實驗
python main.py --exp tabular    # 只執行實驗 1
python main.py --exp template   # 只執行實驗 2
python main.py --exp llm        # 只執行實驗 3
```

## 📊 評估指標說明

- **Accuracy**: 準確率（預測完全正確的比例）
- **MAE**: 平均絕對誤差（越小越好，0 = 完美）
- **F1 Score**: 精確率和召回率的調和平均
- **Confusion Matrix**: 5×5 混淆矩陣

## ⚠️ 注意事項

1. **API 配額**: LLM-Persona 需要 2 倍 API 呼叫
2. **執行時間**: 建議先用 `--sample 10` 測試
3. **網路連接**: 使用自訂端點時確保網路可達
4. **資料完整性**: 已自動過濾缺失值和無效值

## 🆘 常見問題

### API 連接失敗
```bash
# 測試連接
python test_api.py

# 檢查設定檔
cat config/experiment_config.json
```

### 修改實驗設定
直接編輯 `config/experiment_config.json`，無需修改程式碼

### 重新清洗資料
```bash
python data_preprocessing.py
```

## 📚 更多資訊

- [README.md](README.md) - 完整專案說明
- [EXPERIMENT_OVERVIEW.md](EXPERIMENT_OVERVIEW.md) - 實驗設計詳解
