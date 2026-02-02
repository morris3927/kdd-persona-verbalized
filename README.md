# Cross-Validation Experiment Framework

這是一個用於測試不同輸入表徵對 LLM 態度預測影響的實驗框架。

## 🚀 快速開始

```bash
# 1. Clone 專案
git clone https://github.com/morris3927/kdd-persona-verbalized.git
cd kdd-persona-verbalized

# 2. 建立虛擬環境
python3 -m venv venv
source venv/bin/activate  # macOS/Linux

# 3. 安裝依賴
pip install -r requirements.txt

# 4. 設定 API Key（選擇一種）
# 選項 A: 使用 Gemini
echo "GEMINI_API_KEY=your_api_key_here" > .env

# 選項 B: 使用自訂端點（編輯 config/experiment_config.json）

# 5. 測試 API 連接
python test_api.py

# 6. 執行實驗
python main.py --exp all --sample 10
```

詳細說明請參考 [QUICKSTART.md](QUICKSTART.md)

---

## 📋 實驗設計

使用 **交叉驗證 (Cross-Validation)** 的方式進行 **交叉預測 (Cross-Prediction)**：
- 對每位受試者的 10 個特徵，輪流作為目標
- 使用其他 9 個特徵作為輸入，預測目標特徵的值（1-5 量表）

### 三種實驗方法

1. **Tabular**: 問題描述 + 數值（如 `Approve if healthy people use medicines to loose weight: 5`）
2. **Template-Persona**: 問題描述 + 文字標籤 + 數值（如 `Regarding '...': Strongly disagree (score: 5)`）
3. **LLM-Persona**: 使用 LLM 根據 9 題作答生成自然語言描述，再用於預測

詳細說明請參考 [EXPERIMENT_OVERVIEW.md](EXPERIMENT_OVERVIEW.md)

## 🗂️ 專案結構

```
刺激的來了/
├── config/
│   ├── need_column.json           # 10 個欄位的定義
│   └── experiment_config.json     # 實驗設定（樣本數、國家、LLM 提供者）
├── data/
│   ├── ESS_cleaned_sampled.csv    # 清洗後的資料（12,492 筆）
│   └── 欄位說明.csv
├── src/
│   ├── data_loader.py             # 資料載入與前處理
│   ├── prompt_builder.py          # 三種 prompt 生成器
│   ├── llm_client.py              # 統一 LLM 客戶端（支援 Gemini 和自訂端點）
│   └── evaluator.py               # 評估指標計算
├── experiments/
│   ├── exp1_tabular.py            # 實驗 1: Tabular
│   ├── exp2_template_persona.py   # 實驗 2: Template-Persona
│   └── exp3_llm_persona.py        # 實驗 3: LLM-Persona
├── results/                       # 實驗結果輸出目錄
├── main.py                        # 主執行檔
├── data_preprocessing.py          # 資料清洗腳本
├── test_api.py                    # API 連接測試
├── .env                           # 環境變數（GEMINI_API_KEY）
├── README.md                      # 本文件
├── QUICKSTART.md                  # 快速開始指南
└── EXPERIMENT_OVERVIEW.md         # 實驗設計詳細說明
```

## 🚀 快速開始

### 1. 安裝依賴

```bash
pip install -r requirements.txt
```

### 2. 設定 API

#### 使用 Gemini
在 `.env` 檔案中設定：
```
GEMINI_API_KEY=your_api_key_here
```

在 `config/experiment_config.json` 中設定：
```json
{
  "provider": "gemini",
  "gemini_model": "gemini-2.5-flash"
}
```

#### 使用自訂端點（OpenAI-compatible）
在 `config/experiment_config.json` 中設定：
```json
{
  "provider": "custom",
  "custom_endpoint": "http://your-endpoint/v1/chat/completions",
  "custom_model": "your-model-name"
}
```

### 3. 測試 API 連接

```bash
# 測試自訂端點
python test_api.py
```

### 4. 執行實驗

```bash
# 執行所有實驗（使用設定檔預設值：200 位 UA 受測者）
python main.py --exp all

# 測試模式（1 位受測者）
python main.py --exp tabular --sample 1

# 只執行單一實驗
python main.py --exp tabular --sample 10
python main.py --exp template --sample 10
python main.py --exp llm --sample 10

# 指定國家
python main.py --exp all --country AT --sample 50
```

## 📊 輸出結果

每個實驗會產生兩個檔案：

### 1. 詳細結果 CSV
- `results/exp1_tabular_results.csv`
- `results/exp2_template_results.csv`
- `results/exp3_llm_results.csv`

欄位包含：
- `participant_id`: 受試者 ID
- `target_feature`: 目標特徵
- `ground_truth`: 真實值
- `prediction`: 預測值
- `is_correct`: 是否正確
- `prompt`: 使用的 prompt
- `raw_response`: LLM 原始回應

### 2. 評估指標 JSON
- `results/exp1_tabular_metrics.json`
- `results/exp2_template_metrics.json`
- `results/exp3_llm_metrics.json`

包含：
- `accuracy`: 準確率
- `mae`: 平均絕對誤差
- `f1_macro`: F1 Score (Macro)
- `f1_weighted`: F1 Score (Weighted)
- `precision_macro`: Precision
- `recall_macro`: Recall
- `confusion_matrix`: 混淆矩陣

## 📈 評估指標

- **Accuracy**: 預測完全正確的比例
- **MAE (Mean Absolute Error)**: 平均絕對誤差，越小越好
- **F1 Score**: 精確率和召回率的調和平均
- **Confusion Matrix**: 5×5 混淆矩陣（1-5 量表）

## 🔧 設定檔說明

### `config/experiment_config.json`

```json
{
  "sample_size": 200,              // 每次實驗的樣本數
  "country": "UA",                 // 國家代碼（可選）
  "delay": 0.5,                    // API 呼叫間隔（秒）
  "provider": "custom",            // LLM 提供者："gemini" 或 "custom"
  "custom_endpoint": "http://...", // 自訂端點 URL
  "custom_model": "gpt-oss:120b",  // 自訂模型名稱
  "gemini_model": "gemini-2.5-flash" // Gemini 模型名稱
}
```

### 可用國家代碼

AT, BE, CH, CZ, DE, DK, EE, ES, FI, FR, GB, GR, HU, IE, IS, LU, NL, NO, PL, PT, SE, SI, SK, TR, UA

## 📝 注意事項

1. **API 配額**: 
   - Tabular: 1 次 API 呼叫/預測
   - Template-Persona: 1 次 API 呼叫/預測
   - LLM-Persona: **2 次 API 呼叫/預測**（生成 persona + 預測）

2. **執行時間估算**（以 0.5 秒間隔計算）:
   - 10 位受試者: ~1 分鐘
   - 100 位受試者: ~10 分鐘
   - 200 位受試者: ~20 分鐘
   - LLM-Persona 實驗需要雙倍時間

3. **建議執行順序**:
   1. 先用 `python test_api.py` 測試 API 連接
   2. 用 `--sample 1` 測試單一受測者
   3. 用 `--sample 10` 小規模測試
   4. 最後執行完整實驗

## 🔬 資料清洗

如需重新清洗資料：

```bash
python data_preprocessing.py
```

這會從原始 ESS 資料集中：
- 抽取每個國家前 500 筆有效資料
- 移除缺失值和無效值
- 只保留需要的 12 個欄位（idno, cntry + 10 個態度問題）
- 輸出到 `data/ESS_cleaned_sampled.csv`

## 📚 相關文件

- [QUICKSTART.md](QUICKSTART.md) - 快速開始指南
- [EXPERIMENT_OVERVIEW.md](EXPERIMENT_OVERVIEW.md) - 實驗設計詳細說明

## 📄 授權

MIT License
