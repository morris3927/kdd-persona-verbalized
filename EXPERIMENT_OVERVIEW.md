# 實驗設計說明

## 🎯 研究目標

本研究旨在探討**不同輸入表徵方式**對 LLM 態度預測能力的影響。我們使用 ESS (European Social Survey) 健康與醫療態度資料，測試 LLM 能否根據受訪者在其他問題的回答，預測其在目標問題上的態度。

---

## 📊 實驗設計：Cross-Validation Framework

### 核心方法：交叉預測 (Cross-Prediction)

對每位受訪者的 10 個態度問題：
- 輪流將每個問題作為**目標**（要預測的）
- 使用其他 9 個問題的回答作為**輸入**（已知的）
- 讓 LLM 預測目標問題的回答（1-5 量表）

**範例**：
```
受訪者 A 的 10 個問題回答：[2, 3, 5, 1, 4, 2, 3, 4, 2, 5]

預測任務 1：用問題 2-10 的回答 → 預測問題 1
預測任務 2：用問題 1, 3-10 的回答 → 預測問題 2
...
預測任務 10：用問題 1-9 的回答 → 預測問題 10
```

每位受訪者產生 **10 個預測任務**。

---

## 🧪 三種實驗方法

我們測試三種不同的**輸入表徵方式**，探討哪種方式能讓 LLM 做出更準確的預測。

### **實驗 1: Tabular（表格式數值）**

**概念**：直接給 LLM 問題描述和數值，不做額外處理。

**輸入格式**：
```
Given the following survey responses (scale 1-5, where 1=Strongly agree, 5=Strongly disagree):

- Approve if healthy people use medicines to loose weight: 5
- Approve if healthy people use medicines to improve memory: 2
- Approve if healthy people use medicines to improve sex life: 3
- Most illnesses cure themselves without having to visit doctor: 2
- People can cure themselves when suffer from illness like common cold: 3
- People rely too much on doctors rather than themselves to keep healthy: 1
- It is best to follow doctors' orders: 2
- Generally feel disappointed when leave doctor without prescription: 4
- Regular general practitioner/doctor treat patients as equals: 3

Predict the response value (1-5) for the following question:
"Doctors discuss treatment with patient before they decide"

Answer with ONLY a single number (1, 2, 3, 4, or 5).
```

**特點**：
- ✅ 最直接的數據表徵
- ✅ 包含完整的問題描述
- ✅ 保留原始數值資訊
- ✅ 1 次 API 呼叫

---

### **實驗 2: Template-Persona（規則式敘事）**

**概念**：使用固定模板將數值轉換為文字標籤，形成結構化的 persona 描述。

**輸入格式**：
```
This survey respondent has the following attitudes toward health and medical care:

- Regarding 'Approve if healthy people use medicines to loose weight': Strongly disagree
- Regarding 'Approve if healthy people use medicines to improve memory': Agree
- Regarding 'Approve if healthy people use medicines to improve sex life': Neither agree nor disagree
- Regarding 'Most illnesses cure themselves without having to visit doctor': Agree
- Regarding 'People can cure themselves when suffer from illness like common cold': Neither agree nor disagree
- Regarding 'People rely too much on doctors rather than themselves to keep healthy': Strongly agree
- Regarding 'It is best to follow doctors' orders': Agree
- Regarding 'Generally feel disappointed when leave doctor without prescription': Disagree
- Regarding 'Regular general practitioner/doctor treat patients as equals': Neither agree nor disagree

Based on this respondent's profile, predict their response (1-5) to the following question:
"Doctors discuss treatment with patient before they decide"

Scale: 1=Strongly agree, 2=Agree, 3=Neither agree nor disagree, 4=Disagree, 5=Strongly disagree

Answer with ONLY a single number (1, 2, 3, 4, or 5).
```

**數值到文字的映射**：
- 1 → "Strongly agree"
- 2 → "Agree"
- 3 → "Neither agree nor disagree"
- 4 → "Disagree"
- 5 → "Strongly disagree"

**特點**：
- ✅ 結構化的文字表徵
- ✅ 使用固定規則轉換（不依賴 LLM）
- ✅ **只顯示文字標籤，不顯示數值**
- ✅ 1 次 API 呼叫

---

### **實驗 3: LLM-Persona（LLM 生成描述）**

**概念**：先讓 LLM 將結構化資料轉換為自然語言 persona，再用 persona 進行預測。

**階段 1：生成 Persona**

輸入給 LLM：
```
Based on the following survey responses about health and medical attitudes, write a natural, coherent paragraph (2-3 sentences) describing this person's overall perspective on healthcare, medicine usage, and doctor-patient relationships.

Survey responses (scale 1-5, where 1=Strongly agree, 5=Strongly disagree):
- Approve if healthy people use medicines to loose weight: Strongly disagree
- Approve if healthy people use medicines to improve memory: Agree
- Approve if healthy people use medicines to improve sex life: Neither agree nor disagree
- Most illnesses cure themselves without having to visit doctor: Agree
- People can cure themselves when suffer from illness like common cold: Neither agree nor disagree
- People rely too much on doctors rather than themselves to keep healthy: Strongly agree
- It is best to follow doctors' orders: Agree
- Generally feel disappointed when leave doctor without prescription: Disagree
- Regular general practitioner/doctor treat patients as equals: Neither agree nor disagree

Write a concise persona description that captures their key attitudes and beliefs. Do not list the responses; instead, synthesize them into a narrative.
```

LLM 生成的 Persona 範例：
```
"This person demonstrates a balanced but somewhat skeptical approach to healthcare. 
They strongly oppose using medication for non-medical purposes like weight loss, 
yet are open to cognitive enhancement. They believe in the body's natural healing 
abilities and think people over-rely on doctors, though they still respect medical 
authority when necessary. They don't expect prescriptions from every doctor visit 
and value a collaborative doctor-patient relationship."
```

**階段 2：使用 Persona 預測**

輸入給 LLM：
```
Here is a description of a survey respondent's attitudes toward health and medical care:

"This person demonstrates a balanced but somewhat skeptical approach to healthcare..."

Based on this person's profile, predict their response (1-5) to the following question:
"Doctors discuss treatment with patient before they decide"

Scale: 1=Strongly agree, 2=Agree, 3=Neither agree nor disagree, 4=Disagree, 5=Strongly disagree

Answer with ONLY a single number (1, 2, 3, 4, or 5).
```

**特點**：
- ✅ 最抽象的表徵方式
- ✅ LLM 自行整合和詮釋資訊
- ✅ 自然語言描述，更接近人類思考方式
- ⚠️ **2 次 API 呼叫**（生成 persona + 預測）
- ⚠️ 雙倍時間和成本

---

## 📈 評估指標

對每個實驗，我們計算以下指標：

### 1. **準確率 (Accuracy)**
預測完全正確的比例
```
Accuracy = 正確預測數 / 總預測數
```

### 2. **平均絕對誤差 (MAE)**
預測值與真實值的平均差距
```
MAE = Σ|預測值 - 真實值| / 總預測數
```
越小越好（0 = 完美預測）

### 3. **F1 Score**
精確率和召回率的調和平均
- Macro F1: 各類別 F1 的平均
- Weighted F1: 按類別樣本數加權的 F1

### 4. **混淆矩陣 (Confusion Matrix)**
5×5 矩陣，顯示每個真實值被預測為哪些值

---

## 🔬 實驗控制

### 控制變因
- ✅ **相同的資料集**：所有實驗使用相同的受訪者和問題
- ✅ **相同的目標問題**：預測的問題描述完全一致
- ✅ **相同的 LLM 模型**：使用同一個模型進行預測
- ✅ **相同的溫度參數**：temperature = 0.0（確定性輸出）

### 實驗變因
- ❗ **輸入表徵方式**：Tabular vs Template-Persona vs LLM-Persona

---

## 🎯 研究問題

1. **哪種輸入表徵方式能讓 LLM 做出最準確的預測？**
2. **增加文字化程度（Tabular → Template → LLM-Persona）是否提升預測準確度？**
3. **LLM 生成的 persona 是否比規則式轉換更有效？**
4. **不同表徵方式在不同類型問題上的表現是否有差異？**

---

## 📊 資料集

### 來源
European Social Survey (ESS) - Health and Care Theme

### 樣本
- **總受訪者**：12,492 人
- **國家數**：25 個歐洲國家
- **每國樣本**：約 500 人（冰島 492 人）

### 問題（10 個態度量表）

| 欄位 | 問題描述 | 中文 |
|------|---------|------|
| mdlswgt | Approve if healthy people use medicines to loose weight | 藥物減重贊成度 |
| mdmemo | Approve if healthy people use medicines to improve memory | 藥物增強記憶贊成度 |
| mdsexlf | Approve if healthy people use medicines to improve sex life | 藥物改善性生活贊成度 |
| illcure | Most illnesses cure themselves without having to visit doctor | 疾病自癒觀念 |
| pplcure | People can cure themselves when suffer from illness like common cold | 感冒自癒觀念 |
| pprlydc | People rely too much on doctors rather than themselves to keep healthy | 過度依賴醫生觀念 |
| follwdc | It is best to follow doctors' orders | 遵從醫囑權威觀念 |
| dsplvpr | Generally feel disappointed when leave doctor without prescription | 無處方失望感 |
| dctreql | Regular general practitioner/doctor treat patients as equals | 醫患平等感受 |
| dcdisc | Doctors discuss treatment with patient before they decide | 醫療討論參與感 |

### 量表
- **1** = Strongly agree（非常贊成）
- **2** = Agree（贊成）
- **3** = Neither agree nor disagree（沒意見）
- **4** = Disagree（不贊成）
- **5** = Strongly disagree（非常不贊成）

---

## 💻 技術實作

### LLM 提供者
- **Gemini**: Google 的 Gemini 2.5 Flash
- **Custom**: 自訂 OpenAI-compatible API（如 gpt-oss:120b）

### 程式架構
```
main.py                    # 主執行檔
├── src/
│   ├── data_loader.py     # 資料載入與交叉驗證配對
│   ├── llm_client.py      # 統一 LLM 客戶端
│   ├── prompt_builder.py  # 三種 prompt 策略
│   └── evaluator.py       # 評估指標計算
└── experiments/
    ├── exp1_tabular.py
    ├── exp2_template_persona.py
    └── exp3_llm_persona.py
```

### 設定檔
`config/experiment_config.json`:
```json
{
  "sample_size": 200,
  "country": "UA",
  "delay": 0.5,
  "provider": "custom",
  "custom_endpoint": "http://192.168.1.100:11434/v1/chat/completions",
  "custom_model": "gpt-oss:120b",
  "gemini_model": "gemini-2.5-flash"
}
```

---

## 📝 預期貢獻

1. **方法論貢獻**：提供一個系統化的框架來評估 LLM 在態度預測任務上的表現
2. **實證發現**：揭示不同輸入表徵方式對 LLM 預測能力的影響
3. **實務應用**：為使用 LLM 進行社會科學研究提供最佳實踐建議
