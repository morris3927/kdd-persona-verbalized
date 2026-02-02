# 非同步批次處理使用指南

## 🚀 為什麼使用非同步？

使用 vLLM 的 gpt-oss 120b 模型時，非同步批次處理可以大幅提升實驗效率：

### 效能比較

| 模式 | 200 位受試者 (6000 次預測) | 加速比 |
|------|---------------------------|--------|
| **同步** | ~2-3 小時 | 1x |
| **非同步 (併發 16)** | ~40-60 分鐘 | **2-3x** ⚡ |

## 📋 使用方式

### 1. 安裝依賴

```bash
pip install aiohttp
```

### 2. 執行非同步實驗

```bash
# 執行全部 3 個實驗（預設）
python main_async.py --exp all --sample 200 --batch 16

# 只執行單一實驗
python main_async.py --exp tabular --sample 200 --batch 16
python main_async.py --exp template --sample 200 --batch 16
python main_async.py --exp llm --sample 200 --batch 16

# 小規模測試
python main_async.py --exp all --sample 10 --batch 16
```

### 3. 背景執行（推薦）

```bash
# 使用 nohup 背景執行，輸出緩衝關閉
nohup python -u main_async.py --exp all --sample 200 --batch 16 > experiment_async.log 2>&1 &

# 查看即時輸出
tail -f experiment_async.log

# 監控進度（查看 CSV 行數）
watch -n 5 'wc -l results/*_async/*.csv'
```

### 4. 參數說明

```bash
python main_async.py --help

參數:
  --exp {tabular,template,llm,all}  實驗類型（預設: all）
  --sample N                        受測者數量（預設: 200）
  --country CODE                    國家代碼（預設: UA）
  --batch N                         批次大小/併發數（預設: 16）
```

## ⚙️ 併發數建議

根據你的 vLLM 伺服器配置調整：

| 伺服器配置 | 建議併發數 | 說明 |
|-----------|-----------|------|
| 2x RTX 4090 | 8-16 | 保守設定 |
| 2x A100 | 16-32 | 平衡設定 |
| 4x A100 | 32-64 | 高效能設定 |

**你的配置**: 2x GX10 → 建議從 **16** 開始測試

## 📊 結果儲存

結果會儲存在時間戳記資料夾，並標記為非同步模式：

```
results/
└── 0202-2145_async/              # 非同步模式標記
    ├── experiment_config.json    # 包含 async_mode: true
    ├── exp1_tabular_results.csv
    └── exp1_tabular_metrics.json
```

## 🔧 技術細節

### 併發控制

使用 `asyncio.Semaphore` 控制最大併發數：

```python
# 最多同時發送 16 個請求
semaphore = asyncio.Semaphore(16)
```

### 批次處理流程

```
收集所有 2000 個預測任務
  ↓
分批處理（每批 16 個）
  ↓
批次 1: 同時發送 16 個請求 → 等待所有回應 → 即時儲存
批次 2: 同時發送 16 個請求 → 等待所有回應 → 即時儲存
...
批次 125: 同時發送 16 個請求 → 等待所有回應 → 即時儲存
  ↓
完成！
```

## ⚠️ 注意事項

1. **目前只支援 Tabular 實驗**
   - Template-Persona 和 LLM-Persona 請使用同步版本 `main.py`

2. **監控伺服器負載**
   - 如果出現錯誤，降低併發數
   - 觀察 GPU 記憶體使用率

3. **網路穩定性**
   - 確保與 vLLM 伺服器的網路連接穩定
   - 內建重試機制（最多 3 次）

## 🧪 測試

測試非同步功能：

```bash
# 測試 5 個並發請求
python test_async.py
```

預期輸出：
```
✅ 完成！總耗時: 8.54 秒
⚡ 平均每個請求: 1.71 秒
```

## 📈 效能優化建議

1. **調整併發數**
   ```bash
   # 測試不同併發數，找到最佳值
   python main_async.py --sample 50 --batch 8
   python main_async.py --sample 50 --batch 16
   python main_async.py --sample 50 --batch 32
   ```

2. **監控指標**
   - API 回應時間
   - GPU 使用率
   - 錯誤率

3. **逐步增加**
   - 先用小樣本測試（--sample 10）
   - 確認穩定後再執行完整實驗

## 🔄 同步 vs 非同步

| 特性 | 同步 (main.py) | 非同步 (main_async.py) |
|------|---------------|----------------------|
| 速度 | 慢 | **快 2-3 倍** ⚡ |
| 支援實驗 | 全部 (3 個) | 目前只有 Tabular |
| 複雜度 | 簡單 | 中等 |
| 伺服器負載 | 低 | 中-高 |
| 建議使用 | 小規模測試 | **大規模實驗** |

## 📝 範例

完整實驗流程：

```bash
# 1. 測試連接
python test_async.py

# 2. 小規模測試
python main_async.py --sample 10 --batch 16

# 3. 完整實驗
python main_async.py --sample 200 --batch 16 --country UA
```
