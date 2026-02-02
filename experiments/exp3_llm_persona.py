"""
實驗 3: LLM-Persona
先用 LLM 生成自然語言 persona，再用於預測
"""

import time
import os
import pandas as pd
from datetime import datetime
from typing import Dict
from src.data_loader import DataLoader
from src.prompt_builder import PromptBuilder
from src.llm_client import GeminiClient
from src.evaluator import Evaluator


def run_llm_persona_experiment(
    data_loader: DataLoader,
    prompt_builder: PromptBuilder,
    llm_client: GeminiClient,
    evaluator: Evaluator,
    output_csv: str,
    output_metrics: str,
    delay: float = 0.5
) -> Dict:
    """
    執行 LLM-Persona 實驗（邊做邊存）
    
    Args:
        data_loader: 資料載入器
        prompt_builder: Prompt 建構器
        llm_client: LLM 客戶端
        evaluator: 評估器
        output_csv: 結果 CSV 路徑
        output_metrics: 指標 JSON 路徑
        delay: API 呼叫間隔（秒）
        
    Returns:
        評估指標字典
    """
    print(f"\n{'='*70}")
    print(f"🔬 實驗 3: LLM-Persona (LLM 生成描述)")
    print(f"{'='*70}")
    print(f"⏱️  開始時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    participants = data_loader.get_participants()
    total_predictions = len(participants) * 10
    
    print(f"📊 受試者數: {len(participants)}")
    print(f"🎯 總預測數: {total_predictions}")
    print(f"⚠️  注意：每個預測需要 2 次 API 呼叫（生成 persona + 預測）")
    print(f"💾 結果將即時儲存至: {output_csv}")
    print(f"{'-'*70}\n")
    
    # 如果檔案已存在，先刪除（重新開始）
    if os.path.exists(output_csv):
        os.remove(output_csv)
    
    results = []
    y_true = []
    y_pred = []
    
    prediction_count = 0
    first_write = True
    
    for participant_id in participants:
        pairs = data_loader.get_cross_validation_pairs(participant_id)
        
        for input_features, target_feature, ground_truth in pairs:
            # 1. 生成 persona（第一次 API 呼叫）
            persona_description = prompt_builder.generate_persona_description(
                input_features, llm_client
            )
            time.sleep(delay)
            
            # 2. 建立預測 prompt
            prompt = prompt_builder.build_llm_persona_prompt(persona_description, target_feature)
            
            # 3. 呼叫 LLM 預測（第二次 API 呼叫）
            raw_response = llm_client.generate(prompt)
            prediction = llm_client.parse_prediction(raw_response)
            
            # 4. 記錄結果
            is_correct = (prediction == ground_truth) if prediction is not None else False
            
            result = {
                'participant_id': participant_id,
                'target_feature': target_feature,
                'target_description': data_loader.get_column_description(target_feature),
                'ground_truth': ground_truth,
                'prediction': prediction if prediction is not None else -1,
                'is_correct': is_correct,
                'persona_description': persona_description,
                'raw_response': raw_response,
                'prompt': prompt
            }
            
            results.append(result)
            y_true.append(ground_truth)
            y_pred.append(prediction)
            
            # 5. 即時儲存到 CSV（邊做邊存）
            df_row = pd.DataFrame([result])
            if first_write:
                df_row.to_csv(output_csv, mode='w', index=False, encoding='utf-8')
                first_write = False
            else:
                df_row.to_csv(output_csv, mode='a', header=False, index=False, encoding='utf-8')
            
            prediction_count += 1
            
            # 進度輸出
            status = "✅" if is_correct else "❌"
            print(f"{status} [{prediction_count}/{total_predictions}] "
                  f"ID={participant_id} | {target_feature} | "
                  f"GT={ground_truth} | Pred={prediction if prediction else 'N/A'}")
            
            time.sleep(delay)
    
    # 6. 計算並儲存指標
    metrics = evaluator.calculate_metrics(y_true, y_pred)
    evaluator.save_metrics(metrics, output_metrics)
    evaluator.print_metrics(metrics, "實驗 3: LLM-Persona")
    
    print(f"\n⏱️  結束時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"💾 最終結果已儲存至: {output_csv}")
    print(f"{'='*70}\n")
    
    return metrics
