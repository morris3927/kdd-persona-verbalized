"""
實驗 2: Template-Persona (非同步版本)
使用批次並發請求加速實驗
"""

import asyncio
import os
import pandas as pd
import time
from datetime import datetime
from typing import Dict, List
from src.data_loader import DataLoader
from src.prompt_builder import PromptBuilder
from src.llm_client_async import AsyncLLMClient
from src.evaluator import Evaluator


async def run_template_persona_experiment_async(
    data_loader: DataLoader,
    prompt_builder: PromptBuilder,
    llm_client: AsyncLLMClient,
    evaluator: Evaluator,
    output_csv: str,
    output_metrics: str,
    batch_size: int = 16
) -> Dict:
    """
    執行 Template-Persona 實驗（非同步批次處理）
    
    Args:
        data_loader: 資料載入器
        prompt_builder: Prompt 建構器
        llm_client: 非同步 LLM 客戶端
        evaluator: 評估器
        output_csv: 結果 CSV 路徑
        output_metrics: 指標 JSON 路徑
        batch_size: 批次大小（併發數）
        
    Returns:
        評估指標字典
    """
    print(f"\n{'='*70}")
    print(f"🔬 實驗 2: Template-Persona (非同步批次處理)")
    print(f"{'='*70}")
    print(f"⏱️  開始時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    participants = data_loader.get_participants()
    total_predictions = len(participants) * 10
    
    print(f"📊 受試者數: {len(participants)}")
    print(f"🎯 總預測數: {total_predictions}")
    print(f"⚡ 批次大小: {batch_size}")
    print(f"💾 結果將即時儲存至: {output_csv}")
    print(f"{'-'*70}\n")
    
    # 如果檔案已存在，先刪除
    if os.path.exists(output_csv):
        os.remove(output_csv)
    
    # 收集所有預測任務
    all_tasks = []
    task_metadata = []
    
    for participant_id in participants:
        pairs = data_loader.get_cross_validation_pairs(participant_id)
        
        for input_features, target_feature, ground_truth in pairs:
            prompt = prompt_builder.build_template_persona_prompt(input_features, target_feature)
            all_tasks.append(prompt)
            task_metadata.append({
                'participant_id': participant_id,
                'target_feature': target_feature,
                'target_description': data_loader.get_column_description(target_feature),
                'ground_truth': ground_truth,
                'prompt': prompt
            })
    
    # 批次處理
    results = []
    y_true = []
    y_pred = []
    first_write = True
    
    for i in range(0, len(all_tasks), batch_size):
        batch_prompts = all_tasks[i:i+batch_size]
        batch_meta = task_metadata[i:i+batch_size]
        
        # 非同步批次請求
        batch_start = time.time()
        raw_responses = await llm_client.batch_generate(batch_prompts)
        batch_time = time.time() - batch_start
        
        # 處理批次結果
        for meta, raw_response in zip(batch_meta, raw_responses):
            prediction = llm_client.parse_prediction(raw_response)
            is_correct = (prediction == meta['ground_truth']) if prediction is not None else False
            
            result = {
                'participant_id': meta['participant_id'],
                'target_feature': meta['target_feature'],
                'target_description': meta['target_description'],
                'ground_truth': meta['ground_truth'],
                'prediction': prediction if prediction is not None else -1,
                'is_correct': is_correct,
                'raw_response': raw_response,
                'prompt': meta['prompt']
            }
            
            results.append(result)
            y_true.append(meta['ground_truth'])
            y_pred.append(prediction)
            
            # 即時儲存
            df_row = pd.DataFrame([result])
            if first_write:
                df_row.to_csv(output_csv, mode='w', index=False, encoding='utf-8')
                first_write = False
            else:
                df_row.to_csv(output_csv, mode='a', header=False, index=False, encoding='utf-8')
        
        # 進度輸出
        completed = i + len(batch_prompts)
        progress = completed / total_predictions * 100
        avg_time = batch_time / len(batch_prompts)
        print(f"⚡ 批次 {i//batch_size + 1}: {len(batch_prompts)} 個預測完成 "
              f"({batch_time:.2f}s, 平均 {avg_time:.2f}s/個) "
              f"[{completed}/{total_predictions}, {progress:.1f}%]")
    
    # 計算並儲存指標
    metrics = evaluator.calculate_metrics(y_true, y_pred)
    evaluator.save_metrics(metrics, output_metrics)
    evaluator.print_metrics(metrics, "實驗 2: Template-Persona (非同步)")
    
    print(f"\n⏱️  結束時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"💾 最終結果已儲存至: {output_csv}")
    print(f"{'='*70}\n")
    
    return metrics


def run_template_persona_experiment(*args, **kwargs):
    """同步包裝器，用於向後相容"""
    return asyncio.run(run_template_persona_experiment_async(*args, **kwargs))
