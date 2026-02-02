"""
實驗 3: LLM-Persona (非同步版本)
使用批次並發請求加速實驗
注意：此實驗需要 2 次 API 呼叫（生成 persona + 預測）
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


async def run_llm_persona_experiment_async(
    data_loader: DataLoader,
    prompt_builder: PromptBuilder,
    llm_client: AsyncLLMClient,
    evaluator: Evaluator,
    output_csv: str,
    output_metrics: str,
    batch_size: int = 16
) -> Dict:
    """
    執行 LLM-Persona 實驗（非同步批次處理）
    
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
    print(f"🔬 實驗 3: LLM-Persona (非同步批次處理)")
    print(f"{'='*70}")
    print(f"⏱️  開始時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    participants = data_loader.get_participants()
    total_predictions = len(participants) * 10
    
    print(f"📊 受試者數: {len(participants)}")
    print(f"🎯 總預測數: {total_predictions}")
    print(f"⚡ 批次大小: {batch_size}")
    print(f"⚠️  注意：每個預測需要 2 次 API 呼叫（生成 persona + 預測）")
    print(f"💾 結果將即時儲存至: {output_csv}")
    print(f"{'-'*70}\n")
    
    # 如果檔案已存在，先刪除
    if os.path.exists(output_csv):
        os.remove(output_csv)
    
    # 收集所有任務元資料
    task_metadata = []
    
    for participant_id in participants:
        pairs = data_loader.get_cross_validation_pairs(participant_id)
        
        for input_features, target_feature, ground_truth in pairs:
            task_metadata.append({
                'participant_id': participant_id,
                'input_features': input_features,
                'target_feature': target_feature,
                'target_description': data_loader.get_column_description(target_feature),
                'ground_truth': ground_truth
            })
    
    # 批次處理
    results = []
    y_true = []
    y_pred = []
    first_write = True
    
    for i in range(0, len(task_metadata), batch_size):
        batch_meta = task_metadata[i:i+batch_size]
        
        batch_start = time.time()
        
        # 階段 1: 批次生成 persona 描述
        persona_prompts = []
        for meta in batch_meta:
            # 使用同步方法生成 persona prompt（因為需要格式化）
            feature_lines = []
            for feat, value in meta['input_features'].items():
                desc = data_loader.get_column_description(feat)
                from src.prompt_builder import SCALE_LABELS
                label = SCALE_LABELS.get(value, f"rated {value}")
                feature_lines.append(f"- {desc}: {label}")
            
            features_text = "\n".join(feature_lines)
            persona_prompt = f"""Based on the following survey responses about health and medical attitudes, write a natural, coherent paragraph (2-3 sentences) describing this person's overall perspective on healthcare, medicine usage, and doctor-patient relationships.

Survey responses (scale 1-5, where 1=Strongly agree, 5=Strongly disagree):
{features_text}

Write a concise persona description that captures their key attitudes and beliefs. Do not list the responses; instead, synthesize them into a narrative."""
            
            persona_prompts.append(persona_prompt)
        
        # 批次請求生成 persona
        persona_descriptions = await llm_client.batch_generate(persona_prompts, temperature=0.3)
        
        # 階段 2: 批次預測
        prediction_prompts = []
        for meta, persona_desc in zip(batch_meta, persona_descriptions):
            target_desc = meta['target_description']
            prediction_prompt = f"""Here is a description of a survey respondent's attitudes toward health and medical care:

"{persona_desc}"

Based on this person's profile, predict their response (1-5) to the following question:
"{target_desc}"

Scale: 1=Strongly agree, 2=Agree, 3=Neither agree nor disagree, 4=Disagree, 5=Strongly disagree

Answer with ONLY a single number (1, 2, 3, 4, or 5)."""
            
            prediction_prompts.append(prediction_prompt)
        
        # 批次請求預測
        raw_responses = await llm_client.batch_generate(prediction_prompts)
        
        batch_time = time.time() - batch_start
        
        # 處理批次結果
        for meta, persona_desc, raw_response, pred_prompt in zip(
            batch_meta, persona_descriptions, raw_responses, prediction_prompts
        ):
            prediction = llm_client.parse_prediction(raw_response)
            is_correct = (prediction == meta['ground_truth']) if prediction is not None else False
            
            result = {
                'participant_id': meta['participant_id'],
                'target_feature': meta['target_feature'],
                'target_description': meta['target_description'],
                'ground_truth': meta['ground_truth'],
                'prediction': prediction if prediction is not None else -1,
                'is_correct': is_correct,
                'persona_description': persona_desc,
                'raw_response': raw_response,
                'prompt': pred_prompt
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
        completed = i + len(batch_meta)
        progress = completed / total_predictions * 100
        avg_time = batch_time / len(batch_meta)
        print(f"⚡ 批次 {i//batch_size + 1}: {len(batch_meta)} 個預測完成 "
              f"({batch_time:.2f}s, 平均 {avg_time:.2f}s/個) "
              f"[{completed}/{total_predictions}, {progress:.1f}%]")
    
    # 計算並儲存指標
    metrics = evaluator.calculate_metrics(y_true, y_pred)
    evaluator.save_metrics(metrics, output_metrics)
    evaluator.print_metrics(metrics, "實驗 3: LLM-Persona (非同步)")
    
    print(f"\n⏱️  結束時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"💾 最終結果已儲存至: {output_csv}")
    print(f"{'='*70}\n")
    
    return metrics


def run_llm_persona_experiment(*args, **kwargs):
    """同步包裝器，用於向後相容"""
    return asyncio.run(run_llm_persona_experiment_async(*args, **kwargs))
