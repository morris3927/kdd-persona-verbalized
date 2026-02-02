"""
主執行檔
統一執行三個實驗並比較結果
"""

import argparse
import os
import json
from pathlib import Path
from dotenv import load_dotenv

from src.data_loader import DataLoader
from src.prompt_builder import PromptBuilder
from src.llm_client import UnifiedLLMClient
from src.evaluator import Evaluator

from experiments.exp1_tabular import run_tabular_experiment
from experiments.exp2_template_persona import run_template_persona_experiment
from experiments.exp3_llm_persona import run_llm_persona_experiment


def main():
    """主程式"""
    
    # 載入環境變數
    load_dotenv()
    
    # 設定路徑
    base_dir = Path(__file__).parent
    config_file = base_dir / 'config' / 'experiment_config.json'
    
    # 載入實驗設定
    print("📋 載入實驗設定...")
    with open(config_file, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    print(f"  - 樣本數: {config.get('sample_size', 200)}")
    print(f"  - 國家: {config.get('country', 'UA')}")
    print(f"  - 延遲: {config.get('delay', 0.5)} 秒")
    print(f"  - 提供者: {config.get('provider', 'gemini')}")
    if config.get('provider') == 'custom':
        print(f"  - 模型: {config.get('custom_model', 'N/A')}")
    else:
        print(f"  - 模型: {config.get('gemini_model', 'gemini-2.5-flash')}")
    
    # 命令列參數（可覆蓋設定檔）
    parser = argparse.ArgumentParser(description='Cross-Validation Experiment Framework')
    parser.add_argument(
        '--exp',
        choices=['tabular', 'template', 'llm', 'all'],
        default='all',
        help='選擇要執行的實驗 (預設: all)'
    )
    parser.add_argument(
        '--sample',
        type=int,
        default=config.get('sample_size', 200),
        help=f'受測者數量（預設: {config.get("sample_size", 200)}）'
    )
    parser.add_argument(
        '--country',
        type=str,
        default=config.get('country', 'UA'),
        help=f'國家代碼（預設: {config.get("country", "UA")}）'
    )
    parser.add_argument(
        '--delay',
        type=float,
        default=config.get('delay', 0.5),
        help=f'API 呼叫間隔秒數（預設: {config.get("delay", 0.5)}）'
    )
    parser.add_argument(
        '--model',
        type=str,
        default=config.get('model', 'gemini-2.5-flash'),
        help=f'Gemini 模型名稱（預設: {config.get("model", "gemini-2.5-flash")}）'
    )
    
    args = parser.parse_args()
    
    # 建立時間戳記資料夾
    from datetime import datetime
    timestamp = datetime.now().strftime('%m%d-%H%M')
    results_base = base_dir / 'results'
    results_dir = results_base / timestamp
    results_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n📁 實驗結果目錄: {results_dir}")
    
    # 儲存實驗設定到時間戳記資料夾
    experiment_config = {
        'timestamp': timestamp,
        'datetime': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'experiment_type': args.exp,
        'sample_size': args.sample,
        'country': args.country,
        'delay': args.delay,
        'provider': config.get('provider', 'gemini'),
        'model': config.get('custom_model') if config.get('provider') == 'custom' else config.get('gemini_model'),
        'custom_endpoint': config.get('custom_endpoint') if config.get('provider') == 'custom' else None
    }
    
    config_backup_path = results_dir / 'experiment_config.json'
    with open(config_backup_path, 'w', encoding='utf-8') as f:
        json.dump(experiment_config, f, indent=2, ensure_ascii=False)
    
    print(f"💾 實驗設定已儲存: {config_backup_path}")
    
    # 使用清洗後的資料
    data_csv = base_dir / 'data' / 'ESS_cleaned_sampled.csv'
    column_config = base_dir / 'config' / 'need_column.json'
    
    # 初始化模組
    print("\n🚀 初始化實驗框架...")
    print(f"📂 資料路徑: {data_csv}")
    print(f"📋 欄位定義: {column_config}")
    print(f"🌍 目標國家: {args.country}")
    print(f"👥 樣本數: {args.sample}")
    print(f"🤖 模型: {args.model}")
    
    data_loader = DataLoader(str(data_csv), str(column_config))
    data_loader.load_data(sample_size=args.sample, country=args.country)
    
    column_descriptions = data_loader.get_all_column_descriptions(lang='english')
    prompt_builder = PromptBuilder(column_descriptions)
    
    # 初始化 LLM 客戶端（支援多種提供者）
    provider = config.get('provider', 'gemini')
    
    if provider == 'gemini':
        llm_client = UnifiedLLMClient(
            provider='gemini',
            gemini_model=config.get('gemini_model', 'gemini-2.5-flash')
        )
    elif provider == 'custom':
        llm_client = UnifiedLLMClient(
            provider='custom',
            custom_endpoint=config.get('custom_endpoint'),
            custom_model=config.get('custom_model')
        )
    else:
        raise ValueError(f"不支援的提供者: {provider}")
    
    evaluator = Evaluator()
    
    # 儲存所有實驗的指標
    all_metrics = {}
    
    # 執行實驗
    if args.exp == 'all' or args.exp == 'tabular':
        print("\n" + "="*70)
        print("🚀 開始執行實驗 1: Tabular")
        print("="*70)
        
        metrics_tabular = run_tabular_experiment(
            data_loader=data_loader,
            prompt_builder=prompt_builder,
            llm_client=llm_client,
            evaluator=evaluator,
            output_csv=str(results_dir / 'exp1_tabular_results.csv'),
            output_metrics=str(results_dir / 'exp1_tabular_metrics.json'),
            delay=args.delay
        )
        all_metrics['Tabular'] = metrics_tabular
    
    if args.exp == 'all' or args.exp == 'template':
        print("\n" + "="*70)
        print("🚀 開始執行實驗 2: Template-Persona")
        print("="*70)
        
        metrics_template = run_template_persona_experiment(
            data_loader=data_loader,
            prompt_builder=prompt_builder,
            llm_client=llm_client,
            evaluator=evaluator,
            output_csv=str(results_dir / 'exp2_template_results.csv'),
            output_metrics=str(results_dir / 'exp2_template_metrics.json'),
            delay=args.delay
        )
        all_metrics['Template-Persona'] = metrics_template
    
    if args.exp == 'all' or args.exp == 'llm':
        print("\n" + "="*70)
        print("🚀 開始執行實驗 3: LLM-Persona")
        print("="*70)
        
        metrics_llm = run_llm_persona_experiment(
            data_loader=data_loader,
            prompt_builder=prompt_builder,
            llm_client=llm_client,
            evaluator=evaluator,
            output_csv=str(results_dir / 'exp3_llm_results.csv'),
            output_metrics=str(results_dir / 'exp3_llm_metrics.json'),
            delay=args.delay
        )
        all_metrics['LLM-Persona'] = metrics_llm
    
    # 比較結果
    if args.exp == 'all' and len(all_metrics) > 1:
        print(f"\n{'='*70}")
        print(f"📊 實驗結果比較")
        print(f"{'='*70}")
        print(f"{'實驗名稱':<25} {'準確率':<12} {'MAE':<10} {'F1 (Macro)':<12}")
        print(f"{'-'*70}")
        
        for exp_name, metrics in all_metrics.items():
            exp_label = {
                'tabular': '1. Tabular',
                'template': '2. Template-Persona',
                'llm': '3. LLM-Persona'
            }.get(exp_name, exp_name)
            
            print(f"{exp_label:<25} "
                  f"{metrics['accuracy']:>10.2%}  "
                  f"{metrics['mae']:>8.4f}  "
                  f"{metrics['f1_macro']:>10.4f}")
        
        print(f"{'='*70}\n")
        
        # 找出最佳實驗
        best_acc = max(all_metrics.items(), key=lambda x: x[1]['accuracy'])
        best_mae = min(all_metrics.items(), key=lambda x: x[1]['mae'])
        best_f1 = max(all_metrics.items(), key=lambda x: x[1]['f1_macro'])
        
        print(f"🏆 最佳準確率: {best_acc[0]} ({best_acc[1]['accuracy']:.2%})")
        print(f"🏆 最低 MAE: {best_mae[0]} ({best_mae[1]['mae']:.4f})")
        print(f"🏆 最佳 F1: {best_f1[0]} ({best_f1[1]['f1_macro']:.4f})")
    
    print(f"\n✅ 所有實驗完成！")
    print(f"📁 結果儲存於: {results_dir}")


if __name__ == '__main__':
    main()
