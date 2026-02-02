"""
主程式 - 非同步版本
支援批次並發請求，大幅提升實驗效率
"""

import argparse
import asyncio
import json
from pathlib import Path
from dotenv import load_dotenv
from datetime import datetime

from src.data_loader import DataLoader
from src.prompt_builder import PromptBuilder
from src.llm_client_async import AsyncLLMClient
from src.evaluator import Evaluator
from experiments.exp1_tabular_async import run_tabular_experiment_async


async def main_async():
    """主程式（非同步）"""
    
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
    print(f"  - 提供者: {config.get('provider', 'gemini')}")
    if config.get('provider') == 'custom':
        print(f"  - 模型: {config.get('custom_model', 'N/A')}")
    else:
        print(f"  - 模型: {config.get('gemini_model', 'gemini-2.5-flash')}")
    
    # 命令列參數
    parser = argparse.ArgumentParser(description='Cross-Validation Experiment Framework (Async)')
    parser.add_argument(
        '--exp',
        choices=['tabular', 'template', 'llm', 'all'],
        default='tabular',
        help='選擇要執行的實驗 (預設: tabular，目前只支援 tabular)'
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
        '--batch',
        type=int,
        default=16,
        help='批次大小/併發數（預設: 16）'
    )
    
    args = parser.parse_args()
    
    # 建立時間戳記資料夾
    timestamp = datetime.now().strftime('%m%d-%H%M')
    results_base = base_dir / 'results'
    results_dir = results_base / f"{timestamp}_async"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n📁 實驗結果目錄: {results_dir}")
    
    # 儲存實驗設定
    experiment_config = {
        'timestamp': timestamp,
        'datetime': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'experiment_type': args.exp,
        'sample_size': args.sample,
        'country': args.country,
        'batch_size': args.batch,
        'async_mode': True,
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
    data_loader = DataLoader(str(data_csv), str(column_config))
    data_loader.load_data(sample_size=args.sample, country=args.country)
    
    column_descriptions = data_loader.get_all_column_descriptions(lang='english')
    prompt_builder = PromptBuilder(column_descriptions)
    
    # 初始化非同步 LLM 客戶端
    llm_client = AsyncLLMClient(
        provider=config.get('provider', 'gemini'),
        gemini_model=config.get('gemini_model', 'gemini-2.5-flash'),
        custom_endpoint=config.get('custom_endpoint'),
        custom_model=config.get('custom_model'),
        max_concurrent=args.batch
    )
    
    evaluator = Evaluator()
    
    print(f"✅ 初始化完成！")
    print(f"📊 載入 {len(data_loader.get_participants())} 位受測者")
    print(f"⚡ 批次大小: {args.batch}")
    
    # 執行實驗
    all_metrics = {}
    
    if args.exp == 'tabular':
        print("\n" + "="*70)
        print("🚀 開始執行實驗 1: Tabular (非同步)")
        print("="*70)
        
        metrics_tabular = await run_tabular_experiment_async(
            data_loader=data_loader,
            prompt_builder=prompt_builder,
            llm_client=llm_client,
            evaluator=evaluator,
            output_csv=str(results_dir / 'exp1_tabular_results.csv'),
            output_metrics=str(results_dir / 'exp1_tabular_metrics.json'),
            batch_size=args.batch
        )
        all_metrics['Tabular'] = metrics_tabular
    
    else:
        print(f"\n⚠️  目前非同步版本只支援 Tabular 實驗")
        print(f"    Template 和 LLM-Persona 實驗請使用同步版本 (main.py)")
    
    print(f"\n✅ 所有實驗完成！")
    print(f"📁 結果儲存於: {results_dir}")


def main():
    """同步包裝器"""
    asyncio.run(main_async())


if __name__ == '__main__':
    main()
