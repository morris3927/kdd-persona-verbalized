"""
資料清洗程式
從 ESS 資料集中抽取每個國家前 500 筆有效受測者
只保留 idno, cntry 和 10 個需要的欄位
"""

import pandas as pd
import json
from pathlib import Path


def clean_and_sample_data(
    input_csv: str,
    column_config: str,
    output_csv: str,
    samples_per_country: int = 500
):
    """
    清洗並抽樣資料
    
    Args:
        input_csv: 輸入 CSV 路徑
        column_config: 欄位定義 JSON 路徑
        output_csv: 輸出 CSV 路徑
        samples_per_country: 每個國家抽取的樣本數
    """
    
    print("=" * 70)
    print("📊 ESS 資料清洗與抽樣")
    print("=" * 70)
    
    # 1. 載入欄位定義
    print(f"\n📋 載入欄位定義: {column_config}")
    with open(column_config, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    required_columns = list(config.keys())
    print(f"✅ 需要的欄位: {required_columns}")
    
    # 2. 載入資料（只讀取需要的欄位）
    print(f"\n📂 載入資料: {input_csv}")
    columns_to_load = ['idno', 'cntry'] + required_columns
    
    df = pd.read_csv(input_csv, usecols=columns_to_load, encoding='utf-8')
    print(f"📊 原始資料筆數: {len(df):,}")
    print(f"📊 原始國家數: {df['cntry'].nunique()}")
    
    # 3. 資料清洗：移除任何需要欄位有缺失值或無效值的列
    print(f"\n🧹 資料清洗中...")
    print(f"   - 移除缺失值")
    print(f"   - 確保所有欄位值在 1-5 範圍內")
    
    # 移除缺失值
    df_clean = df.dropna(subset=required_columns)
    print(f"   ✅ 移除缺失值後: {len(df_clean):,} 筆")
    
    # 確保所有需要的欄位值都在 1-5 範圍內
    for col in required_columns:
        df_clean = df_clean[df_clean[col].isin([1, 2, 3, 4, 5])]
    
    print(f"   ✅ 移除無效值後: {len(df_clean):,} 筆")
    
    # 4. 按國家分組並抽樣
    print(f"\n🌍 按國家抽樣（每國 {samples_per_country} 筆）...")
    
    sampled_dfs = []
    country_stats = []
    
    for country, group in df_clean.groupby('cntry'):
        available = len(group)
        sample_size = min(samples_per_country, available)
        
        # 抽取前 N 筆
        sampled = group.head(sample_size)
        sampled_dfs.append(sampled)
        
        country_stats.append({
            'country': country,
            'available': available,
            'sampled': sample_size
        })
        
        status = "✅" if sample_size == samples_per_country else "⚠️"
        print(f"   {status} {country}: {sample_size:,} / {available:,} 筆")
    
    # 5. 合併所有國家的樣本
    df_final = pd.concat(sampled_dfs, ignore_index=True)
    
    print(f"\n📊 最終統計:")
    print(f"   - 總筆數: {len(df_final):,}")
    print(f"   - 國家數: {df_final['cntry'].nunique()}")
    print(f"   - 保留欄位: {list(df_final.columns)}")
    
    # 6. 儲存結果
    df_final.to_csv(output_csv, index=False, encoding='utf-8')
    print(f"\n💾 已儲存至: {output_csv}")
    
    # 7. 生成統計報告
    stats_df = pd.DataFrame(country_stats)
    stats_output = output_csv.replace('.csv', '_stats.csv')
    stats_df.to_csv(stats_output, index=False, encoding='utf-8')
    print(f"📈 統計報告已儲存至: {stats_output}")
    
    # 8. 顯示詳細統計
    print(f"\n{'='*70}")
    print(f"📈 詳細統計")
    print(f"{'='*70}")
    print(f"總樣本數: {len(df_final):,}")
    print(f"國家數: {df_final['cntry'].nunique()}")
    print(f"\n各欄位統計:")
    for col in required_columns:
        value_counts = df_final[col].value_counts().sort_index()
        print(f"\n  {col}:")
        for val, count in value_counts.items():
            print(f"    {val}: {count:,} ({count/len(df_final)*100:.1f}%)")
    
    print(f"\n{'='*70}")
    print(f"✅ 資料清洗完成！")
    print(f"{'='*70}\n")
    
    return df_final


def main():
    """主程式"""
    
    # 設定路徑
    base_dir = Path(__file__).parent
    input_csv = base_dir / 'data' / 'ESS Theme - Health and care.csv'
    column_config = base_dir / 'config' / 'need_column.json'
    output_csv = base_dir / 'data' / 'ESS_cleaned_sampled.csv'
    
    # 執行清洗與抽樣
    df_final = clean_and_sample_data(
        input_csv=str(input_csv),
        column_config=str(column_config),
        output_csv=str(output_csv),
        samples_per_country=500
    )
    
    # 顯示前幾筆資料
    print("📋 前 5 筆資料預覽:")
    print(df_final.head())
    
    print("\n📋 各國家樣本數:")
    print(df_final['cntry'].value_counts().sort_index())


if __name__ == '__main__':
    main()
