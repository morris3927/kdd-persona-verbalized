"""
資料載入與前處理模組
負責載入 ESS 資料集、篩選欄位、產生交叉驗證配對
"""

import json
import pandas as pd
from typing import Dict, List, Tuple
from pathlib import Path


class DataLoader:
    """ESS 資料載入器"""
    
    def __init__(self, csv_path: str, column_config_path: str):
        """
        初始化資料載入器
        
        Args:
            csv_path: ESS 資料集路徑
            column_config_path: 欄位定義 JSON 路徑
        """
        self.csv_path = csv_path
        self.column_config_path = column_config_path
        
        # 載入欄位定義
        with open(column_config_path, 'r', encoding='utf-8') as f:
            self.column_config = json.load(f)
        
        self.columns = list(self.column_config.keys())
        self.df = None
        
    def load_data(self, sample_size: int = None, country: str = None) -> pd.DataFrame:
        """
        載入並清洗資料
        
        Args:
            sample_size: 可選，只載入前 N 筆資料（用於測試）
            country: 可選，只載入特定國家的資料（例如 'UA', 'AT'）
            
        Returns:
            清洗後的 DataFrame
        """
        print(f"📂 正在載入資料: {self.csv_path}")
        
        # 載入資料（只讀取需要的欄位 + idno + cntry）
        required_cols = ['idno', 'cntry'] + self.columns
        self.df = pd.read_csv(self.csv_path, usecols=required_cols, encoding='utf-8')
        
        print(f"📊 原始資料筆數: {len(self.df)}")
        
        # 如果指定國家，先篩選
        if country:
            self.df = self.df[self.df['cntry'] == country]
            print(f"🌍 篩選國家 {country}: {len(self.df)} 筆")
        
        # 資料清洗：移除任何欄位有缺失值或無效值的列
        # 有效值為 1-5
        for col in self.columns:
            self.df = self.df[self.df[col].isin([1, 2, 3, 4, 5])]
        
        print(f"✅ 清洗後資料筆數: {len(self.df)}")
        
        # 如果指定 sample_size，只取前 N 筆
        if sample_size:
            self.df = self.df.head(sample_size)
            print(f"🎯 使用樣本數: {len(self.df)}")
        
        return self.df
    
    def get_participants(self) -> List[int]:
        """取得所有受試者 ID"""
        if self.df is None:
            raise ValueError("請先呼叫 load_data()")
        return self.df['idno'].tolist()
    
    def get_cross_validation_pairs(self, participant_id: int) -> List[Tuple[Dict, str, int]]:
        """
        為單一受試者產生交叉驗證配對
        
        對每個目標欄位，使用其他 9 個欄位作為輸入
        
        Args:
            participant_id: 受試者 ID
            
        Returns:
            List of (input_features, target_feature, target_value)
            - input_features: {feature_name: value} 的字典（9個）
            - target_feature: 目標欄位名稱
            - target_value: 目標欄位的真實值（1-5）
        """
        if self.df is None:
            raise ValueError("請先呼叫 load_data()")
        
        # 取得該受試者的資料
        row = self.df[self.df['idno'] == participant_id]
        if row.empty:
            raise ValueError(f"找不到受試者 ID: {participant_id}")
        
        row = row.iloc[0]
        
        pairs = []
        
        # 對每個欄位作為目標
        for target_feature in self.columns:
            # 其他 9 個欄位作為輸入
            input_features = {}
            for col in self.columns:
                if col != target_feature:
                    input_features[col] = int(row[col])
            
            target_value = int(row[target_feature])
            
            pairs.append((input_features, target_feature, target_value))
        
        return pairs
    
    def get_column_description(self, column_name: str, lang: str = 'english') -> str:
        """
        取得欄位描述
        
        Args:
            column_name: 欄位名稱
            lang: 'english' 或 'chinese'
            
        Returns:
            欄位描述文字
        """
        if column_name not in self.column_config:
            return column_name
        
        key = 'english_description' if lang == 'english' else 'chinese_description'
        return self.column_config[column_name][key]
    
    def get_all_column_descriptions(self, lang: str = 'english') -> Dict[str, str]:
        """
        取得所有欄位的描述
        
        Returns:
            {column_name: description}
        """
        key = 'english_description' if lang == 'english' else 'chinese_description'
        return {col: self.column_config[col][key] for col in self.columns}
