"""
評估器模組
計算評估指標並儲存結果
"""

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, mean_absolute_error, confusion_matrix
from typing import List, Dict
import json


class Evaluator:
    """評估器"""
    
    @staticmethod
    def calculate_metrics(y_true: List[int], y_pred: List[int]) -> Dict:
        """
        計算多分類評估指標
        
        Args:
            y_true: 真實值列表
            y_pred: 預測值列表
            
        Returns:
            包含各種指標的字典
        """
        # 過濾掉無法解析的預測（None 值）
        valid_pairs = [(t, p) for t, p in zip(y_true, y_pred) if p is not None]
        
        if not valid_pairs:
            return {
                'accuracy': 0.0,
                'mae': 0.0,
                'f1_macro': 0.0,
                'f1_weighted': 0.0,
                'precision_macro': 0.0,
                'recall_macro': 0.0,
                'total_predictions': len(y_true),
                'valid_predictions': 0,
                'parse_success_rate': 0.0
            }
        
        y_true_valid, y_pred_valid = zip(*valid_pairs)
        y_true_valid = list(y_true_valid)
        y_pred_valid = list(y_pred_valid)
        
        metrics = {
            'accuracy': accuracy_score(y_true_valid, y_pred_valid),
            'mae': mean_absolute_error(y_true_valid, y_pred_valid),
            'f1_macro': f1_score(y_true_valid, y_pred_valid, average='macro', zero_division=0),
            'f1_weighted': f1_score(y_true_valid, y_pred_valid, average='weighted', zero_division=0),
            'precision_macro': precision_score(y_true_valid, y_pred_valid, average='macro', zero_division=0),
            'recall_macro': recall_score(y_true_valid, y_pred_valid, average='macro', zero_division=0),
            'total_predictions': len(y_true),
            'valid_predictions': len(valid_pairs),
            'parse_success_rate': len(valid_pairs) / len(y_true) if y_true else 0.0,
            'confusion_matrix': confusion_matrix(y_true_valid, y_pred_valid, labels=[1, 2, 3, 4, 5]).tolist()
        }
        
        return metrics
    
    @staticmethod
    def save_results(results: List[Dict], output_csv: str):
        """
        儲存實驗結果為 CSV
        
        Args:
            results: 結果列表
            output_csv: 輸出 CSV 路徑
        """
        df = pd.DataFrame(results)
        df.to_csv(output_csv, index=False, encoding='utf-8')
        print(f"💾 結果已儲存至: {output_csv}")
    
    @staticmethod
    def save_metrics(metrics: Dict, output_json: str):
        """
        儲存評估指標為 JSON
        
        Args:
            metrics: 指標字典
            output_json: 輸出 JSON 路徑
        """
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"📊 指標已儲存至: {output_json}")
    
    @staticmethod
    def print_metrics(metrics: Dict, experiment_name: str = ""):
        """
        印出評估指標
        
        Args:
            metrics: 指標字典
            experiment_name: 實驗名稱
        """
        if experiment_name:
            print(f"\n{'='*60}")
            print(f"📊 {experiment_name} - 評估結果")
            print(f"{'='*60}")
        
        print(f"總預測數:        {metrics['total_predictions']}")
        print(f"有效預測數:      {metrics['valid_predictions']}")
        print(f"解析成功率:      {metrics['parse_success_rate']:.2%}")
        print(f"準確率 (Accuracy): {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        print(f"平均絕對誤差 (MAE): {metrics['mae']:.4f}")
        print(f"F1 Score (Macro):   {metrics['f1_macro']:.4f}")
        print(f"F1 Score (Weighted): {metrics['f1_weighted']:.4f}")
        print(f"Precision (Macro):  {metrics['precision_macro']:.4f}")
        print(f"Recall (Macro):     {metrics['recall_macro']:.4f}")
        
        # 混淆矩陣
        if 'confusion_matrix' in metrics:
            print(f"\n混淆矩陣:")
            cm = np.array(metrics['confusion_matrix'])
            print("     Pred: 1    2    3    4    5")
            for i, row in enumerate(cm, 1):
                print(f"True {i}:  {row[0]:4d} {row[1]:4d} {row[2]:4d} {row[3]:4d} {row[4]:4d}")
