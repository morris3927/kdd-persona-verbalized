"""
統一 LLM 客戶端
支援多種 LLM 提供者：Gemini 和 OpenAI-compatible API
"""

import os
import time
import requests
import google.generativeai as genai
from typing import Optional
import re


class UnifiedLLMClient:
    """統一 LLM 客戶端，支援多種提供者"""
    
    def __init__(
        self,
        provider: str = "gemini",
        gemini_model: str = "gemini-2.5-flash",
        custom_endpoint: str = None,
        custom_model: str = None,
        api_key: str = None
    ):
        """
        初始化 LLM 客戶端
        
        Args:
            provider: 提供者類型 ("gemini" 或 "custom")
            gemini_model: Gemini 模型名稱
            custom_endpoint: 自訂端點 URL (OpenAI-compatible)
            custom_model: 自訂模型名稱
            api_key: API Key（Gemini 使用，若為 None 則從環境變數讀取）
        """
        self.provider = provider.lower()
        self.gemini_model = gemini_model
        self.custom_endpoint = custom_endpoint
        self.custom_model = custom_model
        
        if self.provider == "gemini":
            if api_key is None:
                api_key = os.getenv("GEMINI_API_KEY")
                if not api_key:
                    raise ValueError("請設定 GEMINI_API_KEY 環境變數或傳入 api_key 參數")
            
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(gemini_model)
            print(f"🤖 使用 Gemini: {gemini_model}")
        
        elif self.provider == "custom":
            if not custom_endpoint or not custom_model:
                raise ValueError("使用 custom 提供者時，必須指定 custom_endpoint 和 custom_model")
            
            print(f"🤖 使用自訂端點: {custom_endpoint}")
            print(f"📦 模型: {custom_model}")
        
        else:
            raise ValueError(f"不支援的提供者: {provider}，請使用 'gemini' 或 'custom'")
    
    def generate(self, prompt: str, temperature: float = 0.0, max_retries: int = 3) -> str:
        """
        呼叫 LLM API 生成回應
        
        Args:
            prompt: 輸入 prompt
            temperature: 溫度參數（0.0 = 確定性輸出）
            max_retries: 最大重試次數
            
        Returns:
            LLM 回應文字
        """
        if self.provider == "gemini":
            return self._generate_gemini(prompt, temperature, max_retries)
        elif self.provider == "custom":
            return self._generate_custom(prompt, temperature, max_retries)
    
    def _generate_gemini(self, prompt: str, temperature: float, max_retries: int) -> str:
        """使用 Gemini API"""
        for attempt in range(max_retries):
            try:
                response = self.model.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=temperature,
                    )
                )
                return response.text.strip()
            
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    print(f"  ⚠️ Gemini API 錯誤，{wait_time}秒後重試... ({e})")
                    time.sleep(wait_time)
                else:
                    print(f"  ❌ Gemini API 錯誤（已達最大重試次數）: {e}")
                    return f"[ERROR: {str(e)}]"
    
    def _generate_custom(self, prompt: str, temperature: float, max_retries: int) -> str:
        """使用自訂 OpenAI-compatible API"""
        for attempt in range(max_retries):
            try:
                payload = {
                    "model": self.custom_model,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    "temperature": temperature,
                    "stream": False
                }
                
                response = requests.post(
                    self.custom_endpoint,
                    json=payload,
                    timeout=60
                )
                
                response.raise_for_status()
                result = response.json()
                
                # 解析 OpenAI 格式的回應
                if "choices" in result and len(result["choices"]) > 0:
                    return result["choices"][0]["message"]["content"].strip()
                else:
                    raise ValueError(f"無效的回應格式: {result}")
            
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    print(f"  ⚠️ 自訂 API 錯誤，{wait_time}秒後重試... ({e})")
                    time.sleep(wait_time)
                else:
                    print(f"  ❌ 自訂 API 錯誤（已達最大重試次數）: {e}")
                    return f"[ERROR: {str(e)}]"
    
    def parse_prediction(self, response: str) -> Optional[int]:
        """
        解析 LLM 回答為 1-5 的數值
        
        Args:
            response: LLM 回應文字
            
        Returns:
            預測值（1-5），若無法解析則回傳 None
        """
        # 移除空白
        response = response.strip()
        
        # 嘗試直接轉換為整數
        if response.isdigit():
            value = int(response)
            if 1 <= value <= 5:
                return value
        
        # 嘗試從文字中提取數字
        numbers = re.findall(r'\b([1-5])\b', response)
        if numbers:
            return int(numbers[0])
        
        # 無法解析
        return None
    
    def parse_yes_no(self, response: str) -> Optional[str]:
        """
        解析 LLM 回答為 Yes/No
        
        Args:
            response: LLM 回應文字
            
        Returns:
            "Yes" 或 "No"，若無法解析則回傳 None
        """
        response_lower = response.lower().strip()
        
        if "yes" in response_lower:
            return "Yes"
        elif "no" in response_lower:
            return "No"
        else:
            return None


# 為了向後相容，保留舊的類別名稱
GeminiClient = UnifiedLLMClient
