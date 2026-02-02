"""
非同步 LLM 客戶端
支援批次並發請求，大幅提升實驗效率
"""

import asyncio
import aiohttp
import time
import os
import re
from typing import Optional, List, Dict
import google.generativeai as genai


class AsyncLLMClient:
    """非同步 LLM 客戶端，支援批次並發"""
    
    def __init__(
        self,
        provider: str = "gemini",
        gemini_model: str = "gemini-2.5-flash",
        custom_endpoint: str = None,
        custom_model: str = None,
        api_key: str = None,
        max_concurrent: int = 16
    ):
        """
        初始化非同步 LLM 客戶端
        
        Args:
            provider: 提供者類型 ("gemini" 或 "custom")
            gemini_model: Gemini 模型名稱
            custom_endpoint: 自訂端點 URL
            custom_model: 自訂模型名稱
            api_key: API Key
            max_concurrent: 最大併發數
        """
        self.provider = provider.lower()
        self.gemini_model = gemini_model
        self.custom_endpoint = custom_endpoint
        self.custom_model = custom_model
        self.max_concurrent = max_concurrent
        self.semaphore = asyncio.Semaphore(max_concurrent)
        
        if self.provider == "gemini":
            if api_key is None:
                api_key = os.getenv("GEMINI_API_KEY")
                if not api_key:
                    raise ValueError("請設定 GEMINI_API_KEY")
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(gemini_model)
            print(f"🤖 使用 Gemini: {gemini_model}")
        
        elif self.provider == "custom":
            if not custom_endpoint or not custom_model:
                raise ValueError("使用 custom 提供者時，必須指定 custom_endpoint 和 custom_model")
            print(f"🤖 使用自訂端點: {custom_endpoint}")
            print(f"📦 模型: {custom_model}")
            print(f"⚡ 最大併發數: {max_concurrent}")
        
        else:
            raise ValueError(f"不支援的提供者: {provider}")
    
    async def generate_async(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_retries: int = 3
    ) -> str:
        """
        非同步生成回應
        
        Args:
            prompt: 輸入 prompt
            temperature: 溫度參數
            max_retries: 最大重試次數
            
        Returns:
            LLM 回應文字
        """
        async with self.semaphore:  # 控制併發數
            if self.provider == "gemini":
                return await self._generate_gemini_async(prompt, temperature, max_retries)
            elif self.provider == "custom":
                return await self._generate_custom_async(prompt, temperature, max_retries)
    
    async def _generate_gemini_async(
        self,
        prompt: str,
        temperature: float,
        max_retries: int
    ) -> str:
        """Gemini 非同步請求"""
        for attempt in range(max_retries):
            try:
                # Gemini SDK 不支援真正的 async，使用 run_in_executor
                loop = asyncio.get_event_loop()
                response = await loop.run_in_executor(
                    None,
                    lambda: self.model.generate_content(
                        prompt,
                        generation_config=genai.types.GenerationConfig(
                            temperature=temperature,
                        )
                    )
                )
                return response.text.strip()
            
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    await asyncio.sleep(wait_time)
                else:
                    return f"[ERROR: {str(e)}]"
    
    async def _generate_custom_async(
        self,
        prompt: str,
        temperature: float,
        max_retries: int
    ) -> str:
        """自訂端點非同步請求"""
        payload = {
            "model": self.custom_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "stream": False
        }
        
        for attempt in range(max_retries):
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        self.custom_endpoint,
                        json=payload,
                        timeout=aiohttp.ClientTimeout(total=60)
                    ) as response:
                        response.raise_for_status()
                        result = await response.json()
                        
                        if "choices" in result and len(result["choices"]) > 0:
                            return result["choices"][0]["message"]["content"].strip()
                        else:
                            raise ValueError(f"無效的回應格式: {result}")
            
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    await asyncio.sleep(wait_time)
                else:
                    return f"[ERROR: {str(e)}]"
    
    async def batch_generate(
        self,
        prompts: List[str],
        temperature: float = 0.0
    ) -> List[str]:
        """
        批次生成回應
        
        Args:
            prompts: prompt 列表
            temperature: 溫度參數
            
        Returns:
            回應列表
        """
        tasks = [
            self.generate_async(prompt, temperature)
            for prompt in prompts
        ]
        return await asyncio.gather(*tasks)
    
    def parse_prediction(self, response: str) -> Optional[int]:
        """解析預測值"""
        response = response.strip()
        
        if response.isdigit():
            value = int(response)
            if 1 <= value <= 5:
                return value
        
        numbers = re.findall(r'\b([1-5])\b', response)
        if numbers:
            return int(numbers[0])
        
        return None


# 向後相容
UnifiedLLMClient = AsyncLLMClient
