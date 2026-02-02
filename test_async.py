"""
測試非同步 LLM 客戶端
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.llm_client_async import AsyncLLMClient


async def test_async_batch():
    """測試批次非同步請求"""
    
    print("🧪 測試非同步批次請求")
    print("=" * 70)
    
    # 初始化客戶端
    client = AsyncLLMClient(
        provider='custom',
        custom_endpoint='http://192.168.1.100:11434/v1/chat/completions',
        custom_model='gpt-oss:120b',
        max_concurrent=16
    )
    
    # 準備測試 prompts
    test_prompts = [
        "請回答一個數字 1 到 5 之間，只需要回答數字。",
        "請回答一個數字 1 到 5 之間，只需要回答數字。",
        "請回答一個數字 1 到 5 之間，只需要回答數字。",
        "請回答一個數字 1 到 5 之間，只需要回答數字。",
        "請回答一個數字 1 到 5 之間，只需要回答數字。",
    ]
    
    print(f"\n📝 測試 {len(test_prompts)} 個並發請求...")
    print(f"⚡ 最大併發數: {client.max_concurrent}")
    
    import time
    start = time.time()
    
    # 批次請求
    responses = await client.batch_generate(test_prompts, temperature=0.0)
    
    elapsed = time.time() - start
    
    print(f"\n✅ 完成！總耗時: {elapsed:.2f} 秒")
    print(f"⚡ 平均每個請求: {elapsed/len(test_prompts):.2f} 秒")
    print(f"\n📄 回應:")
    for i, response in enumerate(responses, 1):
        prediction = client.parse_prediction(response)
        print(f"  {i}. 原始: {response[:50]} | 解析: {prediction}")
    
    print("\n" + "=" * 70)


if __name__ == '__main__':
    asyncio.run(test_async_batch())
