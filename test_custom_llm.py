"""
測試自訂 LLM 端點連接
"""

import sys
from pathlib import Path

# 加入專案路徑
sys.path.insert(0, str(Path(__file__).parent))

from src.llm_client import UnifiedLLMClient


def test_custom_endpoint():
    """測試自訂端點"""
    
    print("🧪 測試自訂 LLM 端點連接")
    print("=" * 70)
    
    # 初始化客戶端
    client = UnifiedLLMClient(
        provider='custom',
        custom_endpoint='http://192.168.1.100:11434/v1/chat/completions',
        custom_model='gpt-oss:120b'
    )
    
    # 測試 prompt
    test_prompt = """Given the following survey responses (scale 1-5, where 1=Strongly agree, 5=Strongly disagree):

- illcure: 2
- pplcure: 3
- pprlydc: 1
- follwdc: 2
- dsplvpr: 4
- dctreql: 3
- dcdisc: 4
- mdmemo: 2
- mdsexlf: 3

Predict the response value (1-5) for the following question:
"Approve if healthy people use medicines to loose weight"

Answer with ONLY a single number (1, 2, 3, 4, or 5)."""
    
    print("\n📝 測試 Prompt:")
    print(test_prompt[:200] + "...")
    
    print("\n🚀 呼叫 API...")
    response = client.generate(test_prompt, temperature=0.0)
    
    print(f"\n✅ 原始回應: {response}")
    
    # 測試解析
    prediction = client.parse_prediction(response)
    print(f"🔢 解析結果: {prediction}")
    
    if prediction and 1 <= prediction <= 5:
        print(f"✅ 測試成功！預測值: {prediction}")
    else:
        print(f"⚠️ 解析失敗，請檢查回應格式")
    
    print("\n" + "=" * 70)


if __name__ == '__main__':
    test_custom_endpoint()
