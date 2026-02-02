"""
簡單的 API 測試腳本
測試自訂 LLM 端點是否正常運作
"""

import requests
import json


def test_api():
    """測試 API 連接"""
    
    print("🧪 測試自訂 LLM API")
    print("=" * 70)
    
    # API 設定
    endpoint = "http://192.168.1.100:11434/v1/chat/completions"
    
    # 測試 payload
    payload = {
        "model": "gpt-oss:120b",
        "messages": [
            {
                "role": "user",
                "content": "請回答一個數字 1 到 5 之間，只需要回答數字，不需要其他說明。"
            }
        ],
        "temperature": 0.0,
        "stream": False
    }
    
    print(f"📡 端點: {endpoint}")
    print(f"📦 模型: {payload['model']}")
    print(f"💬 測試訊息: {payload['messages'][0]['content']}")
    
    try:
        print("\n🚀 發送請求...")
        response = requests.post(
            endpoint,
            json=payload,
            timeout=30
        )
        
        print(f"📊 狀態碼: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"\n✅ 請求成功！")
            print(f"📄 完整回應:")
            print(json.dumps(result, indent=2, ensure_ascii=False))
            
            # 解析回應
            if "choices" in result and len(result["choices"]) > 0:
                content = result["choices"][0]["message"]["content"]
                print(f"\n💬 LLM 回應: {content}")
                print(f"✅ API 測試通過！")
            else:
                print(f"⚠️ 回應格式異常")
        else:
            print(f"❌ 請求失敗")
            print(f"錯誤訊息: {response.text}")
    
    except requests.exceptions.Timeout:
        print(f"❌ 請求超時（30秒）")
    except requests.exceptions.ConnectionError:
        print(f"❌ 無法連接到端點，請確認：")
        print(f"   1. 伺服器是否正在運行")
        print(f"   2. IP 和端口是否正確")
        print(f"   3. 網路連接是否正常")
    except Exception as e:
        print(f"❌ 發生錯誤: {e}")
    
    print("\n" + "=" * 70)


if __name__ == '__main__':
    test_api()
