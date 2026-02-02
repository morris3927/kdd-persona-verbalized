"""
Prompt 建構器
實作三種不同的 prompt 生成策略
"""

from typing import Dict
from src.llm_client import GeminiClient


# 量表標籤對應
SCALE_LABELS = {
    1: "Strongly agree",
    2: "Agree", 
    3: "Neither agree nor disagree",
    4: "Disagree",
    5: "Strongly disagree"
}


class PromptBuilder:
    """Prompt 建構器"""
    
    def __init__(self, column_descriptions: Dict[str, str]):
        """
        初始化 Prompt 建構器
        
        Args:
            column_descriptions: {column_name: english_description}
        """
        self.descriptions = column_descriptions
    
    # ========== 實驗 1: Tabular ==========
    
    def build_tabular_prompt(self, input_features: Dict[str, int], target_feature: str) -> str:
        """
        建立 Tabular prompt（直接給數值，但包含欄位解釋）
        
        Args:
            input_features: {feature_name: value} 的字典（9個）
            target_feature: 目標欄位名稱
            
        Returns:
            完整的 prompt
        """
        # 建立輸入特徵列表（包含欄位解釋）
        feature_lines = []
        for feat, value in input_features.items():
            desc = self.descriptions.get(feat, feat)
            feature_lines.append(f"- {desc}: {value}")
        
        features_text = "\n".join(feature_lines)
        target_desc = self.descriptions.get(target_feature, target_feature)
        
        prompt = f"""Given the following survey responses (scale 1-5, where 1=Strongly agree, 5=Strongly disagree):

{features_text}

Predict the response value (1-5) for the following question:
"{target_desc}"

Answer with ONLY a single number (1, 2, 3, 4, or 5)."""
        
        return prompt
    
    # ========== 實驗 2: Template-Persona ==========
    
    def build_template_persona_prompt(self, input_features: Dict[str, int], target_feature: str) -> str:
        """
        建立 Template-Persona prompt（rule-based 敘事，不顯示分數）
        
        Args:
            input_features: {feature_name: value} 的字典（9個）
            target_feature: 目標欄位名稱
            
        Returns:
            完整的 prompt
        """
        # 建立 persona 描述（只顯示文字標籤，不顯示分數）
        persona_lines = []
        for feat, value in input_features.items():
            desc = self.descriptions.get(feat, feat)
            label = SCALE_LABELS.get(value, f"rated {value}")
            
            persona_lines.append(f"- Regarding '{desc}': {label}")
        
        persona_text = "\n".join(persona_lines)
        target_desc = self.descriptions.get(target_feature, target_feature)
        
        prompt = f"""This survey respondent has the following attitudes toward health and medical care:

{persona_text}

Based on this respondent's profile, predict their response (1-5) to the following question:
"{target_desc}"

Scale: 1=Strongly agree, 2=Agree, 3=Neither agree nor disagree, 4=Disagree, 5=Strongly disagree

Answer with ONLY a single number (1, 2, 3, 4, or 5)."""
        
        return prompt
    
    # ========== 實驗 3: LLM-Persona ==========
    
    def generate_persona_description(self, input_features: Dict[str, int], llm_client: GeminiClient) -> str:
        """
        使用 LLM 生成自然語言 persona 描述（不顯示分數）
        
        Args:
            input_features: {feature_name: value} 的字典（9個）
            llm_client: Gemini 客戶端
            
        Returns:
            LLM 生成的 persona 描述
        """
        # 建立輸入資料（只顯示文字標籤，不顯示分數）
        feature_lines = []
        for feat, value in input_features.items():
            desc = self.descriptions.get(feat, feat)
            label = SCALE_LABELS.get(value, f"rated {value}")
            feature_lines.append(f"- {desc}: {label}")
        
        features_text = "\n".join(feature_lines)
        
        prompt = f"""Based on the following survey responses about health and medical attitudes, write a natural, coherent paragraph (2-3 sentences) describing this person's overall perspective on healthcare, medicine usage, and doctor-patient relationships.

Survey responses (scale 1-5, where 1=Strongly agree, 5=Strongly disagree):
{features_text}

Write a concise persona description that captures their key attitudes and beliefs. Do not list the responses; instead, synthesize them into a narrative."""
        
        persona = llm_client.generate(prompt, temperature=0.3)
        return persona
    
    def build_llm_persona_prompt(self, persona_description: str, target_feature: str) -> str:
        """
        使用 LLM 生成的 persona 建立預測 prompt
        
        Args:
            persona_description: LLM 生成的 persona 描述
            target_feature: 目標欄位名稱
            
        Returns:
            完整的 prompt
        """
        target_desc = self.descriptions.get(target_feature, target_feature)
        
        prompt = f"""Here is a description of a survey respondent's attitudes toward health and medical care:

"{persona_description}"

Based on this person's profile, predict their response (1-5) to the following question:
"{target_desc}"

Scale: 1=Strongly agree, 2=Agree, 3=Neither agree nor disagree, 4=Disagree, 5=Strongly disagree

Answer with ONLY a single number (1, 2, 3, 4, or 5)."""
        
        return prompt
