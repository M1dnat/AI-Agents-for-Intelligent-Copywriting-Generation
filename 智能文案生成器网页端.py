"""
智能文案生成器 - Gradio 网页端
功能：
- 多种文案类型和风格
- 批量生成
- AI 自动评分
- 导出到文件
"""

import os
import json
from datetime import datetime
from dotenv import load_dotenv
import gradio as gr
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing import List, Literal

load_dotenv()
API_KEY = os.getenv("API_KEY")


# 定义结构化输出
class CopywritingScore(BaseModel):
    """文案评分"""
    creativity: int = Field(description="创意性, 1-10分")
    clarity: int = Field(description="清晰度, 1-10分")
    appeal: int = Field(description="吸引力, 1-10分")
    overall: int = Field(description="综合评分, 1-10分")
    comment: str = Field(description="简短评语")


class Copywriting(BaseModel):
    """文案结果"""
    content: str = Field(description="文案内容")
    score: CopywritingScore = Field(description="质量评分")


class CopywritingBatch(BaseModel):
    """批量文案结果"""
    copies: List[Copywriting] = Field(description="文案列表")


class SmartCopywriter:
    """智能文案生成器"""

    def __init__(self):
        self.model = init_chat_model(
            "Qwen/Qwen3-8B",
            model_provider="openai",
            base_url="https://api.siliconflow.cn/v1",
            api_key=API_KEY,
            temperature=0.9
        )
        self.structured_model = self.model.with_structured_output(CopywritingBatch)

    def generate(
        self,
        product: str,
        copy_type: str,
        style: str,
        count: int = 3
    ) -> List[Copywriting]:
        """生成文案"""
        prompt = f"""你是一个专业的文案撰写专家。

任务：为以下产品创作 {copy_type} 文案

产品信息：
{product}

要求：
- 文案类型：{copy_type}
- 文案风格：{style}
- 生成数量：{count}个不同版本
- 每个文案都要有创意，不要重复
- 为每个文案打分并给出评语

输出：
请输出 {count} 个文案，每个文案包含内容和评分。
"""

        result = self.structured_model.invoke(prompt)
        return result.copies


def format_output(copies: List[Copywriting]) -> str:
    """格式化输出为美观的文本"""
    output = ""
    for i, copy in enumerate(copies, 1):
        output += f"""
{'='*60}
📝 版本 {i}
{'='*60}
{copy.content}

📊 评分详情：
   • 创意性：{copy.score.creativity}/10
   • 清晰度：{copy.score.clarity}/10
   • 吸引力：{copy.score.appeal}/10
   • 综合评分：{copy.score.overall}/10
💬 评语：{copy.score.comment}

"""
    return output


def generate_copies(
    product: str,
    copy_type: str,
    style: str,
    count: int,
    progress=gr.Progress()
) -> tuple:
    """Gradio 接口函数"""
    if not product.strip():
        return "❌ 请输入产品信息", None
    
    try:
        progress(0.2, desc="初始化生成器...")
        copywriter = SmartCopywriter()
        
        progress(0.4, desc=f"正在生成 {count} 个文案...")
        copies = copywriter.generate(
            product=product,
            copy_type=copy_type,
            style=style,
            count=count
        )
        
        progress(0.8, desc="格式化输出...")
        output_text = format_output(copies)
        
        # 保存到文件
        filename = save_to_file(copies)
        
        progress(1.0, desc="完成！")
        
        return output_text, filename
        
    except Exception as e:
        return f"❌ 生成失败：{str(e)}", None


def save_to_file(copies: List[Copywriting]) -> str:
    """保存到 JSON 文件"""
    filename = f"copywriting_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    
    data = {
        "generated_at": datetime.now().isoformat(),
        "copies": [
            {
                "content": c.content,
                "score": {
                    "creativity": c.score.creativity,
                    "clarity": c.score.clarity,
                    "appeal": c.score.appeal,
                    "overall": c.score.overall,
                    "comment": c.score.comment
                }
            }
            for c in copies
        ]
    }
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    return filename


# 示例数据
EXAMPLES = [
    ["产品：AI编程助手\n特点：实时代码补全、智能错误检测、支持20+语言", "广告", "专业", 3],
    ["活动：LangChain 1.0课程上线\n包含：10节课程、实战项目、适合Python开发者", "社交媒体", "轻松", 2],
    ["服务：24小时在线客服\n优势：响应快速、专业解答、态度友好", "广告", "幽默", 3],
]


# 创建 Gradio 界面
def create_interface():
    with gr.Blocks(title="智能文案生成器", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # ✍️ 智能文案生成器
    
        基于 AI 的智能文案撰写助手，支持多种类型和风格，自动评分。
        
        ---
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📝 输入参数")
                
                product_input = gr.Textbox(
                    label="产品/活动信息",
                    placeholder="请详细描述你的产品、服务或活动...\n例如：\n产品：智能手表\n特点：健康监测、长续航、时尚设计",
                    lines=8
                )
                
                copy_type = gr.Dropdown(
                    label="文案类型",
                    choices=["广告", "社交媒体", "邮件", "博客"],
                    value="广告"
                )
                
                style = gr.Dropdown(
                    label="文案风格",
                    choices=["正式", "轻松", "幽默", "专业"],
                    value="专业"
                )
                
                count = gr.Slider(
                    label="生成数量",
                    minimum=1,
                    maximum=5,
                    step=1,
                    value=3
                )
                
                generate_btn = gr.Button("🚀 生成文案", variant="primary", size="lg")
                
                gr.Markdown("### 📋 示例")
                gr.Examples(
                    examples=EXAMPLES,
                    inputs=[product_input, copy_type, style, count],
                    label="点击试试"
                )
            
            with gr.Column(scale=1):
                gr.Markdown("### ✨ 生成结果")
                
                output_text = gr.Textbox(
                    label="文案内容",
                    lines=25,
                    interactive=False
                )
                
                output_file = gr.File(
                    label="📁 导出文件 (JSON)",
                    interactive=False
                )
        
        # 绑定事件
        generate_btn.click(
            fn=generate_copies,
            inputs=[product_input, copy_type, style, count],
            outputs=[output_text, output_file]
        )
        
        gr.Markdown("""
        ---
        ### 💡 使用说明
        1. **详细描述**：越详细的产品信息，生成的文案越精准
        2. **选择类型**：广告/社交媒体/邮件/博客
        3. **选择风格**：正式/轻松/幽默/专业
        4. **点击生成**：稍等片刻即可获得带评分的专业文案
        
        ### 📊 评分标准
        - 创意性：文案的新颖程度
        - 清晰度：信息传达的清晰程度
        - 吸引力：对目标用户的吸引程度
        - 综合评分：整体质量评价
        """)
    
    return demo


if __name__ == "__main__":
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860
    )

#使用cpolar进行公网展示
#https://www.cpolar.com/

#步骤1：启动翻译程序（终端1）
#python 智能文案生成器网页端.py

#步骤2：启动 cpolar 隧道（终端2）
#& "C:\Program Files\cpolar\cpolar.exe" http 7860