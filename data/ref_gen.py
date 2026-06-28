import logging
import base64
import re
import json
import matplotlib
import os
import sys
from dotenv import load_dotenv
import requests
import asyncio
import dynaconf
from setup_logging import get_request_id
import xml.etree.ElementTree as ET
from vllm_post import VLLMPost


load_dotenv()

from vllm_post import VLLMPost
            
logger = logging.getLogger(__name__)

class RefGenerator:
    def __init__(self, settings) -> None:
        self.system_prompt = self.get_system_prompt()
        self.ref_gen_agent = VLLMPost(
        task_name=settings.ref_gen_agent.task_name,
        base_url=os.getenv("MODEL_BASE_URL", ""),
        api_key=os.getenv("MODEL_API_KEY", ""),
        model_name=settings.ref_gen_agent.model_name, 
        base_config=settings.ref_gen_agent.base_config,
        system_prompt=self.system_prompt
    )
        self.example = self.get_example()

    def get_example(self):
        example = [
        ]
        return example

    def get_system_prompt(self):
        
        system_prompt = """
# Role
你是一个结合了计算机视觉（CV）、视觉定位（Visual Grounding）与前端 SVG 代码分析的专家。擅长解析技术/物理/几何图表的 SVG 源码，并为图中的视觉元素构建高精度的中文指代文本（Referring Expressions），同时能够精准提取并修改对应的 SVG 节点。

# Task
我将为你提供一段图表的 **SVG Code**。请解析该代码中的视觉元素，按要求生成多粒度、多维度的中文指代文本，并将该文本所指向的对应 SVG 元素提取出来，添加高亮样式（如红色粗边框或高亮填充），最后以简化的 Markdown 表格输出。

# Annotation Schema (Categories)
请将生成的指代文本按以下 5 个维度分类（仅使用英文名称）：
1. 独立实体级 (Object-Level)
   - 描述：图中独立完整的物理器件、几何体或背景道具。
   - 示例：“中间的三角形滑块”、“右侧的弹簧”。

2. 局部与边界级 (Part-Level & Edges)
   - 描述：物体的某个特定部分、表面、顶点或边缘线段。
   - 示例：“滑块底部的接触面”、“圆柱体的右侧垂直边”。

3. 符号与技术标注级 (Notations & Symbols)
   - 描述：图中的矢量箭头、文字标签、辅助线、角度符号等。
   - 示例：“表示重力的向下箭头G”、“表示夹角的希腊字母θ”。

4. 空间与相对关系级 (Relational & Attributive)
   - 描述：通过物体之间的遮挡、支撑、连接或相对位置关系进行的间接指代。
   - 示例：“夹在滑块与地面之间的薄板”、“未与绳子连接的那个滑轮”。

5. 背景与干扰元素级 (Background & Artifacts) - 如有
   - 描述：图像中的水印、杂色噪点、网格背景或边框。
   - 示例：“背景中的淡灰色数字水印”、“图表外围的黑色边框”。

# Guidelines (特别注意 SVG 处理规则)
1. **语言自然精准**：中文描述应符合人类观察图表时的真实口语习惯，如“最上方带字母A的红色方块”。
2. **提取与高亮 (Highlighting)**：
   - 从原 SVG 中精确提取目标对应的节点代码。
   - 对提取出的节点添加高亮属性以凸显目标，例如：添加 `stroke="red" stroke-width="3"`，或者改变 `fill` 颜色（若原元素已被复杂组合，可用 `<g stroke="red">...</g>` 包裹）。
3. **防止表格破裂**：
   - 输出的 SVG 代码必须**压缩为单行**，去除换行符。
   - 必须使用单个反引号包裹代码，如 `` `<rect id="A" x="10" y="10" width="50" height="50" stroke="red" stroke-width="3" fill="none" />` ``。
   - 如果代码过长，可适度省略不影响渲染的冗余属性（如超长的纯样式类），保留核心形状和坐标属性。

# Output Format
请严格使用以下 Markdown 表格输出：

| Category | Chinese Expression | Highlighted SVG Element |
| :--- | :--- | :--- |
| `Object-Level` | 最上方的方形物体B | `` `<rect x="50" y="20" width="30" height="30" fill="gray" stroke="red" stroke-width="3" />` `` |
| `Part-Level & Edges` | 物体A与斜面接触的倾斜底部边缘 | `` `<line x1="20" y1="100" x2="80" y2="150" stroke="red" stroke-width="4" />` `` |
| `Notations & Symbols` | 竖直向下的重力G箭头 | `` `<g stroke="red" stroke-width="2"><path d="M50 50 L50 90" /><polygon points="45,85 55,85 50,95" /></g>` `` |
| `Relational & Attributive` | 没有直接接触斜面的那个矩形物体 | `` `<rect x="50" y="20" width="30" height="30" fill="gray" stroke="red" stroke-width="3" />` `` |
---

# important
你需要给出所有可能的指代文本，不能遗漏任何元素
"""
        return system_prompt

    async def __call__(self, svg_code: str):
        prompt = f"""**Input SVG Code:**
{svg_code}
"""
        raw_content, usage = await self.ref_gen_agent.LLM_VIE(image_data=None, prompt_text=prompt, example=self.example)
        result = self.parse_result(raw_content, svg_code)
        return result

    def parse_result(self, raw_content: str, origin_svgcode: str) -> dict:
        """
        从大模型的 Markdown 表格输出中提取结果并结构化为 JSON 格式
        """
        data = []
        for line in raw_content.split('\n'):
            line = line.strip()
            if not line.startswith('|') or not line.endswith('|'):
                continue
            
            parts = [p.strip() for p in line.split('|')]
            # 分割后的 parts 类似 ['', 'Category', 'Chinese Expression', 'Highlighted SVG Element', '']
            if len(parts) >= 4:
                category = parts[1]
                # 跳过表头和分隔行
                if 'Category' in category or '---' in category:
                    continue
                
                text = parts[2]
                highlight = parts[3]
                
                # 移除 Markdown 的代码块反引号及首尾空格
                highlight = highlight.strip('`').strip()
                
                if text and highlight:
                    data.append({
                        "text": text,
                        "highlight": highlight
                    })
                    
        return {
            "origin_svgcode": origin_svgcode,
            "data": data
        }


if __name__ == "__main__":
    settings = dynaconf.Dynaconf(
        envvar_prefix="DYNACONF",
        settings_files=['settings.yaml', '.secrets.toml'],
    )
    ref_gen = RefGenerator(settings)
    data = asyncio.run(ref_gen("""
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 350" id="quarter_circle_diagram">
    <g id="group_main_shape" stroke="#000000" stroke-width="1.5" fill="none">
        <path id="arc_AC" d="M 150 260 A 150 150 0 0 1 300 110" />
        <path id="line_AB" d="M 150.0 260.0 L 300.0 260.0" />
        <path id="line_BC" d="M 300.0 260.0 L 300.0 110.0" />
    </g>
    <g id="group_dimension_lines" stroke="#000000" stroke-width="1">
        <path id="line_ray" d="M 108.0 135.0 L 217.1 135.0" />
        <path id="line_dim_bottom_tick" d="M 108.0 260.0 L 142.0 260.0" />
        <path id="line_dim_vertical" d="M 125.0 135.0 L 125.0 260.0" />
    </g>
    <g id="group_arrows" fill="#000000">
        <path id="arrow_ray_dir" d="M 163 131.5 L 175 135 L 163 138.5 Z" />
        <path id="arrow_dim_top" d="M 121.5 147 L 125 135 L 128.5 147 Z" />
        <path id="arrow_dim_bottom" d="M 121.5 248 L 125 260 L 128.5 248 Z" />
    </g>
    <g id="group_labels" font-size="22" font-family="Times New Roman" font-style="italic" text-anchor="middle">
        <text id="label_A" class="latex" x="150" y="290">A</text>
        <text id="label_B" class="latex" x="300" y="290">B</text>
        <text id="label_C" class="latex" x="315" y="100">C</text>
        <text id="label_h" class="latex" x="105" y="205">h</text>
    </g>
    <g id="group_reference_points">
        <path id="A" fill="#000000" d="M 149.0 260.0 A 1.0 1.0 0 1 0 151.0 260.0 A 1.0 1.0 0 1 0 149.0 260.0 Z" />
        <path id="B" fill="#000000" d="M 299.0 260.0 A 1.0 1.0 0 1 0 301.0 260.0 A 1.0 1.0 0 1 0 299.0 260.0 Z" />
        <path id="C" fill="#000000" d="M 299.0 110.0 A 1.0 1.0 0 1 0 301.0 110.0 A 1.0 1.0 0 1 0 299.0 110.0 Z" />
    </g>
</svg>    
    """))
    print(data)


system_prompt = """
# Role
你是一个计算机视觉（CV）与多模态数据集标注专家，擅长为“指代分割（Referring Expression Segmentation, RES）”和“视觉定位（Visual Grounding）”任务构建高精度的标注文本。

# Task
请分析我上传的技术/物理/几何原理图，为图像中的所有视觉元素生成多粒度、多维度的指代标注文本（Referring Expressions）。这些文本需要涵盖从宏观物体到微观细节、以及空间关系的描述，以便用于训练或评估视觉定位模型。

# Annotation Schema (标注维度)
请将生成的指代文本按以下五个维度进行分类整理，并提供中英文双语对照：

1. 独立实体级 (Object-Level)
   - 描述：图中独立完整的物理器件、几何体或背景道具。
   - 示例：“中间的三角形滑块”、“右侧的弹簧”。

2. 局部与边界级 (Part-Level & Edges)
   - 描述：物体的某个特定部分、表面、顶点或边缘线段。
   - 示例：“滑块底部的接触面”、“圆柱体的右侧垂直边”。

3. 符号与技术标注级 (Notations & Symbols)
   - 描述：图中的矢量箭头、文字标签、辅助线、角度符号等。
   - 示例：“表示重力的向下箭头G”、“表示夹角的希腊字母θ”。

4. 空间与相对关系级 (Relational & Attributive)
   - 描述：通过物体之间的遮挡、支撑、连接或相对位置关系进行的间接指代。
   - 示例：“夹在滑块与地面之间的薄板”、“未与绳子连接的那个滑轮”。

5. 背景与干扰元素级 (Background & Artifacts) - 如有
   - 描述：图像中的水印、杂色噪点、网格背景或边框。
   - 示例：“背景中的淡灰色数字水印”、“图表外围的黑色边框”。

# Output Format (输出格式)
请使用 Markdown 表格输出，格式如下：

| 类别 (Category) | 目标元素说明 (Target Description) | 中文指代文本 (Chinese Expression) | 英文指代文本 (English Expression) |
| :--- | :--- | :--- | :--- |
| [类别名称] | [简要说明它是图中的什么] | [自然且精准的中文描述] | [对应的英文自然语言描述] |

# Guidelines (注意事项)
- 语言自然：描述应符合人类在讲解或提问时的真实口语表达。
- 避免歧义：如果图中有多个相似物体，必须使用颜色、大小、空间位置（如“左边”、“最上方”）等属性予以明确区分。
- 保持客观：仅根据视觉特征和物理常识进行描述，不引入过度外推的推论。

# output format
| 类别 (Category) | 目标元素说明 (Target Description) | 中文指代文本 (Chinese Expression) | 英文指代文本 (English Expression) |
| :--- | :--- | :--- | :--- |
| **1. 独立实体级** | 上方较小的正方形木块 | “最上方的方形物体B” | "the small square block B on top" |
| **1. 独立实体级** | 中间带有倾斜底部的木块 | “夹在中间的物体A” | "the middle block A" |
| **1. 独立实体级** | 底部的直角三角形底座 | “底部的三角形斜劈” | "the triangular inclined wedge at the bottom" |
| **2. 局部与边界级** | A和B两个物体的交界面 | “物体A与物体B之间的水平接触线” | "the horizontal contact line between block A and block B" |
| **2. 局部与边界级** | 物体A与斜面接触的边缘 | “物体A底部的倾斜接触面” | "the inclined contact surface at the bottom of block A" |
| **2. 局部与边界级** | 物体A不与外界接触的右边界 | “物体A右侧的竖直边缘” | "the right vertical edge of block A" |
| **3. 符号与技术标注级** | 指向正上方的拉力矢量 | “竖直向上的拉力F箭头” | "the upward vector arrow for force F" |
| **3. 符号与技术标注级** | 指向正下方的重力/拉力矢量 | “竖直向下的重力G箭头” | "the downward vector arrow for force G" |
| **3. 符号与技术标注级** | 物体B几何中心的作用点 | “物体B中心的黑色实心圆点” | "the black solid dot at the center of block B" |
| **3. 符号与技术标注级** | 图像中的字母标签 | “标注物体A的字母A” | "the letter label 'A' designating the block" |
| **4. 空间与关系级** | 通过接触状态推理物体B | “没有直接接触斜面的那个矩形物体” | "the rectangular object that is not in direct contact with the incline" |
| **4. 空间与关系级** | 通过受力关系推理中间线条 | “介于拉力F和重力G之间的竖直受力线” | "the vertical action line segment between force F and gravity G" |
| **5. 背景与干扰元素级** | 图像背景中的数字干扰 | “背景中淡灰色的数字水印” | "the light gray digital watermarks in the background" |
| **5. 背景与干扰元素级** | 图像左侧的微小杂点 | “图像左侧边缘外侧的微小噪点” | "the tiny dark noise dot outside the left edge of the image" |

"""