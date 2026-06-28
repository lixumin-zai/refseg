import os
import re
import io
import sys

try:
    import cairosvg
    from PIL import Image
    import numpy as np
except ImportError:
    print("Missing dependencies! Please install them by running:")
    print("pip install cairosvg pillow numpy")
    sys.exit(1)

def create_mask_from_highlight(origin_svgcode: str, highlight_element: str, output_path: str):
    """
    将抽取的 highlighted SVG 元素转为黑白二值 Mask 图像。
    原理：将 highlight 元素在透明背景下渲染，通过提取 PNG 的 Alpha 通道来生成 Mask。
    """
    # 1. 从原 SVG 中提取 viewBox 或 width/height，确保坐标系和尺寸一致
    viewbox_match = re.search(r'viewBox=["\']([^"\']+)["\']', origin_svgcode)
    viewbox = viewbox_match.group(1) if viewbox_match else "0 0 800 800"
    
    # 2. 清理 highlight 字符串（去除 Markdown 的反引号等）
    highlight_element = highlight_element.strip('`').strip()
    
    # 3. 构造独立的 SVG，设置背景为透明
    standalone_svg = f'''<?xml version="1.0" encoding="UTF-8"?>
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="{viewbox}">
        {highlight_element}
    </svg>'''
    
    # 4. 使用 cairosvg 将 SVG 渲染为 PNG (内存中)
    try:
        png_data = cairosvg.svg2png(bytestring=standalone_svg.encode('utf-8'))
    except Exception as e:
        print(f"渲染 SVG 失败: {e}")
        return False
        
    # 5. 使用 PIL 读取 PNG 并生成二值 Mask
    image = Image.open(io.BytesIO(png_data)).convert("RGBA")
    
    # 提取 Alpha 通道（透明度通道），凡是有内容的地方 alpha > 0
    alpha = np.array(image)[:, :, 3]
    
    # 创建二值 Mask（255 为前景白，0 为背景黑）
    mask = np.zeros_like(alpha)
    mask[alpha > 0] = 255
    
    # 保存 Mask
    mask_image = Image.fromarray(mask, mode='L')
    mask_image.save(output_path)
    return True

def process_data(input_data: dict, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    origin_svgcode = input_data.get('origin_svgcode', '')
    
    for idx, item in enumerate(input_data.get('data', [])):
        text = item.get('text', f'item_{idx}')
        highlight = item.get('highlight', '')
        
        if not highlight:
            continue
            
        # 构造安全的文件名
        safe_text = re.sub(r'[^\w\-_\. ]', '_', text)[:50]
        output_path = os.path.join(output_dir, f"mask_{idx}_{safe_text}.png")
        
        print(f"正在处理 [{idx}]: {text}")
        success = create_mask_from_highlight(origin_svgcode, highlight, output_path)
        if success:
            print(f"  -> 已保存 Mask 至: {output_path}")

if __name__ == "__main__":
    # 测试数据
    sample_data = {
        'origin_svgcode': '''
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 350" id="quarter_circle_diagram">
    <g id="group_main_shape" stroke="#000000" stroke-width="1.5" fill="none">
        <path id="arc_AC" d="M 150 260 A 150 150 0 0 1 300 110" />
        <path id="line_AB" d="M 150.0 260.0 L 300.0 260.0" />
        <path id="line_BC" d="M 300.0 260.0 L 300.0 110.0" />
    </g>
</svg>
        ''',
        'data': [
            {'text': '图中的四分之一圆弧曲线', 'highlight': '`<path id="arc_AC" d="M 150 260 A 150 150 0 0 1 300 110" stroke="red" stroke-width="3" fill="none" />`'},
            {'text': '扇形底部的水平直线边缘', 'highlight': '`<path id="line_AB" d="M 150.0 260.0 L 300.0 260.0" stroke="red" stroke-width="3" fill="none" />`'},
            {'text': '图形右侧的垂直边缘线段', 'highlight': '`<path id="line_BC" d="M 300.0 260.0 L 300.0 110.0" stroke="red" stroke-width="3" fill="none" />`'},
            {'text': '表示高度的斜体字母h', 'highlight': '`<text id="label_h" class="latex" x="105" y="205" font-size="22" font-family="Times New Roman" font-style="italic" text-anchor="middle" fill="red">h</text>`'},
            {'text': '水平向右的射线箭头', 'highlight': '`<path id="arrow_ray_dir" d="M 163 131.5 L 175 135 L 163 138.5 Z" fill="red" stroke="red" stroke-width="1" />`'},
            {'text': '位于图形最左侧、用于标注高度的垂直辅助线', 'highlight': '`<path id="line_dim_vertical" d="M 125.0 135.0 L 125.0 260.0" stroke="red" stroke-width="3" fill="none" />`'},
            {'text': '位于直角顶点处的字母B标签', 'highlight': '`<text id="label_B" class="latex" x="300" y="290" font-size="22" font-family="Times New Roman" font-style="italic" text-anchor="middle" fill="red">B</text>`'}
        ]
    }
    
    # 默认输出目录与当前脚本同级目录的 masks 文件夹中
    output_directory = os.path.join(os.path.dirname(os.path.abspath(__file__)), "masks")
    process_data(sample_data, output_directory)
    print(f"\n所有 Mask 已生成完毕，请查看目录: {output_directory}")
