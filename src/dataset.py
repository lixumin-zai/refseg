import json
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
import os

class Qwen35VLSegDataset(Dataset):
    """
    针对 Qwen3.5-VL-Seg 两阶段训练的数据集
    处理 SA1B-ORS (CoRS & DeRS) 数据格式
    """
    def __init__(self, data_path, processor, image_size=448):
        self.data_path = data_path
        self.processor = processor
        self.image_size = image_size
        self.data = self._load_data()

    def _load_data(self):
        data = []
        if os.path.exists(self.data_path):
            with open(self.data_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
        else:
            print(f"⚠️ 找不到数据文件 {self.data_path}，使用假数据替代以保证网络连通性测试。")
            # 伪造 SA1B-ORS 格式的数据
            data = [
                {
                    "image_path": "dummy.jpg", 
                    "instruction": "Find the red car on the left.", 
                    "bbox": [0.1, 0.1, 0.5, 0.5], # 归一化坐标
                    "mask_path": "dummy_mask.png"
                }
            ] * 10
        return data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 1. 图像处理
        try:
            image = Image.open(item['image_path']).convert('RGB')
        except Exception:
            # 文件不存在时返回黑色图像
            image = Image.new('RGB', (self.image_size, self.image_size), color='black')
            
        # 2. 文本处理 (指令)
        instruction = item['instruction']
        
        if self.processor is not None:
            # 实际 Qwen-VL Processor 调用
            inputs = self.processor(images=image, text=instruction, return_tensors="pt")
            pixel_values = inputs['pixel_values'].squeeze(0)
            input_ids = inputs['input_ids'].squeeze(0)
        else:
            # 占位符
            pixel_values = torch.randn(3, self.image_size, self.image_size)
            input_ids = torch.randint(0, 1000, (20,))
            
        # 3. Bounding Box (用于作为先验引导 Decoder)
        bbox = torch.tensor(item['bbox']).float() # [4]
        
        # 4. Ground-Truth Mask 处理
        mask = torch.zeros((self.image_size, self.image_size), dtype=torch.long)
        try:
            if os.path.exists(item['mask_path']):
                mask_img = Image.open(item['mask_path']).convert('L')
                mask_img = mask_img.resize((self.image_size, self.image_size), Image.NEAREST)
                mask = torch.tensor(np.array(mask_img)) > 128
        except Exception:
            # 伪造掩码
            x1, y1, x2, y2 = [int(c * self.image_size) for c in bbox]
            mask[y1:y2, x1:x2] = 1
            
        return {
            'pixel_values': pixel_values,
            'input_ids': input_ids,
            'bbox': bbox,
            'mask': mask,
            'instruction': instruction
        }

def qwen35_vl_collate_fn(batch):
    pixel_values = torch.stack([item['pixel_values'] for item in batch])
    
    # 动态 Pad 文本序列
    input_ids = [item['input_ids'] for item in batch]
    input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=0)
    
    bboxes = torch.stack([item['bbox'] for item in batch]).unsqueeze(1) # (B, 1, 4)
    gt_masks = torch.stack([item['mask'] for item in batch]).unsqueeze(1) # (B, 1, H, W)
    
    # 伪造 Semantic Features (在真实模型中应从 LLM 文本编码器中提取)
    # 因为 Mask Decoder 的 query construction 需要结合 bounding box 和 semantic features
    B = len(batch)
    semantic_features = torch.randn(B, 1, 4096)
    
    return {
        'images': pixel_values,
        'input_ids': input_ids,
        'bboxes': bboxes,
        'semantic_features': semantic_features,
        'gt_masks': gt_masks
    }
