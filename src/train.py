import os
import pytorch_lightning as pl
from torch.utils.data import DataLoader, random_split
import torch

from transformers import AutoProcessor

from src.config import Config
from src.dataset import Qwen35VLSegDataset, qwen35_vl_collate_fn
# from src.utils.parser import parse_jsonl

def train_qwen35_vl_seg():
    from src.model import Qwen35VLSegModel
    from pytorch_lightning.callbacks import ModelCheckpoint
    
    print("=== 开始 Qwen3.5-VL-Seg 两阶段训练 ===")
    
    processor = AutoProcessor.from_pretrained(Config.LLM_MODEL_NAME, trust_remote_code=True)
    dataset = Qwen35VLSegDataset(data_path=Config.DATA_DIR, processor=processor, image_size=Config.IMAGE_SIZE)
    
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)
    
    train_dataloader_stage1 = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, collate_fn=qwen35_vl_collate_fn, num_workers=4)
    val_dataloader_stage1 = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, collate_fn=qwen35_vl_collate_fn, num_workers=4)
    
    # === 阶段一：以分割为中心的适配 ===
    print(">>> 阶段一：以分割为中心的适配 (Segmentation-Centric Adaptation)")
    model_stage1 = Qwen35VLSegModel(
        model_name_or_path=Config.LLM_MODEL_NAME,
        stage=1
    )
    
    checkpoint_callback_s1 = ModelCheckpoint(
        dirpath=os.path.join(Config.PROJECT_ROOT, "checkpoints", "qwen3.5-vl-seg", "stage1"),
        filename="stage1-{epoch:02d}",
        save_last=True
    )
    
    trainer_stage1 = pl.Trainer(
        max_epochs=Config.MAX_EPOCHS, 
        accelerator="auto",
        devices="auto",
        precision="bf16-mixed",
        callbacks=[checkpoint_callback_s1]
    )
    
    # 实际执行时取消注释
    trainer_stage1.fit(model_stage1, train_dataloaders=train_dataloader_stage1, val_dataloaders=val_dataloader_stage1)
    print("阶段一训练设置完成。")
    
    # === 阶段二：感知与理解的协同增强 ===
    print(">>> 阶段二：感知与理解的协同增强 (Synergistic Enhancement of Perception and Understanding)")
    
    train_dataloader_stage2 = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, collate_fn=qwen35_vl_collate_fn, num_workers=4)
    val_dataloader_stage2 = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, collate_fn=qwen35_vl_collate_fn, num_workers=4)
    
    # 实际执行时，阶段二应继承阶段一的最优权重
    # model_stage2 = Qwen35VLSegModel.load_from_checkpoint(checkpoint_callback_s1.best_model_path, stage=2)
    model_stage2 = Qwen35VLSegModel(
        model_name_or_path=Config.LLM_MODEL_NAME,
        stage=2
    )
    
    checkpoint_callback_s2 = ModelCheckpoint(
        dirpath=os.path.join(Config.PROJECT_ROOT, "checkpoints", "qwen3.5-vl-seg", "stage2"),
        filename="stage2-{epoch:02d}",
        save_last=True
    )
    
    trainer_stage2 = pl.Trainer(
        max_epochs=Config.MAX_EPOCHS,
        accelerator="auto",
        devices="auto",
        precision="bf16-mixed",
        callbacks=[checkpoint_callback_s2]
    )
    
    # 实际执行时取消注释
    trainer_stage2.fit(model_stage2, train_dataloaders=train_dataloader_stage2, val_dataloaders=val_dataloader_stage2)
    print("阶段二训练设置完成。")

if __name__ == "__main__":
    train_qwen35_vl_seg()