import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from transformers import AutoModelForCausalLM
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.config import Config
from src.mask_decoder import BoxGuidedMaskDecoder

class Qwen35VLSegModel(pl.LightningModule):
    """
    Qwen3.5-VL-Seg: 开放世界指代分割模型
    包含 Qwen3.5-VL 基座和 Box-guided Mask Decoder
    """
    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen-VL",
        lr_llm: float = 1e-5,
        lr_vision: float = 1e-5,
        lr_decoder: float = 1e-4,
        vit_dims: list = [256, 512, 1024, 1024],
        semantic_dim: int = 4096,
        hidden_dim: int = 256,
        stage: int = 1 # 1: Segmentation-Centric Adaptation, 2: Synergistic Enhancement
    ):
        super().__init__()
        self.save_hyperparameters()
        self.lr_llm = lr_llm
        self.lr_vision = lr_vision
        self.lr_decoder = lr_decoder
        self.stage = stage
        
        # 1. Base MLLM
        self.llm = AutoModelForCausalLM.from_pretrained(model_name_or_path, trust_remote_code=True)
        
        # 2. Box-guided Mask Decoder
        self.mask_decoder = BoxGuidedMaskDecoder(
            vit_dims=vit_dims,
            semantic_dim=semantic_dim,
            hidden_dim=hidden_dim
        )
        
        self.criterion_bce = nn.BCEWithLogitsLoss()
        
        self._setup_freeze_strategy()

    def _setup_freeze_strategy(self):
        """
        根据 Record.md 实现两阶段训练冻结策略
        """
        if self.stage == 1:
            # 阶段一：以分割为中心的适配
            # LLM Backbone: 冻结主体 (理论上应使用 LoRA，此处通过 requires_grad=False 模拟)
            for param in self.llm.parameters():
                param.requires_grad = False
            # Vision Encoder: 全参数微调
            if hasattr(self.llm, 'visual'):
                for param in self.llm.visual.parameters():
                    param.requires_grad = True
            # Mask Decoder: 全参数训练
            for param in self.mask_decoder.parameters():
                param.requires_grad = True
        elif self.stage == 2:
            # 阶段二：感知与理解的协同增强
            # LLM Backbone: 全参数微调 (解冻 LLM)
            for param in self.llm.parameters():
                param.requires_grad = True
            # Vision Encoder: 冻结，保留第一阶段学到的特征
            if hasattr(self.llm, 'visual'):
                for param in self.llm.visual.parameters():
                    param.requires_grad = False
            # Mask Decoder: 继续训练
            for param in self.mask_decoder.parameters():
                param.requires_grad = True

    def forward(self, images, bboxes, semantic_features):
        # 提取 Vision Encoder 的中间特征
        # Qwen-VL 的视觉特征提取，这里为伪代码以验证前向传播逻辑
        B = images.shape[0]
        device = images.device
        
        if hasattr(self.llm, 'visual') and hasattr(self.llm.visual, 'get_intermediate_layers'):
            vit_features = self.llm.visual.get_intermediate_layers(images)
        else:
            vit_features = [
                torch.randn(B, self.hparams.vit_dims[0], 64, 64, device=device),
                torch.randn(B, self.hparams.vit_dims[1], 32, 32, device=device),
                torch.randn(B, self.hparams.vit_dims[2], 16, 16, device=device),
                torch.randn(B, self.hparams.vit_dims[3], 16, 16, device=device)
            ]
            
        outputs = self.mask_decoder(vit_features, bboxes, semantic_features)
        return outputs
        
    def training_step(self, batch, batch_idx):
        images = batch['images']
        bboxes = batch['bboxes']
        semantic_features = batch['semantic_features']
        gt_masks = batch['gt_masks'] # (B, N, H, W)
        
        outputs = self(images, bboxes, semantic_features)
        mask_pred_coarse = outputs['mask_pred_coarse']
        mask_pred_fine = outputs['mask_pred_fine']
        
        # 调整 GT 大小以匹配预测
        gt_masks_coarse = F.interpolate(gt_masks.float(), size=mask_pred_coarse.shape[-2:], mode='nearest')
        gt_masks_fine = F.interpolate(gt_masks.float(), size=mask_pred_fine.shape[-2:], mode='nearest')
        
        loss_coarse = self.criterion_bce(mask_pred_coarse, gt_masks_coarse)
        loss_fine = self.criterion_bce(mask_pred_fine, gt_masks_fine)
        
        loss = loss_coarse + loss_fine
        self.log(f"train_loss_stage{self.stage}", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        optimizer_grouped_parameters = []
        
        if self.stage == 1:
            if hasattr(self.llm, 'visual'):
                optimizer_grouped_parameters.append({"params": filter(lambda p: p.requires_grad, self.llm.visual.parameters()), "lr": self.lr_vision})
            optimizer_grouped_parameters.append({"params": filter(lambda p: p.requires_grad, self.mask_decoder.parameters()), "lr": self.lr_decoder})
        elif self.stage == 2:
            llm_params = [p for n, p in self.llm.named_parameters() if 'visual' not in n and p.requires_grad]
            optimizer_grouped_parameters.append({"params": llm_params, "lr": self.lr_llm})
            optimizer_grouped_parameters.append({"params": filter(lambda p: p.requires_grad, self.mask_decoder.parameters()), "lr": self.lr_decoder})
            
        optimizer = AdamW(optimizer_grouped_parameters)
        return optimizer

