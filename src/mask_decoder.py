import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatialAdapter(nn.Module):
    """
    1. 多尺度空间特征注入 (Multi-scale Spatial Feature Injection)
    在 ViT 的中间层特征中引入轻量级的空间适配器，以丰富用于密集预测的视觉特征。
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class SpatialSemanticQueryConstruction(nn.Module):
    """
    2. 空间-语义 Query 构建 (Spatial-semantic Query Construction)
    将边界框的几何坐标信息与语言语义特征进行联合编码融合，生成用于分割的 Object Query。
    """
    def __init__(self, semantic_dim, hidden_dim):
        super().__init__()
        self.bbox_embed = nn.Sequential(
            nn.Linear(4, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, hidden_dim // 2)
        )
        self.semantic_proj = nn.Linear(semantic_dim, hidden_dim // 2)
        
        self.query_fusion = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, bbox, semantic_feature):
        # bbox: (B, N, 4)
        # semantic_feature: (B, N, semantic_dim)
        bbox_feat = self.bbox_embed(bbox)
        sem_feat = self.semantic_proj(semantic_feature)
        
        fused = torch.cat([bbox_feat, sem_feat], dim=-1)
        query = self.query_fusion(fused)
        return query


class BoxGuidedPixelFusion(nn.Module):
    """
    3. 框引导的高分辨率像素融合 (Box-guided High-resolution Pixel Fusion)
    采用 Soft Gating 机制对浅层图像特征进行门控，随后将其与上采样后的深层视觉特征进行融合。
    """
    def __init__(self, shallow_dim, deep_dim, out_dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(shallow_dim, shallow_dim, kernel_size=1),
            nn.Sigmoid()
        )
        
        self.shallow_proj = nn.Conv2d(shallow_dim, out_dim, kernel_size=1)
        self.deep_proj = nn.Conv2d(deep_dim, out_dim, kernel_size=1)
        
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, shallow_feat, deep_feat, bbox_mask=None):
        # Soft gating
        gate_weight = self.gate(shallow_feat)
        shallow_feat = shallow_feat * gate_weight
        
        if bbox_mask is not None:
            shallow_feat = shallow_feat * bbox_mask
            
        shallow_feat = self.shallow_proj(shallow_feat)
        
        deep_feat = F.interpolate(deep_feat, size=shallow_feat.shape[-2:], mode='bilinear', align_corners=False)
        deep_feat = self.deep_proj(deep_feat)
        
        fused_feat = shallow_feat + deep_feat
        fused_feat = self.fusion_conv(fused_feat)
        
        return fused_feat


class MaskAwareQueryRefinement(nn.Module):
    """
    4. 迭代式 Mask 感知 Query 细化 (Iterative Mask-aware Query Refinement)
    从第一轮预测的 Mask 中池化提取目标感知的像素特征，反馈回 Query 中，进行第二轮精细化 Mask 预测。
    """
    def __init__(self, pixel_dim, query_dim):
        super().__init__()
        self.pixel_proj = nn.Linear(pixel_dim, query_dim)
        
        self.refine_fusion = nn.Sequential(
            nn.Linear(query_dim * 2, query_dim),
            nn.LayerNorm(query_dim),
            nn.ReLU(inplace=True),
            nn.Linear(query_dim, query_dim)
        )

    def forward(self, mask_pred, pixel_features, query):
        # mask_pred: (B, N, H, W)
        # pixel_features: (B, C, H, W)
        # query: (B, N, query_dim)
        B, N, H, W = mask_pred.shape
        _, C, _, _ = pixel_features.shape
        
        mask_prob = torch.sigmoid(mask_pred)
        mask_prob_flat = mask_prob.view(B, N, -1)
        mask_prob_flat = mask_prob_flat / (mask_prob_flat.sum(dim=-1, keepdim=True) + 1e-6)
        
        pixel_features_flat = pixel_features.view(B, C, -1)
        
        pooled_features = torch.bmm(mask_prob_flat, pixel_features_flat.transpose(1, 2))
        pooled_features = self.pixel_proj(pooled_features)
        
        refined_query = torch.cat([query, pooled_features], dim=-1)
        refined_query = self.refine_fusion(refined_query)
        
        return refined_query


class BoxGuidedMaskDecoder(nn.Module):
    """
    完整的框引导掩码解码器
    """
    def __init__(self, vit_dims=[256, 512, 1024, 1024], semantic_dim=4096, hidden_dim=256):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # 1. Multi-scale Spatial Feature Injection
        self.adapters = nn.ModuleList([
            SpatialAdapter(dim, hidden_dim) for dim in vit_dims
        ])
        
        # 2. Spatial-semantic Query Construction
        self.query_constructor = SpatialSemanticQueryConstruction(semantic_dim, hidden_dim)
        
        # 3. Box-guided High-resolution Pixel Fusion
        self.fusion3 = BoxGuidedPixelFusion(hidden_dim, hidden_dim, hidden_dim)
        self.fusion2 = BoxGuidedPixelFusion(hidden_dim, hidden_dim, hidden_dim)
        self.fusion1 = BoxGuidedPixelFusion(hidden_dim, hidden_dim, hidden_dim)
        
        # 4. Iterative Mask-aware Query Refinement
        self.query_refiner = MaskAwareQueryRefinement(hidden_dim, hidden_dim)
        
        self.mask_head_coarse = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.mask_head_fine = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, vit_features, bbox, semantic_feature, bbox_masks=None):
        # 1. Adapters
        adapted_feats = [adapter(f) for adapter, f in zip(self.adapters, vit_features)]
        
        # 3. Pixel Fusion
        fused3 = self.fusion3(adapted_feats[2], adapted_feats[3])
        fused2 = self.fusion2(adapted_feats[1], fused3)
        pixel_features = self.fusion1(adapted_feats[0], fused2, bbox_masks)
        
        # 2. Query Construction
        query = self.query_constructor(bbox, semantic_feature)
        
        # Mask prediction - Coarse
        query_embed_coarse = self.mask_head_coarse(query)
        mask_pred_coarse = torch.einsum("bnc,bchw->bnhw", query_embed_coarse, pixel_features)
        
        # 4. Query Refinement
        refined_query = self.query_refiner(mask_pred_coarse, pixel_features, query)
        
        # Mask prediction - Fine
        query_embed_fine = self.mask_head_fine(refined_query)
        mask_pred_fine = torch.einsum("bnc,bchw->bnhw", query_embed_fine, pixel_features)
        
        return {
            "mask_pred_coarse": mask_pred_coarse,
            "mask_pred_fine": mask_pred_fine,
            "pixel_features": pixel_features
        }
