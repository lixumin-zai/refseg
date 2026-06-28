import os

class Config:
    # 项目根目录
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # 数据路径
    DATA_DIR = os.path.join(PROJECT_ROOT, "data", "sa1b_ors.jsonl")
    
    # 模型配置
    LLM_MODEL_NAME = "/apps1/home/worker/lixumin/ParaSVG/ckpt/Qwen3.5-0.8B"
    
    # 训练超参数
    BATCH_SIZE = 2
    MAX_EPOCHS = 10
    GRADIENT_ACCUMULATION_STEPS = 4
    
    # 学习率
    LEARNING_RATE_JOINT_LLM = 1e-5
    LEARNING_RATE_JOINT_DECODER = 1e-4
    
    # 序列长度限制
    LLM_MAX_SEQ_LEN = 1024
    DECODER_MAX_TAGS = 50
    DECODER_MAX_SEQ_LEN = 256
    
    # 图像与掩码尺寸
    IMAGE_SIZE = 448
    MASK_SIZE = 448
