# -*- coding: utf-8 -*-
import logging
import sys
import uuid
from contextvars import ContextVar
from typing import Optional

# 创建request_id的上下文变量
request_id_ctx_var: ContextVar[Optional[str]] = ContextVar('request_id', default=None)

class RequestIdFilter(logging.Filter):
    """添加request_id到日志记录中"""
    
    def filter(self, record):
        request_id = request_id_ctx_var.get()
        record.request_id = request_id or 'no-request-id'
        return True

def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None):
    """设置全局logging配置"""
    
    # 创建自定义格式器
    # 要求的格式: 2021-12-28 10:48:52.070 INFO [ActuatorAuthFilter:50][http-nio-28688-exec-4] - [TID: arch-projecttest-service.42.16406597320700108] [ActuatorAuthFilter.doFilter] request ip=10.240.128.106, path=/actuator/liveness-probe
    # 映射到Python logging:
    # %(asctime)s.%(msecs)03d %(levelname)s [%(name)s:%(lineno)s][%(threadName)s] - [TID: %(request_id)s] [%(funcName)s] %(message)s
    formatter = logging.Formatter(
        fmt='%(asctime)s.%(msecs)03d - %(levelname)s - rid: %(request_id)s - %(name)s:%(lineno)s - %(funcName)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 获取根logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper()))
    
    # 清除现有的handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # 添加request_id过滤器
    request_filter = RequestIdFilter()
    
    # 控制台输出handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(request_filter)
    root_logger.addHandler(console_handler)
    
    # 文件输出handler（如果指定了文件）
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        file_handler.addFilter(request_filter)
        root_logger.addHandler(file_handler)
    
    logging.info(f"Logging setup completed with level: {log_level}")

def generate_request_id() -> str:
    """生成新的request_id"""
    return str(uuid.uuid4())

def set_request_id(request_id: str):
    """设置当前请求的request_id"""
    request_id_ctx_var.set(request_id)

def get_request_id() -> Optional[str]:
    """获取当前请求的request_id"""
    request_id = request_id_ctx_var.get()
    if request_id is None:
        request_id = generate_request_id()
        set_request_id(request_id)
    return request_id