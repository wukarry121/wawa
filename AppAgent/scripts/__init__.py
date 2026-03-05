# scripts/__init__.py
# 导出配置工具
from .config import load_config
# 导出模型类
from .model import OpenAIModel, QwenModel, DoubaoModel, call_doubao_vision
# 导出通用工具函数
from .utils import print_with_color, encode_image