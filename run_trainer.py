 # -*- coding: utf-8 -*-
import sys
import os

# ========== 1. 路径基础配置 ==========
# 获取项目根目录绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

# ========== 2. 8G显卡显存优化 ==========
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"
os.environ["PYTORCH_TF32_OVERRIDE"] = "0"

import torch
torch.cuda.empty_cache()
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

sys.dont_write_bytecode = True

from core.config import Config  # noqa: E402
from core import Trainer  # noqa: E402

if __name__ == "__main__":
    # 正确的配置文件名
    yaml_file_name = "BaselinePlus-miniImageNet--ravi-resnet12-Table2.yaml"
    config_path = os.path.join(current_dir, "config", "reproduce", "Baseline++", yaml_file_name)

    # ========== 核心修复：强制覆盖所有路径参数，彻底解决非法路径问题 ==========
    OVERRIDE_DICT = {
        # 【关键修复】用相对路径，避免绝对路径拼到文件夹名里
        "dataset": "miniImageNet",
        "data_root": "./dataset",
        # 强制指定结果保存路径，不让代码乱拼接
        "save_path": "./results",
        # 8G显卡专属参数
        "device_ids": "0",
        "n_gpu": 1,
        "batch_size": 8,  # 进一步调小，避免显存不足
        "train_episode": 20,
        "test_episode": 30,
        "episode_size": 1,
    }

    # 加载配置并运行
    config = Config(config_path, OVERRIDE_DICT).get_config_dict()
    trainer = Trainer(config)
    trainer.train_loop()