# -*- coding: utf-8 -*-
import sys
import os

# ========== 【核心新增：一键保存所有测试结果到results文件夹】 ==========
# 结果保存的文件夹路径
result_save_dir = "./results/FLBA_test_result"
# 自动创建文件夹，不存在就新建，已存在也不会报错
os.makedirs(result_save_dir, exist_ok=True)

# 打开日志文件，所有终端输出、报错信息都会完整保存到这里
log_file_path = os.path.join(result_save_dir, "full_output.log")
log_file = open(log_file_path, "w", encoding="utf-8")

# 把终端的标准输出、错误输出全部重定向到日志文件
sys.stdout = log_file
sys.stderr = log_file

# ========== 1. 彻底解决模块找不到的问题 ==========
# 获取当前脚本所在的项目根目录（绝对路径，不会出错）
current_dir = os.path.dirname(os.path.abspath(__file__))
# 把项目根目录加入Python搜索路径
sys.path.insert(0, current_dir)

# ========== 2. 显存优化，避免8G显卡OOM报错 ==========
# 解决显存碎片化问题
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# 导入torch并清理空闲显存
import torch
torch.cuda.empty_cache()

# 禁止生成.pyc字节码文件
sys.dont_write_bytecode = True

# ========== 3. 导入项目核心模块，消除编辑器E402警告 ==========
from core.config import Config  # noqa: E402
from core import Poison_Test  # noqa: E402

# ========== 4. 测试配置（和你原有配置完全兼容） ==========
# 预训练模型的路径，确保这个文件夹里有config.yaml和model_best.pth
PATH = "./results/Baseline-miniImageNet--ravi-resnet18-5-1-May-07-2022-16-31-40_1poison"
# 测试参数，显存不够可以把test_episode改小（比如50/30）
VAR_DICT = {
    "test_epoch": 1,
    "device_ids": "cuda:0",
    "n_gpu": 1,
    "test_episode": 30,  # 显存不足请改小到50/30
    "episode_size": 1,
    "test_way": 5,
    "test_shot": 1,
}

# ========== 5. 主程序执行（带异常保护，报错也会完整保存日志） ==========
if __name__ == "__main__":
    try:
        # 运行前再次清理显存
        torch.cuda.empty_cache()
        # 加载配置文件
        config = Config(os.path.join(PATH, "config.yaml"), VAR_DICT).get_config_dict()
        # 初始化测试类
        test = Poison_Test(config, PATH)
        
        # 打印运行信息，会同步保存到日志
        print("="*50)
        print("FLBA后门攻击测试开始运行")
        print(f"日志与结果保存路径：{result_save_dir}")
        print(f"测试配置：test_episode={VAR_DICT['test_episode']}，episode_size={VAR_DICT['episode_size']}")
        print("="*50 + "\n")
        
        # 测试阶段禁用梯度计算，大幅降低显存占用
        with torch.no_grad():
            test.test_loop()
        
        # 运行完成提示
        print("\n" + "="*50)
        print("✅ 测试运行完成！所有结果已完整保存")
        print(f"📂 结果文件夹：{result_save_dir}")
        print(f"📄 完整日志文件：{log_file_path}")
        print("="*50)

    except Exception as e:
        # 如果运行报错，错误信息也会完整写入日志
        print("\n" + "="*50)
        print("❌ 测试运行出错，错误信息：")
        print(e)
        print("="*50)
        raise e
    finally:
        # 无论成功还是报错，都关闭文件，确保日志100%完整保存
        log_file.close()
        # 恢复终端的标准输出，不影响后续使用
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__