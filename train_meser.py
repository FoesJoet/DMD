"""
Training script for DMD
"""
from run import DMD_run

# 如果要继续训练，指定checkpoint路径
resume_path = "./pt/dmd.pth"  # 最佳模型
# resume_path = "./pt/50.pth"  # 或者指定某个epoch的模型，例如50.pth

if __name__ == '__main__':
    DMD_run(model_name='dmd', dataset_name='multi-semer', is_tune=False, seeds=[1111], model_save_dir="./pt",
             res_save_dir="./result", log_dir="./log", mode='train', is_distill=True,
             resume_from_checkpoint=resume_path)
