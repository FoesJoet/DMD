"""
使用训练好的DMD模型对测试集进行预测并生成混淆矩阵
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import torch
import os
import sys
from pathlib import Path

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import get_config_regression
from data_loader import MMDataLoader
from trains import ATIO
from utils import assign_gpu, setup_seed
from trains.singleTask.model import dmd

def setup_model_and_test(args):
    """
    设置模型并进行测试

    Args:
        args: 配置参数

    Returns:
        y_true: 真实标签
        y_pred: 预测标签
    """
    # 设置随机种子
    setup_seed(1111)

    # 创建数据加载器
    dataloader = MMDataLoader(args, num_workers=0)

    # 创建模型
    model = getattr(dmd, 'DMD')(args)
    model = model.cuda()

    # 加载训练好的权重
    model_path = 'pt/dmd.pth'
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_weights=True))
        print(f"已加载模型权重: {model_path}")
    else:
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    # 创建训练器
    trainer = ATIO().getTrain(args)

    # 进行测试并获取详细结果
    print("开始测试...")

    # 修改：获取预测结果和真实标签
    model.eval()
    y_pred, y_true = [], []

    with torch.no_grad():
        for batch_data in dataloader['test']:
            vision = batch_data['vision'].cuda()
            audio = batch_data['audio'].cuda()
            labels = batch_data['labels']['M'].cuda()
            labels = labels.long().view(-1)

            # 前向传播
            output = model(audio, vision, text=None, is_distill=False)

            # 获取预测结果
            predictions = torch.argmax(output['output_logit'], dim=1)

            y_pred.extend(predictions.cpu().numpy())
            y_true.extend(labels.cpu().numpy())

    return np.array(y_true), np.array(y_pred)

def plot_confusion_matrix(y_true, y_pred, dataset_name="DMD"):
    """
    绘制混淆矩阵

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        dataset_name: 数据集名称
    """
    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred)

    # 标签名称
    labels = ['Normal', 'Excited', 'Quiet']

    # 验证数据
    print(f"真实标签唯一值: {np.unique(y_true)}")
    print(f"预测标签唯一值: {np.unique(y_pred)}")
    print(f"混淆矩阵形状: {cm.shape}")

    # 创建混淆矩阵热图
    plt.figure(figsize=(12, 10))

    # 使用seaborn创建热图
    ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                     xticklabels=labels, yticklabels=labels,
                     annot_kws={"size": 16}, cbar=True)

    plt.title(f'Confusion Matrix - {dataset_name}', fontsize=20, pad=20)
    plt.xlabel('Predicted Label', fontsize=16)
    plt.ylabel('True Label', fontsize=16)
    plt.xticks(fontsize=14, rotation=0)
    plt.yticks(fontsize=14, rotation=0)

    # 在每个单元格中添加百分比
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            total = cm[i, :].sum()
            percentage = cm[i, j] / total * 100 if total > 0 else 0
            ax.text(j + 0.5, i + 0.7, f'\n({percentage:.1f}%)',
                   ha='center', va='center', fontsize=12, color='red')

    plt.tight_layout()

    # 确保保存目录存在
    save_dir = "result/confusion_matrix"
    os.makedirs(save_dir, exist_ok=True)

    # 保存图像
    save_path = os.path.join(save_dir, f'{dataset_name.lower()}_confusion_matrix.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n混淆矩阵已保存到: {save_path}")

    # 计算并打印统计信息
    total_samples = len(y_true)
    correct_predictions = np.trace(cm)
    accuracy = correct_predictions / total_samples

    print(f"\n=== 测试结果统计 ===")
    print(f"数据集: {dataset_name}")
    print(f"总样本数: {total_samples}")
    print(f"正确预测数: {correct_predictions}")
    print(f"总体准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")

    # 各类别的性能
    class_recalls = cm.diagonal() / cm.sum(axis=1)
    class_precisions = cm.diagonal() / cm.sum(axis=0)

    print(f"\n=== 各类别性能 ===")
    for i, label in enumerate(labels):
        recall = class_recalls[i] if not np.isnan(class_recalls[i]) else 0
        precision = class_precisions[i] if not np.isnan(class_precisions[i]) else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        support = cm[i, :].sum()
        print(f"{label:8s} - 样本数: {support:4d}, "
              f"召回率: {recall:.4f}, 精确率: {precision:.4f}, F1分数: {f1:.4f}")

    # 打印详细的混淆矩阵
    print(f"\n=== 混淆矩阵详情 ===")
    print("行表示真实标签，列表示预测标签")
    header = "        " + " ".join(f"{label:8s}" for label in labels)
    print(header)
    for i, row in enumerate(cm):
        label_name = labels[i]
        row_str = f"{label_name:8s} " + " ".join(f"{count:8d}" for count in row)
        print(row_str)

    return cm, accuracy

def main():
    """
    主函数：使用训练好的模型测试并生成混淆矩阵
    """
    print("DMD模型测试和混淆矩阵生成")
    print("=" * 60)

    try:
        # 获取配置
        config_file = Path(__file__).parent / "config" / "config.json"
        args = get_config_regression('dmd', 'multi-semer', config_file)

        # 设置参数
        args['device'] = assign_gpu([0])
        args['train_mode'] = 'classification'
        args['mode'] = 'test'
        args['is_distill'] = False  # 测试时不使用蒸馏

        print(f"配置信息:")
        print(f"数据集: {args['dataset_name']}")
        print(f"模型: {args['model_name']}")
        print(f"设备: {args['device']}")

        # 检查模型文件
        model_path = 'pt/dmd.pth'
        if not os.path.exists(model_path):
            print(f"错误: 模型文件不存在: {model_path}")
            print("请确保模型文件存在")
            return

        # 运行测试
        print(f"\n开始测试...")
        y_true, y_pred = setup_model_and_test(args)

        print(f"测试完成，共处理 {len(y_true)} 个样本")

        # 生成混淆矩阵
        cm, accuracy = plot_confusion_matrix(y_true, y_pred, "DMD_MULTI-SEMER")

        print(f"\n" + "=" * 60)
        print(f"测试完成！总体准确率: {accuracy*100:.2f}%")

    except Exception as e:
        print(f"运行过程中出现错误: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()