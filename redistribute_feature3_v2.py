#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
重新划分feature3.pkl数据集，基于被试(subject)进行划分
确保每个被试只出现在训练集或验证集中，避免数据泄露
"""

import pickle
import numpy as np
import os
from collections import defaultdict
import re

def extract_subject_id(sample_id):
    """从样本ID中提取被试ID（中间数字）"""
    # 格式如: "01-1-1", "02-10-5" 等，第二个数字（第一个破折号后）为被试ID
    if isinstance(sample_id, str) and sample_id.count('-') >= 2:
        parts = sample_id.split('-')
        if len(parts) >= 2:
            return parts[1]  # 中间的数字是被试ID
    return None

def redistribute_feature3_by_subjects(feature3_path, output_path, val_ratio=0.2, random_seed=42):
    """
    基于被试重新划分feature3数据集
    确保每个被试只出现在训练集或验证集中
    """
    print(f"加载原始feature3数据: {feature3_path}")

    # 加载原始feature3数据
    with open(feature3_path, 'rb') as f:
        feature3_data = pickle.load(f)

    features_dict = feature3_data[0]  # 音频/视频特征
    metadata_dict = feature3_data[1]   # 元数据
    config_dict = feature3_data[2]     # 配置信息

    print(f"总样本数: {len(features_dict)}")

    # 按被试ID分组样本
    subject_samples = defaultdict(list)

    for sample_id in features_dict.keys():
        subject_id = extract_subject_id(sample_id)
        if subject_id:
            subject_samples[subject_id].append(sample_id)
        else:
            print(f"警告: 无法从 {sample_id} 提取被试ID")

    print(f"\n=== 被试分析 ===")
    print(f"总被试数: {len(subject_samples)}")

    # 显示每个被试的样本数统计
    sample_counts = [len(samples) for samples in subject_samples.values()]
    print(f"每个被试的样本数 - 最小值: {min(sample_counts)}, 最大值: {max(sample_counts)}, 平均值: {np.mean(sample_counts):.1f}")

    # 设置随机种子以确保可重现性
    np.random.seed(random_seed)

    # 获取所有被试ID并随机打乱
    all_subjects = list(subject_samples.keys())
    shuffled_subjects = np.random.permutation(all_subjects)

    # 根据被试划分训练集和验证集
    n_val_subjects = int(len(all_subjects) * val_ratio)
    n_train_subjects = len(all_subjects) - n_val_subjects

    val_subjects = set(shuffled_subjects[:n_val_subjects])
    train_subjects = set(shuffled_subjects[n_val_subjects:])

    print(f"\n=== 被试划分结果 ===")
    print(f"训练集被试: {len(train_subjects)} 个 ({len(train_subjects)/len(all_subjects)*100:.1f}%)")
    print(f"验证集被试: {len(val_subjects)} 个 ({len(val_subjects)/len(all_subjects)*100:.1f}%)")

    # 根据被试划分收集样本ID
    train_ids = []
    val_ids = []
    test_ids = []

    for subject_id, sample_ids in subject_samples.items():
        if subject_id in train_subjects:
            train_ids.extend(sample_ids)
        elif subject_id in val_subjects:
            val_ids.extend(sample_ids)
        # 注意：这里我们不再使用原始测试集，而是将所有数据重新划分为train/val
        # 如果需要保留原始测试集，可以取消下面的注释
        # else:
        #     test_ids.extend(sample_ids)

    print(f"\n=== 样本划分结果 ===")
    print(f"训练集: {len(train_ids)} 个样本")
    print(f"验证集: {len(val_ids)} 个样本")
    if test_ids:
        print(f"测试集: {len(test_ids)} 个样本")

    # 按数据分割组织数据
    split_data = {
        'train': defaultdict(list),
        'valid': defaultdict(list),  # 使用 'valid' 而不是 'val' 以匹配数据加载器
    }

    if test_ids:
        split_data['test'] = defaultdict(list)

    # 为每个分割创建数据结构
    for split_name in split_data:
        split_data[split_name] = {
            'audio': [],
            'vision': [],
            'text': [],  # 创建伪文本特征
            'text_bert': [],  # BERT特征占位符
            'raw_text': [],
            'id': [],
            'classification_labels': [],
            'regression_labels': [],
            'annotations': [],
            'audio_lengths': [],
            'vision_lengths': []
        }

    # 处理训练集
    print(f"\n处理训练集 ({len(train_ids)} 个样本)...")
    for sample_id in train_ids:
        process_sample(sample_id, features_dict, metadata_dict, split_data['train'])

    # 处理验证集
    print(f"处理验证集 ({len(val_ids)} 个样本)...")
    for sample_id in val_ids:
        process_sample(sample_id, features_dict, metadata_dict, split_data['valid'])

    # 处理测试集（如果有）
    if test_ids:
        print(f"处理测试集 ({len(test_ids)} 个样本)...")
        for sample_id in test_ids:
            process_sample(sample_id, features_dict, metadata_dict, split_data['test'])

    # 转换为numpy数组
    for split_name in split_data:
        if split_data[split_name]['id']:
            print(f"\n转换{split_name}集为numpy数组...")
            convert_to_numpy(split_data[split_name])

    # 验证被试不重叠
    print(f"\n=== 验证被试分离 ===")
    train_subjects_in_data = set()
    val_subjects_in_data = set()

    for sample_id in split_data['train']['id']:
        subject_id = extract_subject_id(sample_id)
        if subject_id:
            train_subjects_in_data.add(subject_id)

    for sample_id in split_data['valid']['id']:
        subject_id = extract_subject_id(sample_id)
        if subject_id:
            val_subjects_in_data.add(subject_id)

    overlap = train_subjects_in_data.intersection(val_subjects_in_data)
    if len(overlap) == 0:
        print("✓ 训练集和验证集之间无被试重叠")
    else:
        print(f"✗ 警告: 发现 {len(overlap)} 个被试在训练集和验证集中都出现")
        print(f"  重叠的被试: {overlap}")

    # 保存转换后的数据
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(dict(split_data), f)

    print(f"\n转换完成！数据已保存到: {output_path}")

    # 打印最终统计
    print(f"\n=== 最终数据统计 ===")
    for split_name in ['train', 'valid'] + (['test'] if test_ids else []):
        if len(split_data[split_name]['id']) > 0:
            n_samples = len(split_data[split_name]['id'])
            n_subjects = len(set(extract_subject_id(sid) for sid in split_data[split_name]['id'] if extract_subject_id(sid)))
            print(f"  {split_name}集: {n_samples} 个样本，来自 {n_subjects} 个被试")
            print(f"    audio形状: {split_data[split_name]['audio'].shape}")
            print(f"    vision形状: {split_data[split_name]['vision'].shape}")
            print(f"    标签形状: {split_data[split_name]['classification_labels'].shape}")

    return dict(split_data)

def process_sample(sample_id, features_dict, metadata_dict, split_container):
    """处理单个样本"""
    if sample_id not in metadata_dict:
        return

    metadata = metadata_dict[sample_id]
    audio_feat, vision_feat = features_dict[sample_id]

    # 添加音频和视频特征
    split_container['audio'].append(audio_feat.astype(np.float32))
    split_container['vision'].append(vision_feat.astype(np.float32))

    # 创建伪文本特征（与音频特征相同维度）
    text_feat = np.zeros_like(audio_feat).astype(np.float32)
    split_container['text'].append(text_feat)

    # 创建BERT特征占位符 (3, 50) 格式
    text_bert_feat = np.random.randn(3, 50).astype(np.float32)
    split_container['text_bert'].append(text_bert_feat)

    # 添加元数据
    split_container['raw_text'].append(f"sample_{sample_id}")
    split_container['id'].append(sample_id)
    split_container['annotations'].append(f"Sample {sample_id}")

    # 转换情感标签
    emotion_label = int(metadata.get('emotion_label', 0))
    split_container['classification_labels'].append(emotion_label)
    split_container['regression_labels'].append(float(emotion_label))

    # 添加序列长度（假设固定长度）
    split_container['audio_lengths'].append(audio_feat.shape[0])
    split_container['vision_lengths'].append(vision_feat.shape[0])

def convert_to_numpy(split_data):
    """将列表转换为numpy数组"""
    # 转换为numpy数组
    split_data['audio'] = np.array(split_data['audio'])
    split_data['vision'] = np.array(split_data['vision'])
    split_data['text'] = np.array(split_data['text'])
    split_data['text_bert'] = np.array(split_data['text_bert'])
    split_data['raw_text'] = np.array(split_data['raw_text'])
    split_data['classification_labels'] = np.array(split_data['classification_labels'])
    split_data['regression_labels'] = np.array(split_data['regression_labels'])
    split_data['audio_lengths'] = np.array(split_data['audio_lengths'])
    split_data['vision_lengths'] = np.array(split_data['vision_lengths'])

if __name__ == "__main__":
    # 使用示例
    feature3_path = "dataset/features3.pkl"
    output_path = "dataset/MESER/Processed/aligned_50_redistributed.pkl"

    redistributed_data = redistribute_feature3_by_subjects(feature3_path, output_path)