#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查feature3.pkl文件结构的脚本
"""

import pickle
import numpy as np
from collections import defaultdict

def inspect_feature3_structure(feature3_path):
    """检查feature3.pkl文件结构"""
    print(f"开始检查文件: {feature3_path}")

    try:
        with open(feature3_path, 'rb') as f:
            data = pickle.load(f)

        print(f"\n=== 文件结构分析 ===")
        print(f"顶层数据类型: {type(data)}")

        if isinstance(data, tuple):
            print(f"元组长度: {len(data)}")

            # 分析第一个元素（特征数据）
            features_dict = data[0]
            print(f"\n特征字典 (data[0]):")
            print(f"  类型: {type(features_dict)}")
            print(f"  样本数量: {len(features_dict)}")

            if len(features_dict) > 0:
                sample_ids = list(features_dict.keys())[:5]
                print(f"  示例样本ID: {sample_ids}")

                # 检查第一个样本的结构
                first_id = sample_ids[0]
                first_sample = features_dict[first_id]
                print(f"\n  样本 '{first_id}' 结构:")
                print(f"    类型: {type(first_sample)}")
                if isinstance(first_sample, tuple):
                    print(f"    元组长度: {len(first_sample)}")
                    for i, feat in enumerate(first_sample):
                        print(f"    特征{i} 类型: {type(feat)}, 形状: {feat.shape if hasattr(feat, 'shape') else 'N/A'}")

            # 分析第二个元素（元数据）
            if len(data) > 1:
                metadata_dict = data[1]
                print(f"\n元数据字典 (data[1]):")
                print(f"  类型: {type(metadata_dict)}")
                print(f"  样本数量: {len(metadata_dict)}")

                if len(metadata_dict) > 0:
                    sample_ids = list(metadata_dict.keys())[:3]
                    print(f"  示例样本ID: {sample_ids}")

                    # 检查元数据结构
                    first_id = sample_ids[0]
                    first_meta = metadata_dict[first_id]
                    print(f"\n  样本 '{first_id}' 元数据:")
                    for key, value in first_meta.items():
                        print(f"    {key}: {value} (类型: {type(value)})")

            # 分析第三个元素（配置信息）
            if len(data) > 2:
                config_dict = data[2]
                print(f"\n配置信息 (data[2]):")
                print(f"  类型: {type(config_dict)}")
                for key, value in config_dict.items():
                    print(f"  {key}: {value}")

        elif isinstance(data, dict):
            print(f"字典键: {list(data.keys())[:10]}")
            print(f"总键数量: {len(data)}")

        print(f"\n=== 分割信息分析 ===")
        if isinstance(data, tuple) and len(data) > 1:
            metadata_dict = data[1]
            split_stats = defaultdict(int)

            for sample_id, metadata in metadata_dict.items():
                split = metadata.get('split', 'unknown')
                split_stats[split] += 1

            print(f"数据分割统计:")
            for split, count in split_stats.items():
                print(f"  {split}: {count} 个样本")

        return data

    except Exception as e:
        print(f"读取文件时出错: {e}")
        return None

if __name__ == "__main__":
    feature3_path = "dataset/features3.pkl"
    inspect_feature3_structure(feature3_path)