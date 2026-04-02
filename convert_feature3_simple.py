import pickle
import numpy as np
import os
from collections import defaultdict

def convert_feature3_to_dmd_simple(feature3_path, output_path):
    """
    将现有的feature3.pkl转换为DMD训练格式
    这是一个简化的转换器，直接处理feature3的字典格式
    """
    print(f"加载feature3数据: {feature3_path}")

    # 加载原始feature3数据
    with open(feature3_path, 'rb') as f:
        feature3_data = pickle.load(f)

    features_dict = feature3_data[0]  # 音频/视频特征
    metadata_dict = feature3_data[1]   # 元数据
    config_dict = feature3_data[2]     # 配置信息

    print(f"总样本数: {len(features_dict)}")
    print(f"音频特征维度: {config_dict.get('audio_feat_dim', 'unknown')}")
    print(f"视频特征维度: {config_dict.get('visual_feat_dim', 'unknown')}")

    # 按数据分割组织数据
    split_data = defaultdict(lambda: {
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
    })

    # 统计分割分布
    split_stats = defaultdict(int)

    # 遍历所有样本
    for sample_id in features_dict.keys():
        if sample_id not in metadata_dict:
            continue

        metadata = metadata_dict[sample_id]
        audio_feat, vision_feat = features_dict[sample_id]

        # 获取数据分割信息
        split = metadata.get('split', 'train')
        split_stats[split] += 1

        # 添加音频和视频特征
        split_data[split]['audio'].append(audio_feat.astype(np.float32))
        split_data[split]['vision'].append(vision_feat.astype(np.float32))

        # 创建伪文本特征（与音频特征相同维度）
        # 这里使用零向量作为占位符
        text_feat = np.zeros_like(audio_feat).astype(np.float32)
        split_data[split]['text'].append(text_feat)

        # 创建BERT特征占位符 (3, 50) 格式
        text_bert_feat = np.random.randn(3, 50).astype(np.float32)
        split_data[split]['text_bert'].append(text_bert_feat)

        # 添加元数据
        split_data[split]['raw_text'].append(f"sample_{sample_id}")
        split_data[split]['id'].append(sample_id)
        split_data[split]['annotations'].append(f"Sample {sample_id}")

        # 转换情感标签
        emotion_label = int(metadata.get('emotion_label', 0))
        split_data[split]['classification_labels'].append(emotion_label)
        split_data[split]['regression_labels'].append(float(emotion_label))

        # 添加序列长度（假设固定长度）
        split_data[split]['audio_lengths'].append(audio_feat.shape[0])
        split_data[split]['vision_lengths'].append(vision_feat.shape[0])

    print(f"数据分割统计: {dict(split_stats)}")

    # 转换为numpy数组
    for split in split_data:
        if split_data[split]['audio']:  # 确保有数据
            print(f"处理{split}集...")

            # 转换为numpy数组
            split_data[split]['audio'] = np.array(split_data[split]['audio'])
            split_data[split]['vision'] = np.array(split_data[split]['vision'])
            split_data[split]['text'] = np.array(split_data[split]['text'])
            split_data[split]['text_bert'] = np.array(split_data[split]['text_bert'])
            split_data[split]['raw_text'] = np.array(split_data[split]['raw_text'])
            split_data[split]['classification_labels'] = np.array(split_data[split]['classification_labels'])
            split_data[split]['regression_labels'] = np.array(split_data[split]['regression_labels'])

            print(f"  {split}集形状:")
            print(f"    audio: {split_data[split]['audio'].shape}")
            print(f"    vision: {split_data[split]['vision'].shape}")
            print(f"    text: {split_data[split]['text'].shape}")
            print(f"    text_bert: {split_data[split]['text_bert'].shape}")
            print(f"    labels: {split_data[split]['classification_labels'].shape}")

    # 确保所有分割都存在
    # 只从训练集划分验证集，不处理测试集
    if 'valid' not in split_data or len(split_data['valid']['id']) == 0:
        if 'train' in split_data and len(split_data['train']['id']) > 10:
            print(f"警告: valid集为空，从训练集分割验证集")
            # 从训练集分割20%作为验证集
            train_data = split_data['train']
            n_samples = len(train_data['id'])
            n_valid = max(1, n_samples // 5)  # 至少1个样本

            print(f"  从训练集分割{n_valid}个样本作为验证集")

            # 生成随机打乱的索引
            indices = np.random.permutation(n_samples)
            valid_indices = indices[:n_valid]
            train_indices = indices[n_valid:]

            valid_data = {}
            for key in train_data:
                if key in ['audio', 'vision', 'text', 'text_bert', 'classification_labels', 'regression_labels']:
                    # numpy数组类型，使用数组索引
                    valid_data[key] = train_data[key][valid_indices]
                    split_data['train'][key] = train_data[key][train_indices]
                elif key in ['audio_lengths', 'vision_lengths']:
                    # 列表类型但内容是数字，转换为numpy数组再索引
                    lengths_array = np.array(train_data[key])
                    valid_data[key] = lengths_array[valid_indices].tolist()
                    split_data['train'][key] = lengths_array[train_indices].tolist()
                elif key in ['raw_text', 'id', 'annotations']:
                    # 对于列表类型的数据，也需要按索引重新组织
                    valid_data[key] = [train_data[key][i] for i in valid_indices]
                    split_data['train'][key] = [train_data[key][i] for i in train_indices]

            split_data['valid'] = valid_data

    # 保存转换后的数据
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(dict(split_data), f)

    print(f"\n转换完成！数据已保存到: {output_path}")

    # 打印最终统计
    print(f"\n最终数据统计:")
    for split in ['train', 'valid', 'test']:
        if split in split_data and len(split_data[split]['id']) > 0:
            print(f"  {split}集: {len(split_data[split]['id'])} 个样本")

    return dict(split_data)

if __name__ == "__main__":
    # 使用示例
    feature3_path = "dataset/features3.pkl"
    output_path = "dataset/MESER/Processed/aligned_50.pkl"

    converted_data = convert_feature3_to_dmd_simple(feature3_path, output_path)