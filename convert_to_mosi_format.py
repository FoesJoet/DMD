import os
import pickle
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
import librosa
from PIL import Image
from tqdm import tqdm
import torchaudio
from transformers import Wav2Vec2Model, Wav2Vec2Processor
import warnings
warnings.filterwarnings('ignore')

class MOSIFormatConverter:
    def __init__(self, data_root="C:/Users/Foes/Desktop/LT/multi-semsr"):
        self.data_root = data_root

        # 标签映射：01->1(中性), 02->2(兴奋), 03->0(负面)
        self.label_map = {
            "01": 1,  # 中性
            "02": 2,  # 兴奋
            "03": 0  # 负面
        }

        # MOSI格式参数
        self.seq_length = 50
        self.text_dim = 768
        self.audio_dim = 5
        self.visual_dim = 20

        # 图像预处理 - 使用ImageNet标准化参数
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),  # ResNet需要224x224输入
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # 加载预训练的ResNet模型用于特征提取
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.cnn_model = self._load_pretrained_cnn()

        # 音频预处理
        self.audio_transform = transforms.Compose([
            transforms.Lambda(lambda x: x / (torch.max(torch.abs(x)) + 1e-8)),  # 标准化
        ])

        # 加载Wav2Vec2模型和处理器
        self.wav2vec_model, self.wav2vec_processor = self._load_wav2vec()

    def _load_pretrained_cnn(self):
        """加载在ImageNet上预训练的ResNet模型"""
        try:
            # 加载预训练的ResNet18模型
            model = models.resnet18(pretrained=True)
            # 移除最后的全连接层，只保留特征提取部分
            model = nn.Sequential(*list(model.children())[:-1])
            model = model.to(self.device)
            model.eval()
            return model
        except Exception as e:
            print(f"加载预训练CNN模型失败: {e}")
            return None

    def _load_wav2vec(self):
        """加载预训练的Wav2Vec2模型"""
        try:
            from transformers import Wav2Vec2Processor, Wav2Vec2Model
            processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
            model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")
            model = model.to(self.device)
            model.eval()
            return model, processor
        except Exception as e:
            print(f"加载Wav2Vec2模型失败: {e}")
            return None, None

    def extract_audio_features(self, audio_path):
        """直接使用Wav2Vec2提取音频特征，返回(50, 5)数组，匹配MOSI格式"""
        try:
            # 加载音频
            waveform, sample_rate = torchaudio.load(audio_path)

            # 转换为单声道
            if waveform.size(0) > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)

            # 重采样到16kHz (Wav2Vec2需要的采样率)
            if sample_rate != 16000:
                resampler = torchaudio.transforms.Resample(sample_rate, 16000)
                waveform = resampler(waveform)

            # 转换为numpy并标准化
            waveform = waveform.squeeze().numpy()
            waveform = (waveform - waveform.mean()) / (waveform.std() + 1e-8)

            # 使用Wav2Vec2提取特征
            if self.wav2vec_model is not None and self.wav2vec_processor is not None:
                # 使用Wav2Vec2处理器
                inputs = self.wav2vec_processor(
                    waveform,
                    sampling_rate=16000,
                    return_tensors="pt",
                    padding=True
                )
                inputs = inputs.input_values.to(self.device)

                # 获取Wav2Vec2特征
                with torch.no_grad():
                    outputs = self.wav2vec_model(inputs)
                    # outputs.last_hidden_state shape: (batch_size, sequence_length, hidden_size)
                    wav2vec_features = outputs.last_hidden_state.squeeze(0)  # (sequence_length, 768)

                # 将Wav2Vec2特征转换为MOSI格式 (50, 5)
                sequence_length = wav2vec_features.shape[0]

                # 如果序列太长，降采样到50
                if sequence_length > self.seq_length:
                    indices = np.linspace(0, sequence_length - 1, self.seq_length, dtype=int)
                    selected_features = wav2vec_features[indices].cpu().numpy()  # (50, 768)
                else:
                    # 如果序列太短，零填充
                    padded_features = torch.zeros(self.seq_length, wav2vec_features.shape[1])
                    padded_features[:sequence_length] = wav2vec_features
                    selected_features = padded_features.cpu().numpy()  # (50, 768)

                # 将768维特征降维到5维 (匹配MOSI的audio_dim=5)
                # 使用简单的线性投影
                features_5d = []
                for i in range(self.seq_length):
                    # 将768维分成5组，每组取平均
                    feature_vector = selected_features[i]
                    chunk_size = len(feature_vector) // 5
                    reduced_features = []
                    for j in range(5):
                        start_idx = j * chunk_size
                        end_idx = start_idx + chunk_size if j < 4 else len(feature_vector)
                        chunk_mean = np.mean(feature_vector[start_idx:end_idx])
                        reduced_features.append(chunk_mean)
                    features_5d.append(reduced_features)

                return np.array(features_5d, dtype=np.float32)  # (50, 5)

            else:
                # 如果Wav2Vec2加载失败，使用备用方法
                return self._fallback_audio_features(waveform)

        except Exception as e:
            print(f"Wav2Vec2音频处理错误 {audio_path}: {e}")
            return self._fallback_audio_features(waveform) if 'waveform' in locals() else np.zeros((self.seq_length, self.audio_dim), dtype=np.float32)

    def _fallback_audio_features(self, waveform):
        """备用音频特征提取方法"""
        try:
            features = []
            segment_size = len(waveform) // self.seq_length

            for i in range(self.seq_length):
                start_idx = i * segment_size
                end_idx = start_idx + segment_size if i < self.seq_length - 1 else len(waveform)
                segment = waveform[start_idx:end_idx]

                if len(segment) > 10:
                    # 计算梅尔频谱
                    mel_spec = librosa.feature.melspectrogram(
                        y=segment, sr=16000, n_mels=32, n_fft=min(1024, len(segment))
                    )
                    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

                    # 提取5个特征
                    segment_features = [
                        np.mean(mel_spec_db),   # 梅尔频谱均值
                        np.std(mel_spec_db),    # 梅尔频谱标准差
                        np.max(mel_spec_db),    # 梅尔频谱最大值
                        len(segment) / 16000,   # 时间长度
                        np.sum(mel_spec_db > np.mean(mel_spec_db)) / mel_spec_db.size  # 能量活跃度
                    ]
                else:
                    segment_features = [0.0, 0.0, 0.0, 0.0, 0.0]

                features.append(segment_features)

            return np.array(features, dtype=np.float32)  # (50, 5)

        except Exception as e:
            print(f"备用音频特征提取错误: {e}")
            return np.zeros((self.seq_length, self.audio_dim), dtype=np.float32)

    def extract_visual_features_from_folder(self, folder_path):
        """从图像文件夹提取视觉特征，返回(50, 20)数组，匹配MOSI格式"""
        try:
            # 获取文件夹中的所有jpg文件
            image_files = [f for f in os.listdir(folder_path) if f.lower().endswith('.jpg')]
            image_files.sort()  # 确保顺序一致

            if len(image_files) == 0:
                print(f"图像文件夹为空: {folder_path}")
                return np.zeros((self.seq_length, self.visual_dim), dtype=np.float32)

            # 处理所有图像并聚合特征
            all_image_features = []

            for img_file in image_files[:10]:  # 限制处理前10张图像以避免内存问题
                img_path = os.path.join(folder_path, img_file)
                try:
                    single_image_features = self.extract_visual_features(img_path)
                    if single_image_features is not None:
                        all_image_features.append(single_image_features)
                except Exception as e:
                    print(f"处理图像 {img_file} 时出错: {e}")
                    continue

            if len(all_image_features) == 0:
                return np.zeros((self.seq_length, self.visual_dim), dtype=np.float32)

            # 聚合所有图像特征
            # 将所有图像的特征在时间维度上拼接，然后采样到50个时间步
            concatenated_features = np.concatenate(all_image_features, axis=0)  # (N*50, 20)

            # 如果特征太多，降采样到50个时间步
            if concatenated_features.shape[0] > self.seq_length:
                indices = np.linspace(0, concatenated_features.shape[0] - 1, self.seq_length, dtype=int)
                final_features = concatenated_features[indices]
            else:
                # 如果特征太少，零填充
                padded_features = np.zeros((self.seq_length, self.visual_dim), dtype=np.float32)
                padded_features[:concatenated_features.shape[0]] = concatenated_features
                final_features = padded_features

            return final_features  # (50, 20)

        except Exception as e:
            print(f"图像文件夹处理错误 {folder_path}: {e}")
            return np.zeros((self.seq_length, self.visual_dim), dtype=np.float32)

    def extract_visual_features(self, image_path):
        """使用预训练的ResNet提取单个图像的视觉特征，返回(50, 20)数组"""
        try:
            # 加载并预处理图像
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image)  # (3, 224, 224)
            image_tensor = image_tensor.unsqueeze(0).to(self.device)  # (1, 3, 224, 224)

            # 使用预训练的ResNet提取特征
            with torch.no_grad():
                if self.cnn_model is not None:
                    # 获取ResNet特征 (1, 512, 1, 1)
                    cnn_features = self.cnn_model(image_tensor)
                    cnn_features = cnn_features.squeeze()  # (512,)

                    # 将512维特征降维到20维
                    feature_20d = cnn_features[:20].cpu().numpy()  # 取前20维作为简化

                    # 为匹配MOSI格式，我们需要(50, 20)的特征
                    features = []
                    for i in range(self.seq_length):
                        # 为每个时间步添加微小变化，模拟时间序列
                        time_variation = np.random.normal(0, 0.01, 20) * (i / self.seq_length)
                        time_step_features = feature_20d + time_variation
                        features.append(time_step_features)

                    return np.array(features, dtype=np.float32)  # (50, 20)
                else:
                    # 如果CNN模型加载失败，使用备用特征提取
                    return self._fallback_visual_features(image)

        except Exception as e:
            print(f"CNN特征提取错误 {image_path}: {e}")
            return self._fallback_visual_features(Image.open(image_path).convert('RGB'))

    def _fallback_visual_features(self, image):
        """备用视觉特征提取方法"""
        try:
            # 使用简化的图像统计特征
            image_resized = image.resize((112, 112))
            image_array = np.array(image_resized) / 255.0  # 归一化

            features = []
            for i in range(self.seq_length):
                # 提取20个视觉特征
                r_channel = image_array[:, :, 0].flatten()
                g_channel = image_array[:, :, 1].flatten()
                b_channel = image_array[:, :, 2].flatten()

                visual_features = [
                    np.mean(r_channel), np.std(r_channel),
                    np.mean(g_channel), np.std(g_channel),
                    np.mean(b_channel), np.std(b_channel),
                    np.max(r_channel), np.min(r_channel),
                    np.max(g_channel), np.min(g_channel),
                    np.max(b_channel), np.min(b_channel),
                    np.mean(image_array), np.std(image_array),
                    np.var(r_channel), np.var(g_channel), np.var(b_channel),
                    np.median(image_array), np.percentile(image_array, 75),
                    np.percentile(image_array, 25)
                ]
                features.append(visual_features)

            return np.array(features, dtype=np.float32)  # (50, 20)

        except Exception as e:
            print(f"备用特征提取错误: {e}")
            return np.zeros((self.seq_length, self.visual_dim), dtype=np.float32)

    def get_label_from_filename(self, filename):
        """从文件名提取标签"""
        parts = filename.split('-')
        if len(parts) >= 1:
            label_code = parts[0]
            return self.label_map.get(label_code, 0)
        return 0


    def get_sample_info_by_split(self, split_name):
        """获取指定划分的样本基本信息"""
        audio_dir = os.path.join(self.data_root, "audio", split_name)
        if not os.path.exists(audio_dir):
            print(f"音频目录不存在: {audio_dir}")
            return []

        samples = []
        audio_files = [f for f in os.listdir(audio_dir) if f.endswith('.wav')]

        for audio_file in audio_files:
            base_name = os.path.splitext(audio_file)[0]
            label = self.get_label_from_filename(audio_file)
            samples.append({
                'split': split_name,
                'id': base_name,
                'label': label,
                'audio_path': os.path.join(audio_dir, audio_file)
            })

        print(f"从{split_name}集收集到 {len(samples)} 个样本")
        return samples

    def split_train_val_from_train(self, train_samples, val_ratio=0.2):
        """从训练集中划分验证集，保持测试集不变"""
        print(f"从训练集({len(train_samples)}个样本)中划分验证集...")

        # 按标签分组进行分层抽样
        samples_by_label = {}
        for sample in train_samples:
            label = sample['label']
            if label not in samples_by_label:
                samples_by_label[label] = []
            samples_by_label[label].append(sample)

        actual_train_samples = []
        val_samples = []

        # 对每个标签进行分层抽样
        for label, samples in samples_by_label.items():
            np.random.shuffle(samples)
            n_total = len(samples)
            n_val = int(n_total * val_ratio)

            # 划分验证集和实际训练集
            val_samples.extend(samples[:n_val])
            actual_train_samples.extend(samples[n_val:])

        print(f"训练集划分完成:")
        print(f"  实际训练集: {len(actual_train_samples)} 个样本")
        print(f"  验证集: {len(val_samples)} 个样本")

        return actual_train_samples, val_samples

    def process_samples_with_features(self, sample_info_list):
        """对划分好的样本进行特征提取"""
        samples = []

        for sample_info in tqdm(sample_info_list, desc=f"处理 {len(sample_info_list)} 个样本"):
            base_name = sample_info['id']
            audio_path = sample_info['audio_path']
            label = sample_info['label']

            # 构建对应的图像文件夹路径
            split_name = sample_info['split']
            visual_base_dir = os.path.join(self.data_root, "visual", f"{split_name}_imgs", "Image-20-FPS")
            visual_folder = os.path.join(visual_base_dir, base_name)

            # 检查图像文件夹是否存在
            if not os.path.exists(visual_folder):
                print(f"图像文件夹不存在: {visual_folder}")
                continue

            # 提取音频特征
            audio_features = self.extract_audio_features(audio_path)

            # 提取视觉特征（处理多个图像）
            visual_features = self.extract_visual_features_from_folder(visual_folder)

            # 生成随机文本特征，完全匹配MOSI格式
            text_features = np.random.randn(self.seq_length, self.text_dim).astype(np.float32)
            text_bert_features = np.random.randn(3, self.seq_length).astype(np.float32)

            samples.append({
                'id': base_name,
                'audio': audio_features,      # (50, 5)
                'vision': visual_features,    # (50, 20)
                'text': text_features,        # (50, 768)
                'text_bert': text_bert_features,  # (3, 50)
                'label': label,
                'raw_text': f"Sample {base_name}"
            })

        return samples

    def convert_to_mosi_format(self):
        """转换数据集为MOSI格式 - 从训练集划分验证集，保持测试集不变"""
        print("开始转换为MOSI格式（从训练集划分验证集）...")

        # 1. 分别获取训练集和测试集的样本信息
        train_info = self.get_sample_info_by_split('train')
        test_info = self.get_sample_info_by_split('test')

        if not train_info:
            print("训练集为空!")
            return None

        if not test_info:
            print("测试集为空!")
            return None

        # 2. 从训练集中划分验证集
        actual_train_info, val_info = self.split_train_val_from_train(train_info)

        # 3. 对每个划分分别进行特征提取
        print("\n提取训练集特征...")
        train_samples = self.process_samples_with_features(actual_train_info)

        print("\n提取验证集特征...")
        val_samples = self.process_samples_with_features(val_info)

        print("\n提取测试集特征...")
        test_samples = self.process_samples_with_features(test_info)

        print(f"\n特征提取完成:")
        print(f"  训练集: {len(train_samples)} 个样本")
        print(f"  验证集: {len(val_samples)} 个样本")
        print(f"  测试集: {len(test_samples)} 个样本")

        # 4. 构建完全匹配MOSI aligned_50.pkl格式的数据结构
        mosi_format_data = {
            'train': self._organize_to_mosi_format(train_samples),
            'valid': self._organize_to_mosi_format(val_samples),
            'test': self._organize_to_mosi_format(test_samples)
        }

        return mosi_format_data

    def _organize_to_mosi_format(self, samples):
        """将样本组织成MOSI aligned_50.pkl格式"""
        if not samples:
            return {}

        n_samples = len(samples)

        # 完全匹配MOSI aligned_50.pkl的结构
        organized_data = {
            'raw_text': np.array([sample['raw_text'] for sample in samples]),
            'audio': np.array([sample['audio'] for sample in samples]),      # (N, 50, 5)
            'vision': np.array([sample['vision'] for sample in samples]),    # (N, 50, 20)
            'id': [sample['id'] for sample in samples],
            'text': np.array([sample['text'] for sample in samples]),        # (N, 50, 768)
            'text_bert': np.array([sample['text_bert'] for sample in samples]),  # (N, 3, 50)
            'annotations': [f"Custom sample {i}" for i in range(n_samples)],
            'classification_labels': np.array([sample['label'] for sample in samples]),
            'regression_labels': np.array([float(sample['label']) for sample in samples])
        }

        return organized_data

    def save_mosi_dataset(self, dataset, output_path="dataset/custom_mosi_format.pkl"):
        """保存为MOSI格式的数据集"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, 'wb') as f:
            pickle.dump(dataset, f)

        print(f"\n数据集已保存到: {output_path}")

        # 验证保存的数据格式
        print("\n数据格式验证:")
        for split_name, split_data in dataset.items():
            if split_data:
                print(f"\n{split_name}集:")
                print(f"  样本数: {len(split_data['id'])}")
                print(f"  raw_text: {split_data['raw_text'].shape}")
                print(f"  audio: {split_data['audio'].shape}")
                print(f"  vision: {split_data['vision'].shape}")
                print(f"  text: {split_data['text'].shape}")
                print(f"  text_bert: {split_data['text_bert'].shape}")
                print(f"  classification_labels: {split_data['classification_labels'].shape}")
                print(f"  regression_labels: {split_data['regression_labels'].shape}")

if __name__ == "__main__":
    # 创建转换器
    converter = MOSIFormatConverter()

    # 转换数据集
    mosi_dataset = converter.convert_to_mosi_format()

    if mosi_dataset:
        # 保存数据集
        converter.save_mosi_dataset(mosi_dataset, "dataset/custom_mosi_format.pkl")
        print("\n转换完成！数据集格式完全匹配MOSI aligned_50.pkl")
    else:
        print("转换失败！")