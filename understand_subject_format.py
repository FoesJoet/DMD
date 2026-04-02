#!/usr/bin/env python3
"""Understand the subject format based on user's explanation"""
import pickle
from collections import defaultdict

def analyze_id_patterns():
    with open('dataset/features3.pkl', 'rb') as f:
        data = pickle.load(f)

    metadata_dict = data[1]
    ids = list(metadata_dict.keys())[:50]

    print("=== ID格式分析 ===")
    print("根据用户说明：前两位是情绪，中间两位是被试")
    print("格式：EE-S-SXX (EE=情绪, S=被试, XX=其他)")
    print()

    emotion_subjects = defaultdict(set)
    subject_emotions = defaultdict(set)

    for sample_id in ids:
        parts = str(sample_id).split('-')
        if len(parts) >= 2:
            emotion = parts[0]  # 前两位：情绪
            subject = parts[1]  # 中间：被试

            emotion_subjects[emotion].add(subject)
            subject_emotions[subject].add(emotion)

            print(f"ID: {sample_id}")
            print(f"  情绪: {emotion}, 被试: {subject}")

    print(f"\n=== 统计 ===")
    print(f"情绪类别: {list(emotion_subjects.keys())}")
    for emotion, subjects in emotion_subjects.items():
        print(f"  情绪 {emotion}: {len(subjects)} 个被试")

    # 检查是否有被试出现在多个情绪中
    cross_emotion_subjects = []
    for subject, emotions in subject_emotions.items():
        if len(emotions) > 1:
            cross_emotion_subjects.append((subject, emotions))

    if cross_emotion_subjects:
        print(f"\n发现 {len(cross_emotion_subjects)} 个被试出现在多个情绪中:")
        for subject, emotions in cross_emotion_subjects[:5]:
            print(f"  被试 {subject}: 情绪 {emotions}")

if __name__ == "__main__":
    analyze_id_patterns()