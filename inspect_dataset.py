#!/usr/bin/env python3
"""
Dataset inspection script to check train/val/test splits
"""
import pickle
import numpy as np
import os

def inspect_dataset_splits(pkl_path):
    """Inspect the dataset splits in the pickle file"""
    print(f"Inspecting dataset: {pkl_path}")
    print("=" * 60)

    if not os.path.exists(pkl_path):
        print(f"ERROR: File {pkl_path} does not exist!")
        return

    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)

        print(f"Dataset keys: {list(data.keys())}")
        print("\nDataset split analysis:")
        print("-" * 40)

        for split in ['train', 'val', 'valid', 'test']:
            if split in data:
                split_data = data[split]
                print(f"\n{split.upper()} SET:")
                print(f"  Samples: {len(split_data.get('regression_labels', []))}")

                # Check labels
                if 'regression_labels' in split_data:
                    labels = split_data['regression_labels']
                    print(f"  Regression labels - Min: {np.min(labels):.3f}, Max: {np.max(labels):.3f}")
                    print(f"  Regression labels - Mean: {np.mean(labels):.3f}, Std: {np.std(labels):.3f}")

                if 'classification_labels' in split_data:
                    cl_labels = split_data['classification_labels']
                    unique, counts = np.unique(cl_labels, return_counts=True)
                    print(f"  Classification labels distribution:")
                    for u, c in zip(unique, counts):
                        print(f"    Class {u}: {c} samples ({c/len(cl_labels)*100:.1f}%)")

                # Check feature dimensions
                for feat_name in ['text', 'audio', 'vision']:
                    if feat_name in split_data:
                        feat_shape = split_data[feat_name].shape
                        print(f"  {feat_name} feature shape: {feat_shape}")

                # Check IDs
                if 'id' in split_data:
                    ids = split_data['id']
                    print(f"  ID samples: {ids[:5]}...")  # Show first 5 IDs

        # Check for potential issues
        print("\n" + "="*60)
        print("POTENTIAL ISSUES ANALYSIS:")
        print("="*60)

        # Check if val and test have similar distributions
        if 'val' in data and 'test' in data:
            val_labels = data['val'].get('regression_labels', [])
            test_labels = data['test'].get('regression_labels', [])

            if len(val_labels) > 0 and len(test_labels) > 0:
                val_mean, val_std = np.mean(val_labels), np.std(val_labels)
                test_mean, test_std = np.mean(test_labels), np.std(test_labels)

                print(f"\nDistribution comparison:")
                print(f"  Val  - Mean: {val_mean:.3f}, Std: {val_std:.3f}")
                print(f"  Test - Mean: {test_mean:.3f}, Std: {test_std:.3f}")

                mean_diff = abs(val_mean - test_mean)
                std_diff = abs(val_std - test_std)

                print(f"\nDistribution differences:")
                print(f"  Mean difference: {mean_diff:.3f}")
                print(f"  Std difference: {std_diff:.3f}")

                if mean_diff > 0.5:
                    print(f"  WARNING: Large mean difference between val and test sets!")
                if std_diff > 0.3:
                    print(f"  WARNING: Large std difference between val and test sets!")

        # Check for ID overlap
        if 'train' in data and 'val' in data and 'test' in data:
            train_ids = set(data['train'].get('id', []))
            val_ids = set(data['val'].get('id', []))
            test_ids = set(data['test'].get('id', []))

            val_test_overlap = val_ids.intersection(test_ids)
            train_val_overlap = train_ids.intersection(val_ids)
            train_test_overlap = train_ids.intersection(test_ids)

            print(f"\nID overlap analysis:")
            print(f"  Train-Val overlap: {len(train_val_overlap)} IDs")
            print(f"  Train-Test overlap: {len(train_test_overlap)} IDs")
            print(f"  Val-Test overlap: {len(val_test_overlap)} IDs")

            if len(val_test_overlap) > 0:
                print(f"  ERROR: Val and Test sets have overlapping IDs!")
                print(f"     Overlapping IDs: {list(val_test_overlap)[:10]}...")

            if len(train_val_overlap) > 0 or len(train_test_overlap) > 0:
                print(f"  ERROR: Train set overlaps with validation/test sets!")

    except Exception as e:
        print(f"Error loading dataset: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # Check the MESER dataset (multi-semer)
    dataset_path = "dataset/MESER/Processed/aligned_50.pkl"

    if os.path.exists(dataset_path):
        inspect_dataset_splits(dataset_path)
    else:
        print(f"Dataset file not found: {dataset_path}")
        print("Checking for alternative paths...")

        # Try alternative paths
        alt_paths = [
            "MESER/Processed/aligned_50.pkl",
            "../dataset/MESER/Processed/aligned_50.pkl",
            "./dataset/MESER/Processed/aligned_50.pkl"
        ]

        for path in alt_paths:
            if os.path.exists(path):
                print(f"Found dataset at: {path}")
                inspect_dataset_splits(path)
                break
        else:
            print("Dataset file not found in any expected location.")
            print("Please check the dataset path configuration.")