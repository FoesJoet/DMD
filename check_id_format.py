#!/usr/bin/env python3
"""Check the ID format in feature3.pkl"""
import pickle

def check_id_format():
    with open('dataset/features3.pkl', 'rb') as f:
        data = pickle.load(f)

    metadata_dict = data[1]
    ids = list(metadata_dict.keys())[:20]

    print("Sample IDs from feature3.pkl:")
    for i, id_ in enumerate(ids):
        print(f"{i+1:2d}. {id_}")
        # Try different splitting methods
        if '-' in str(id_):
            parts = str(id_).split('-')
            print(f"    Split by '-': {parts}")
        if '_' in str(id_):
            parts = str(id_).split('_')
            print(f"    Split by '_': {parts}")
        print()

if __name__ == "__main__":
    check_id_format()