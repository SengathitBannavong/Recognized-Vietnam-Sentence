#!/usr/bin/env python3
"""
Scan LMDB datasets under a root (default: data_lmdb/) and report:
 - total samples per DB
 - maximum label length (chars) and sample index
 - maximum image width/height and sample index

Writes JSON summary and prints a short report.

Usage:
  cd deep-text-recognition-benchmark
  python check_lmdb_max.py --root data_lmdb --out log_database/lmdb_summary.json
"""
import os
import sys
import lmdb
import json
import argparse
from PIL import Image
from io import BytesIO


def inspect_lmdb(path):
    summary = {
        'path': path,
        'num_samples': 0,
        'max_label_len': 0,
        'max_label_idx': None,
        'max_image_w': 0,
        'max_image_w_idx': None,
        'max_image_h': 0,
        'max_image_h_idx': None,
    }

    env = lmdb.open(path, readonly=True, lock=False, readahead=False)
    with env.begin(write=False) as txn:
        num_s = txn.get(b'num-samples')
        if not num_s:
            # fallback: iterate keys to count labels
            cur = txn.cursor()
            count = 0
            for k, v in cur:
                if k.startswith(b'label-'):
                    count += 1
            n = count
        else:
            n = int(num_s.decode())

        summary['num_samples'] = n

        for i in range(1, n + 1):
            label_key = ('label-%09d' % i).encode()
            image_key = ('image-%09d' % i).encode()
            label = txn.get(label_key)
            if label:
                try:
                    text = label.decode('utf8')
                except Exception:
                    try:
                        text = label.decode('latin1')
                    except Exception:
                        text = ''
                L = len(text)
                if L > summary['max_label_len']:
                    summary['max_label_len'] = L
                    summary['max_label_idx'] = i

            img = txn.get(image_key)
            if img:
                try:
                    im = Image.open(BytesIO(img))
                    w, h = im.size
                    if w > summary['max_image_w']:
                        summary['max_image_w'] = w
                        summary['max_image_w_idx'] = i
                    if h > summary['max_image_h']:
                        summary['max_image_h'] = h
                        summary['max_image_h_idx'] = i
                except Exception:
                    # skip unreadable
                    pass

    env.close()
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='data_lmdb', help='Root directory that contains LMDB subfolders')
    parser.add_argument('--out', default='lmdb_summary.json', help='Output JSON file')
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        print('Root not found:', root); sys.exit(1)

    results = {}
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name)
        if not os.path.isdir(p):
            continue
        # LMDB typically is a directory with data.mdb; accept directories
        # If path contains data.mdb, assume LMDB
        if any(f.lower().endswith('.mdb') for f in os.listdir(p)) or True:
            try:
                print('Inspecting', p)
                res = inspect_lmdb(p)
                results[name] = res
            except Exception as e:
                print('Failed to inspect', p, e)

    with open(args.out, 'w', encoding='utf8') as f:
        json.dump({'root': root, 'results': results}, f, ensure_ascii=False, indent=2)

    # Print a concise report
    for name, r in results.items():
        print(f"\nLMDB: {name}")
        print(f" samples: {r['num_samples']}")
        print(f" max label length: {r['max_label_len']} (index: {r['max_label_idx']})")
        print(f" max image w: {r['max_image_w']} (index: {r['max_image_w_idx']})")
        print(f" max image h: {r['max_image_h']} (index: {r['max_image_h_idx']})")

    print('\nWrote summary to', args.out)


if __name__ == '__main__':
    main()
