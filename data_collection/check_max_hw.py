#!/usr/bin/env python3
"""
Scan image files under specified subdirectories and report the maximum width and height.

Usage examples (run from repository root):
  python new_data/check_max_hw.py
  python new_data/check_max_hw.py --root new_data --subdirs vi_00 vi_01 --out max_sizes.json

Outputs a short summary to stdout and writes JSON with details to `--out`.
"""
import os
import sys
import json
import argparse
from PIL import Image


def scan_directories(root, subdirs, exts=None):
    if exts is None:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    max_w = 0
    max_h = 0
    max_w_path = None
    max_h_path = None
    total = 0

    for sd in subdirs:
        path = os.path.join(root, sd)
        if not os.path.isdir(path):
            print(f"Warning: subdir not found: {path}")
            continue
        for dirpath, _, files in os.walk(path):
            for fn in files:
                if os.path.splitext(fn)[1].lower() not in exts:
                    continue
                fp = os.path.join(dirpath, fn)
                try:
                    with Image.open(fp) as im:
                        w, h = im.size
                except Exception:
                    # skip unreadable files
                    continue
                total += 1
                if w > max_w:
                    max_w = w
                    max_w_path = fp
                if h > max_h:
                    max_h = h
                    max_h_path = fp

    return {
        "total_images": total,
        "max_width": max_w,
        "max_width_path": max_w_path,
        "max_height": max_h,
        "max_height_path": max_h_path,
    }


def main():
    parser = argparse.ArgumentParser(description="Check max image width/height in folders")
    parser.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)), help="Root directory that contains subdirs (default: script dir)")
    parser.add_argument("--subdirs", nargs="+", default=["vi_00", "vi_01"], help="Subdirectories to scan (default: vi_00 vi_01)")
    parser.add_argument("--out", default="max_sizes.json", help="Output JSON file path (default: max_sizes.json in CWD)")
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    result = scan_directories(root, args.subdirs)

    print("Scanned root:", root)
    print("Subdirs:", args.subdirs)
    print(f"Total images: {result['total_images']}")
    print(f"Max width: {result['max_width']} (file: {result['max_width_path']})")
    print(f"Max height: {result['max_height']} (file: {result['max_height_path']})")

    try:
        with open(args.out, "w", encoding="utf8") as f:
            json.dump({"root": root, "subdirs": args.subdirs, **result}, f, ensure_ascii=False, indent=2)
        print(f"Wrote JSON summary to {args.out}")
    except Exception as e:
        print("Failed to write JSON file:", e)


if __name__ == "__main__":
    main()
