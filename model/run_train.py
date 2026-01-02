#!/usr/bin/env python3
"""
Run the training command from Python

Place this file in `deep-text-recognition-benchmark/` and run it there:
  python run_train.py

You can pass additional args which will be appended to the command.
"""
import os
import sys
import subprocess
import argparse


CHARACTER = (
    " aAàÀảẢãÃáÁạẠăĂằẰẳẲẵẴắẮặẶâÂầẦẩẨẫẪấẤậẬ"
    "bBcCdDđĐeEèÈẻẺẽẼéÉẹẸêÊềỀểỂễỄếẾệỆfFgGhHiI"
    "ìÌỉỈĩĨíÍịỊjJkKlLmMnNoOòÒỏỎõÕóÓọỌôÔồỒổỔỗỖốỐộỘ"
    "ơƠờỜởỞỡỠớỚợỢpPqQrRsStTuUùÙủỦũŨúÚụỤưƯừỪửỬữỮứỨựỰ"
    "vVwWxXyYỳỲỷỶỹỸýÝỵỴzZ0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
)


def build_command(extra_args=None):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    train_py = os.path.join(script_dir, "train.py")
    if not os.path.isfile(train_py):
        print("train.py not found in", script_dir)
        sys.exit(2)

    cmd = [sys.executable, train_py,
           "--train_data", "data_lmdb",
           "--valid_data", "data_lmdb/val_set",
           "--select_data", "/train_normal", "/train_hard", "/train_real",
           "--batch_ratio", "0.3", "0.5", "0.2",
           "--Transformation", "TPS",
           "--FeatureExtraction", "ResNet",
           "--SequenceModeling", "BiLSTM",
           "--Prediction", "CTC",
           "--batch_size", "32", # 64 not enough GPU memory VRAM in T4 16GB
           "--data_filtering_off",
           "--workers", "0",
           "--num_iter", "50000",
           "--valInterval", "2000",
           "--sensitive",
           "--batch_max_length", "160", # max label length for long text
           "--imgH", "64", "--imgW", "800",
           "--PAD",
           "--character", CHARACTER,
           "--saved_model", "./pre-train/iter_6000_full_data_norm.pth",
           "--FT",
           "--adam",
           "--lr", "0.0001",
           "--exp_name", "MY_OCR_MODEL_1" # save folder name
    ]

    if extra_args:
        cmd.extend(extra_args)
    return cmd


def main():
    parser = argparse.ArgumentParser(description="Run training")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, help="Extra args appended to train.py")
    args = parser.parse_args()

    extra = args.extra if args.extra else None
    cmd = build_command(extra)

    print("Running command:")
    print(" ".join([repr(p) for p in cmd]))

    env = os.environ.copy()

    try:
        subprocess.run(cmd, check=True, env=env)
    except subprocess.CalledProcessError as e:
        print("train.py exited with code", e.returncode)
        sys.exit(e.returncode)


if __name__ == "__main__":
    main()
