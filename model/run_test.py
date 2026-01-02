#!/usr/bin/env python3
"""
Run predict_own.py to evaluate model on test LMDB dataset

Place this file in `deep-text-recognition-benchmark/` and run it there:
  python run_test.py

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
    predict_py = os.path.join(script_dir, "predict_own.py")
    if not os.path.isfile(predict_py):
        print("predict_own.py not found in", script_dir)
        sys.exit(2)

    cmd = [sys.executable, predict_py,
           "--test_data", "data_lmdb/test_set",
           "--saved_model", "done_models/best_norm_80_percent.pth",
           "--Transformation", "TPS",
           "--FeatureExtraction", "ResNet",
           "--SequenceModeling", "BiLSTM",
           "--Prediction", "CTC",
           "--batch_size", "64",
           "--batch_max_length", "100",
           "--imgH", "64",
           "--imgW", "800",
           "--PAD",
           "--sensitive",
           "--character", CHARACTER,
           "--workers", "0",
           "--save_detailed",
           "--show_char_errors"
    ]

    if extra_args:
        cmd.extend(extra_args)
    return cmd


def main():
    parser = argparse.ArgumentParser(description="Run prediction and evaluation on test set")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, help="Extra args appended to predict_own.py")
    args = parser.parse_args()

    extra = args.extra if args.extra else None
    cmd = build_command(extra)

    print("Running command:")
    print(" ".join([repr(p) for p in cmd]))

    env = os.environ.copy()

    try:
        subprocess.run(cmd, check=True, env=env)
    except subprocess.CalledProcessError as e:
        print("predict_own.py exited with code", e.returncode)
        sys.exit(e.returncode)


if __name__ == "__main__":
    main()
