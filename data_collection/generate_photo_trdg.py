#!/usr/bin/env python3
"""
Generate photo-style text images (Vietnamese) using the local TRDG package.
trdg repo [https://github.com/Belval/TextRecognitionDataGenerator]

Saves images to ./imdb/photo and writes labels to ./imdb/labels.txt (one line: "<filename>\t<label>").
Place this file in the `text/` directory and run it from there.

Example usage:
  python generate_photo_trdg.py --count 100

Defaults chosen to match your requested flags (distortion/random blur/skew/etc.).
"""
import os
import sys
import random
import argparse


def main():
    parser = argparse.ArgumentParser(description="Generate photo text images (VN) using local TRDG")
    parser.add_argument("--count", type=int, default=None, help="Number of images to generate (default: all lines in text file)")
    parser.add_argument("--text-file", type=str, default=None, help="Path to the text file to use (default: text/vn_val.txt)")
    parser.add_argument("--size", type=int, default=64, help="Image size/format (default 64)")
    parser.add_argument("--out-dir", type=str, default=None, help="Output imdb dir (default: ./imdb)")
    parser.add_argument("--handwritten", action="store_true", default=False, help="Generate handwritten text (requires handwritten model dependencies)")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.realpath(__file__))

    # Determine paths (script lives in data/)
    text_file = args.text_file or os.path.join(script_dir, "text", "vn_train.txt")
    imdb_dir = args.out_dir or os.path.join(script_dir, "imdb")
    photo_dir = os.path.join(imdb_dir, "photo")
    backgrounds_dir = os.path.join(script_dir, "backgrounds")

    # Try a few locations for bundled trdg_src (robust if file moved)
    candidate_trdg = [
        os.path.join(script_dir, "trdg_src"),
        os.path.join(script_dir, "..", "trdg_src"),
    ]
    trdg_src = None
    for c in candidate_trdg:
        if os.path.isdir(c):
            trdg_src = c
            break

    if trdg_src is None:
        print("Could not find local trdg_src directory. Expected one of:\n  {}".format("\n  ".join(candidate_trdg)))
        sys.exit(1)

    if trdg_src not in sys.path:
        sys.path.insert(0, trdg_src)

    try:
        from trdg.data_generator import FakeTextDataGenerator
        from trdg.utils import load_fonts
    except Exception as e:
        print("Failed to import local TRDG package from:\n  {}\nError: {}".format(trdg_src, e))
        sys.exit(1)

    # Read texts
    if not os.path.isfile(text_file):
        print(f"Text file not found: {text_file}")
        sys.exit(1)

    with open(text_file, "r", encoding="utf8", errors="ignore") as f:
        lines = [l.strip() for l in f.read().splitlines() if l.strip()]

    if len(lines) == 0:
        print("No lines found in text file.")
        sys.exit(1)

    if args.count is not None:
        lines = lines[: args.count]

    os.makedirs(photo_dir, exist_ok=True)
    os.makedirs(imdb_dir, exist_ok=True)

    # Load fonts: prefer local data/font directory, fall back to bundled trdg fonts
    local_font_dir = os.path.join(script_dir, "font")
    fonts = []
    if os.path.isdir(local_font_dir):
        fonts = [
            os.path.join(local_font_dir, p)
            for p in os.listdir(local_font_dir)
            if os.path.splitext(p)[1].lower() in (".ttf", ".otf")
        ]
    if not fonts:
        fonts_dir = os.path.join(trdg_src, "trdg", "fonts")
        if os.path.isdir(fonts_dir) and "vi" in os.listdir(fonts_dir):
            fonts = load_fonts("vi")
        else:
            fonts = load_fonts("en")

    if not fonts and not args.handwritten:
        print("No fonts found in trdg fonts directory. Add .ttf fonts to trdg_src/trdg/fonts/latin or appropriate language folder.")
        sys.exit(1)

    # Generation parameters (match user's example flags)
    skew_angle = 5
    random_skew = True
    blur = 1
    random_blur = True
    background_type = 3  # image
    distorsion_type = 3  # random
    distorsion_orientation = 1  # horizontal
    name_format = 2  # produce numeric filenames and later write labels file

    # Remove any existing labels in photo dir so TRDG writes a fresh one
    existing_labels = os.path.join(photo_dir, "labels.txt")
    if os.path.exists(existing_labels):
        try:
            os.remove(existing_labels)
        except Exception:
            pass

    # Generate images
    print(f"Generating {len(lines)} images to: {photo_dir}")
    for i, text in enumerate(lines):
        font = None if args.handwritten else random.choice(fonts) if fonts else None
        try:
            FakeTextDataGenerator.generate(
                i,
                text,
                font,
                photo_dir,
                args.size,
                "jpg",
                skew_angle,
                random_skew,
                blur,
                random_blur,
                background_type,
                distorsion_type,
                distorsion_orientation,
                args.handwritten,  # handwritten
                name_format,
                -1,  # width
                1,  # alignment
                "#000000",
                0,  # orientation
                1.0,  # space_width
                0,  # character_spacing
                (5, 5, 5, 5),
                False,  # fit
                0,  # output_mask
                False,  # word_split
                backgrounds_dir,
                0,
                "#282828",
                "RGB",
                0,
            )
        except Exception as e:
            print(f"Error generating index {i} ('{text[:30]}...'): {e}")

    # TRDG with name_format==2 writes a labels.txt in the output dir; move it to imdb_dir
    photo_labels = os.path.join(photo_dir, "labels.txt")
    final_labels = os.path.join(imdb_dir, "labels.txt")
    if os.path.exists(photo_labels):
        try:
            # Overwrite if exists
            if os.path.exists(final_labels):
                os.remove(final_labels)
            os.replace(photo_labels, final_labels)
            print(f"Labels written to {final_labels}")
        except Exception as e:
            print(f"Could not move labels file: {e}")
    else:
        # If TRDG didn't produce labels.txt (possible), create our own mapping
        try:
            with open(final_labels, "w", encoding="utf8") as lf:
                for i, text in enumerate(lines):
                    name = f"{i}.jpg"
                    lf.write(f"{name}\t{text}\n")
            print(f"Labels written to {final_labels}")
        except Exception as e:
            print(f"Failed to write labels file: {e}")


if __name__ == "__main__":
    main()
