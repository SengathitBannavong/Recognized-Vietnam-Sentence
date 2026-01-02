#!/usr/bin/env python3
"""
Check which fonts in data/font/ can render Vietnamese characters present in a text file.

Usage:
  cd data
  python check_vn_fonts.py --text-file text/vn_val.txt

If `fontTools` is installed this script will check glyph coverage precisely; otherwise it falls back
to a heuristic using PIL by attempting to getbbox for each character.
"""
import os
import sys
import argparse

try:
    from fontTools.ttLib import TTFont
    HAS_FT = True
except Exception:
    HAS_FT = False

from PIL import Image, ImageDraw, ImageFont


def load_text_chars(path):
    s = open(path, 'r', encoding='utf8', errors='ignore').read()
    return set([c for c in s if not c.isspace()])


def font_has_glyphs_fonttools(font_path, chars):
    try:
        tt = TTFont(font_path)
        cmap = {}
        for table in tt['cmap'].tables:
            cmap.update(table.cmap)
        for ch in chars:
            if ord(ch) not in cmap:
                return False
        return True
    except Exception:
        return False


def font_has_glyphs_pil(font_path, chars):
    try:
        f = ImageFont.truetype(font_path, size=40)
    except Exception:
        return False
    im = Image.new('L', (200, 60), 255)
    d = ImageDraw.Draw(im)
    for ch in chars:
        try:
            bbox = d.textbbox((0,0), ch, font=f)
            if bbox is None:
                return False
        except Exception:
            return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--text-file', default='text/vn_val.txt')
    parser.add_argument('--font-dir', default='font')
    args = parser.parse_args()

    text_file = os.path.abspath(args.text_file)
    font_dir = os.path.abspath(args.font_dir)

    if not os.path.isfile(text_file):
        print('Text file not found:', text_file); sys.exit(1)
    if not os.path.isdir(font_dir):
        print('Font dir not found:', font_dir); sys.exit(1)

    chars = load_text_chars(text_file)
    print(f'Checking {len(chars)} unique characters from {text_file}')

    fonts = [os.path.join(font_dir, p) for p in os.listdir(font_dir) if os.path.splitext(p)[1].lower() in ('.ttf', '.otf')]
    if not fonts:
        print('No fonts found in', font_dir); sys.exit(1)

    ok = []
    for font_path in fonts:
        name = os.path.basename(font_path)
        if HAS_FT:
            ok_flag = font_has_glyphs_fonttools(font_path, chars)
        else:
            ok_flag = font_has_glyphs_pil(font_path, chars)
        if ok_flag:
            status = "\033[32mOK\033[0m"
        else:
            status = "\033[33mMISSING\033[0m"
        print(f"{name}: {status}")
        if ok_flag:
            ok.append(name)

    print('\nFonts that fully cover text characters:')
    for n in ok:
        print('-', n)


if __name__ == '__main__':
    main()
