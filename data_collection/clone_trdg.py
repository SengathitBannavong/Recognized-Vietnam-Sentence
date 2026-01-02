#!/usr/bin/env python3
"""
Clone the TextRecognitionDataGenerator repository and rename to trdg_src.
Repository: https://github.com/Belval/TextRecognitionDataGenerator
"""
import os
import sys
import subprocess
import shutil


def main():
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.realpath(__file__))
    
    # Target directory name
    target_dir = os.path.join(script_dir, "trdg_src")
    
    # Temporary clone directory name
    temp_dir = os.path.join(script_dir, "TextRecognitionDataGenerator")
    
    # Check if trdg_src already exists
    if os.path.exists(target_dir):
        print(f"Directory {target_dir} already exists.")
        response = input("Do you want to remove it and clone fresh? (y/n): ")
        if response.lower() == 'y':
            print(f"Removing existing {target_dir}...")
            shutil.rmtree(target_dir)
        else:
            print("Aborted.")
            sys.exit(0)
    
    # Clone the repository
    repo_url = "https://github.com/Belval/TextRecognitionDataGenerator.git"
    print(f"Cloning {repo_url}...")
    
    try:
        result = subprocess.run(
            ["git", "clone", repo_url, temp_dir],
            cwd=script_dir,
            check=True,
            capture_output=True,
            text=True
        )
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"Error cloning repository: {e}")
        print(e.stderr)
        sys.exit(1)
    except FileNotFoundError:
        print("Error: git command not found. Please install git.")
        sys.exit(1)
    
    # Rename to trdg_src
    print(f"Renaming {temp_dir} to {target_dir}...")
    try:
        os.rename(temp_dir, target_dir)
        print(f"Successfully cloned and renamed to {target_dir}")
    except Exception as e:
        print(f"Error renaming directory: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
