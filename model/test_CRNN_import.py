#!/usr/bin/env python3
"""
Test script to check if required CRNN dependencies are installed.
Required packages: lmdb, pillow, torchvision, nltk, natsort, torch
"""

import sys

def check_import(package_name, import_name=None):
    """
    Try to import a package and report success/failure.
    
    Args:
        package_name: Name of the package (for display)
        import_name: Actual module name to import (if different from package_name)
    """
    if import_name is None:
        import_name = package_name
    
    try:
        module = __import__(import_name)
        version = getattr(module, '__version__', 'unknown')
        print(f"✓ {package_name:15s} - installed (version: {version})")
        return True
    except ImportError as e:
        print(f"✗ {package_name:15s} - NOT installed")
        return False

def main():
    print("Checking CRNN dependencies...\n")
    
    packages = [
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("lmdb", "lmdb"),
        ("pillow", "PIL"),
        ("nltk", "nltk"),
        ("natsort", "natsort"),
    ]
    
    results = []
    for pkg_name, import_name in packages:
        results.append(check_import(pkg_name, import_name))
    
    print("\n" + "="*50)
    
    if all(results):
        print("✓ All required packages are installed!")
        return 0
    else:
        print("✗ Some packages are missing.")
        print("\nTo install missing packages, run:")
        print("pip3 install lmdb pillow torchvision nltk natsort torch")
        return 1

if __name__ == "__main__":
    sys.exit(main())
