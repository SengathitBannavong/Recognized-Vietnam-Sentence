#!/usr/bin/env python3
"""
Test CRAFT import from craft.pytorch
"""

import os
import sys

# Add craft.pytorch to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'craft.pytorch'))

try:
    print("Testing imports...")
    
    # Import CRAFT from craft.pytorch
    from craft.models.craft import CRAFT
    print("✅ CRAFT model imported successfully")
    
    from craft.utils import imgproc, craft_utils
    print("✅ CRAFT utils imported successfully")
    
    # Create CRAFT model
    model = CRAFT(pretrained=False, freeze=False)
    print(f"✅ CRAFT model created: {type(model)}")
    
    # Test if functions exist
    assert hasattr(craft_utils, 'getDetBoxes'), "getDetBoxes not found"
    print("✅ craft_utils.getDetBoxes found")
    
    assert hasattr(craft_utils, 'adjustResultCoordinates'), "adjustResultCoordinates not found"
    print("✅ craft_utils.adjustResultCoordinates found")
    
    assert hasattr(imgproc, 'resize_aspect_ratio'), "resize_aspect_ratio not found"
    print("✅ imgproc.resize_aspect_ratio found")
    
    assert hasattr(imgproc, 'normalizeMeanVariance'), "normalizeMeanVariance not found"
    print("✅ imgproc.normalizeMeanVariance found")
    
    print("\n🎉 All imports successful! Ready to use CRAFT.")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
