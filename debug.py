"""
Debug script to check module imports
"""

import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

print("=" * 60)
print("DEBUG - Checking module structure")
print("=" * 60)

# Check if tcn directory exists
tcn_path = os.path.join(current_dir, 'tcn')
if os.path.exists(tcn_path):
    print(f"✓ tcn directory exists at: {tcn_path}")
    
    files = os.listdir(tcn_path)
    print(f"\nFiles in tcn directory:")
    for f in files:
        print(f"  - {f}")
    
    init_file = os.path.join(tcn_path, '__init__.py')
    if os.path.exists(init_file):
        print(f"\n✓ tcn/__init__.py exists")
    else:
        print(f"\n✗ tcn/__init__.py is MISSING!")
    
    model_file = os.path.join(tcn_path, 'model.py')
    if os.path.exists(model_file):
        print(f"✓ tcn/model.py exists")
    else:
        print(f"✗ tcn/model.py is MISSING!")
    
    # Try to import
    print("\nTrying to import tcn.model...")
    try:
        import tcn.model
        print("✓ Successfully imported tcn.model")
        print(f"  Module path: {tcn.model.__file__}")
    except ImportError as e:
        print(f"✗ Failed to import tcn.model: {e}")
        
        # Try to read the file to check for syntax errors
        try:
            with open(model_file, 'r') as f:
                content = f.read()
                print(f"\nmodel.py exists and is {len(content)} bytes")
        except Exception as e:
            print(f"Error reading model.py: {e}")

# Check rl directory
rl_path = os.path.join(current_dir, 'rl')
if os.path.exists(rl_path):
    print(f"\n✓ rl directory exists")
    files = os.listdir(rl_path)
    print(f"Files in rl directory:")
    for f in files:
        print(f"  - {f}")
    
    init_file = os.path.join(rl_path, '__init__.py')
    if os.path.exists(init_file):
        print(f"✓ rl/__init__.py exists")
    else:
        print(f"✗ rl/__init__.py is MISSING!")
else:
    print(f"\n✗ rl directory does NOT exist")

# Check preprocessing directory
pre_path = os.path.join(current_dir, 'preprocessing')
if os.path.exists(pre_path):
    print(f"\n✓ preprocessing directory exists")
    files = os.listdir(pre_path)
    print(f"Files in preprocessing directory:")
    for f in files:
        print(f"  - {f}")
    
    init_file = os.path.join(pre_path, '__init__.py')
    if os.path.exists(init_file):
        print(f"✓ preprocessing/__init__.py exists")
    else:
        print(f"✗ preprocessing/__init__.py is MISSING!")
else:
    print(f"\n✗ preprocessing directory does NOT exist")

print("\n" + "=" * 60)

# Try to import main
print("\nTrying to import main...")
try:
    import main
    print("✓ main imported successfully")
except ImportError as e:
    print(f"✗ Failed to import main: {e}")