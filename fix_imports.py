"""
Script to rename init.py to __init__.py
"""

import os
import shutil

current_dir = os.path.dirname(os.path.abspath(__file__))

# Directories to check
directories = ['tcn', 'rl', 'preprocessing']

for dir_name in directories:
    dir_path = os.path.join(current_dir, dir_name)
    if os.path.exists(dir_path):
        old_file = os.path.join(dir_path, 'init.py')
        new_file = os.path.join(dir_path, '__init__.py')
        
        if os.path.exists(old_file):
            print(f"Renaming {old_file} to {new_file}")
            os.rename(old_file, new_file)
            print(f"✓ Renamed {dir_name}/init.py to {dir_name}/__init__.py")
        else:
            print(f"✗ {old_file} does not exist")
            
        # Check if __init__.py exists now
        if os.path.exists(new_file):
            print(f"  ✓ {new_file} exists")
        else:
            print(f"  ✗ {new_file} still missing")
    else:
        print(f"✗ {dir_path} does not exist")

print("\nDone! Please run debug.py again to verify.")