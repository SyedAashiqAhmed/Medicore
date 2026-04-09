import os
import glob
import sys
import traceback

def check_syntax(directory):
    print(f"Checking syntax for Python files in {directory}...")
    python_files = glob.glob(os.path.join(directory, "*.py"))
    
    error_count = 0
    passed_count = 0
    
    for file_path in python_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                source = f.read()
            compile(source, file_path, 'exec')
            passed_count += 1
        except SyntaxError as e:
            print(f"❌ Syntax Error in {os.path.basename(file_path)}:")
            print(f"   Line {e.lineno}: {e.text.strip() if e.text else ''}")
            print(f"   {e}")
            error_count += 1
        except Exception as e:
            print(f"⚠️ Could not check {os.path.basename(file_path)}: {e}")
    
    print("-" * 30)
    print(f"Checked {len(python_files)} files.")
    print(f"✅ Passed: {passed_count}")
    print(f"❌ Errors: {error_count}")

if __name__ == "__main__":
    check_syntax(os.getcwd())
