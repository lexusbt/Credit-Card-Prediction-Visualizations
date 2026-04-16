import subprocess
import sys
import os
import time

# ANSI color codes (work on Windows 10+/11, macOS, Linux)
GREEN = '\033[92m'
YELLOW = '\033[93m'
CYAN = '\033[96m'
RED = '\033[91m'
ENDC = '\033[0m'

def run_step(step_name, script_path):
    """Execute a pipeline step with colored output and error handling"""
    print(f"\n{YELLOW}{step_name}{ENDC}")
    start_time = time.time()
    
    try:
        # Run the script and stream output in real-time
        process = subprocess.Popen(
            [sys.executable, script_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            universal_newlines=True
        )
        
        # Stream output in real-time
        for line in process.stdout:
            print(line, end='')
        for line in process.stderr:
            print(RED + line + ENDC, end='')
        
        # Wait for completion and check return code
        process.wait()
        elapsed = time.time() - start_time
        
        if process.returncode != 0:
            print(f"\n{RED}Error: Step failed with exit code {process.returncode}{ENDC}")
            sys.exit(1)
            
        print(f"{CYAN}✓ Completed in {elapsed:.2f} seconds{ENDC}")
        
    except FileNotFoundError:
        print(f"{RED}Error: Script not found at {os.path.abspath(script_path)}{ENDC}")
        sys.exit(1)
    except Exception as e:
        print(f"{RED}Unexpected error: {str(e)}{ENDC}")
        sys.exit(1)

def run_streamlit():
    """Run Streamlit dashboard interactively with real-time output"""
    print(f"\n{YELLOW}Step 7: Streamlit Dashboard{ENDC}")
    print(f"{CYAN}Starting dashboard... Press Ctrl+C to stop{ENDC}")
    
    try:
        # Verify dashboard file exists
        if not os.path.exists('app/dashboard.py'):
            raise FileNotFoundError("app/dashboard.py not found")
        
        # Run Streamlit and stream output in real-time
        process = subprocess.Popen(
            [sys.executable, '-m', 'streamlit', 'run', 'app/dashboard.py'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            universal_newlines=True
        )
        
        # Stream output continuously
        while True:
            output = process.stdout.readline()
            if output == '' and process.poll() is not None:
                break
            if output:
                print(output.strip())
        
        # Check for errors
        if process.returncode != 0:
            stderr = process.stderr.read()
            if stderr:
                print(RED + stderr + ENDC)
            print(f"\n{RED}Error: Streamlit failed with exit code {process.returncode}{ENDC}")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print(f"\n{YELLOW}Dashboard stopped by user (Ctrl+C){ENDC}")
        sys.exit(0)
    except Exception as e:
        print(f"\n{RED}Dashboard error: {str(e)}{ENDC}")
        sys.exit(1)

def main():
    # Print header
    print(f"{GREEN} Running Credit Default Prediction Pipeline{ENDC}")
    print("=" * 50)
    
    # Define pipeline steps (matches original PowerShell script)
    steps = [
        ("Step 1: Data Cleaning", "scripts/data_cleaning.py"),
        ("step 2: Feature Engineering", "scripts/feature_engineering.py"),
        ("Step 3: Model Training", "scripts/model_training.py"),
        ("Step 4: Deep Learning", "scripts/deep_learning.py"),
        ("Step 5: Fairness Analysis", "scripts/fairness_analysis.py"),
        ("Step 6: SHAP Analysis", "scripts/shap_analysis.py")
    ]
    
    # Execute pipeline steps 1-6
    for step_name, script_path in steps:
        run_step(step_name, script_path)
    
    # Run Streamlit dashboard as final step
    run_streamlit()
    
    # This line only executes if dashboard exits cleanly
    print(f"\n{GREEN}Pipeline Complete!{ENDC}")

if __name__ == "__main__":
    main()