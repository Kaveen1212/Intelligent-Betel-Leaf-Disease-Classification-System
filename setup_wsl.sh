#!/bin/bash

# WSL Setup Script for Betel Leaf Disease Model
# This script automates the setup process

echo "=============================================="
echo "  Betel Leaf Disease Model - WSL Setup"
echo "=============================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print status
print_status() {
    echo -e "${GREEN}✓${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}⚠${NC} $1"
}

print_error() {
    echo -e "${RED}✗${NC} $1"
}

# Check if running in WSL
if ! grep -qi microsoft /proc/version; then
    print_error "This script should be run in WSL (Windows Subsystem for Linux)"
    exit 1
fi
print_status "Running in WSL environment"

# Get project directory
PROJECT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$PROJECT_DIR"
print_status "Project directory: $PROJECT_DIR"

# Check Python version
echo ""
echo "Checking Python installation..."
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version | awk '{print $2}')
    print_status "Python $PYTHON_VERSION found"
else
    print_error "Python3 not found. Please install Python 3.8 or higher"
    exit 1
fi

# Check system dependencies
echo ""
echo "Checking system dependencies..."
MISSING_DEPS=()

if ! dpkg -l | grep -q "python3-pip"; then
    MISSING_DEPS+=("python3-pip")
fi
if ! dpkg -l | grep -q "python3-venv"; then
    MISSING_DEPS+=("python3-venv")
fi
if ! dpkg -l | grep -q "libgl1-mesa-glx"; then
    MISSING_DEPS+=("libgl1-mesa-glx")
fi

if [ ${#MISSING_DEPS[@]} -gt 0 ]; then
    print_warning "Missing system dependencies: ${MISSING_DEPS[*]}"
    echo ""
    read -p "Install missing dependencies? (requires sudo) [y/N]: " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        sudo apt update
        sudo apt install -y python3-pip python3-venv python3-dev \
            libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender-dev \
            build-essential
        print_status "System dependencies installed"
    fi
else
    print_status "All system dependencies found"
fi

# Check for virtual environment
echo ""
echo "Setting up Python virtual environment..."
if [ -d "betel_env" ]; then
    print_warning "Virtual environment already exists"
    read -p "Recreate virtual environment? [y/N]: " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf betel_env
        python3 -m venv betel_env
        print_status "Virtual environment recreated"
    fi
else
    python3 -m venv betel_env
    print_status "Virtual environment created"
fi

# Activate virtual environment
source betel_env/bin/activate
print_status "Virtual environment activated"

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip --quiet
print_status "pip upgraded"

# Install requirements
echo ""
echo "Installing Python packages (this may take 5-10 minutes)..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt --quiet
    print_status "All Python packages installed"
else
    print_error "requirements.txt not found"
    exit 1
fi

# Check dataset
echo ""
echo "Checking dataset..."
if [ -d "Betel_Leaf_Image" ]; then
    NUM_IMAGES=$(find Betel_Leaf_Image -type f \( -name "*.jpg" -o -name "*.png" -o -name "*.jpeg" \) | wc -l)
    NUM_CLASSES=$(find Betel_Leaf_Image -mindepth 1 -maxdepth 1 -type d | wc -l)
    print_status "Dataset found: $NUM_IMAGES images in $NUM_CLASSES classes"

    echo "Classes:"
    for class_dir in Betel_Leaf_Image/*/; do
        class_name=$(basename "$class_dir")
        class_count=$(find "$class_dir" -type f | wc -l)
        echo "  - $class_name: $class_count images"
    done
else
    print_error "Dataset not found at Betel_Leaf_Image/"
    print_warning "Please ensure the dataset is in the correct location"
fi

# Create output directories
echo ""
echo "Creating output directories..."
mkdir -p outputs models logs
chmod 755 outputs models logs
print_status "Output directories created"

# Check GPU availability
echo ""
echo "Checking GPU availability..."
if command -v nvidia-smi &> /dev/null; then
    if nvidia-smi &> /dev/null; then
        GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
        print_status "GPU detected: $GPU_NAME"

        # Test TensorFlow GPU
        GPU_TEST=$(python3 -c "import tensorflow as tf; print(len(tf.config.list_physical_devices('GPU')) > 0)" 2>/dev/null)
        if [ "$GPU_TEST" == "True" ]; then
            print_status "TensorFlow can access GPU"
        else
            print_warning "TensorFlow cannot access GPU (will use CPU)"
            print_warning "Consider: pip install tensorflow[and-cuda]"
        fi
    else
        print_warning "nvidia-smi found but no GPU detected"
    fi
else
    print_warning "No GPU detected (training will use CPU)"
    print_warning "Training will take 4-8 hours instead of 30min-2hrs"
fi

# Verify installation
echo ""
echo "Verifying installation..."
python3 << EOF
try:
    import tensorflow as tf
    import albumentations
    import numpy as np
    import pandas as pd
    import matplotlib
    import sklearn
    import seaborn
    print("✓ All packages imported successfully!")
    print(f"  - TensorFlow: {tf.__version__}")
    print(f"  - Albumentations: {albumentations.__version__}")
    print(f"  - NumPy: {np.__version__}")
    print(f"  - Pandas: {pandas.__version__}")
except ImportError as e:
    print(f"✗ Import error: {e}")
    exit(1)
EOF

# System resource check
echo ""
echo "System Resources:"
echo "  - RAM: $(free -h | awk '/^Mem:/ {print $2}')"
echo "  - Free RAM: $(free -h | awk '/^Mem:/ {print $7}')"
echo "  - CPU Cores: $(nproc)"
echo "  - Disk Space: $(df -h . | awk 'NR==2 {print $4}') available"

# Final instructions
echo ""
echo "=============================================="
echo "  Setup Complete! 🎉"
echo "=============================================="
echo ""
echo "Next steps:"
echo ""
echo "1. Activate the virtual environment:"
echo "   source betel_env/bin/activate"
echo ""
echo "2. Start Jupyter Notebook:"
echo "   jupyter notebook --no-browser --port=8888"
echo ""
echo "3. Open training.ipynb in your browser"
echo ""
echo "4. (Optional) Start TensorBoard in another terminal:"
echo "   source betel_env/bin/activate"
echo "   tensorboard --logdir logs/ --bind_all"
echo ""
echo "5. Run all cells in the notebook to start training!"
echo ""
echo "For GPU users: Training will take 30min-2hrs"
echo "For CPU users: Training will take 4-8hrs"
echo ""
echo "View detailed guides:"
echo "  - WSL_SETUP_GUIDE.md"
echo "  - QUICK_START.md"
echo "  - TRAINING_GUIDE.md"
echo ""
echo "=============================================="

# Create activation helper script
cat > activate.sh << 'ACTIVATE_EOF'
#!/bin/bash
# Quick activation script
cd "$(dirname "${BASH_SOURCE[0]}")"
source betel_env/bin/activate
echo "✓ Virtual environment activated"
echo ""
echo "Quick commands:"
echo "  jupyter notebook --no-browser --port=8888  # Start Jupyter"
echo "  tensorboard --logdir logs/ --bind_all      # Start TensorBoard"
echo "  python3 -c 'import tensorflow as tf; print(tf.config.list_physical_devices(\"GPU\"))'  # Check GPU"
echo ""
ACTIVATE_EOF
chmod +x activate.sh
print_status "Created activate.sh helper script"

echo ""
echo "Quick start: ./activate.sh"
echo ""
