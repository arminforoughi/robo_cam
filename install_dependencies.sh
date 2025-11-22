#!/bin/bash
# Installation script for robot perception dependencies

echo "Installing dependencies for robot perception system..."
echo ""

# Check if we're in a virtual environment
if [[ "$VIRTUAL_ENV" != "" ]]; then
    echo "Virtual environment detected: $VIRTUAL_ENV"
    pip install -r requirements.txt
else
    echo "No virtual environment detected."
    echo "Installing with --user flag (recommended for system Python)..."
    pip install --user -r requirements.txt
    
    echo ""
    echo "Note: If you prefer using a virtual environment, run:"
    echo "  python3 -m venv venv"
    echo "  source venv/bin/activate"
    echo "  pip install -r requirements.txt"
fi

echo ""
echo "Installation complete!"
echo ""
echo "If you encounter issues with ultralytics, try:"
echo "  pip install --user ultralytics"
echo ""
echo "If you encounter issues with transformers/depth models, try:"
echo "  pip install --user transformers torch torchvision"

