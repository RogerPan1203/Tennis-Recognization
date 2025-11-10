#!/bin/bash

# Tennis Match Visual Recognition System - Quick Run Script

echo "Tennis Match Visual Recognition System"
echo "================================"
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "ERROR: Virtual environment does not exist"
    echo "Please run: python3 -m venv venv"
    exit 1
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Check if file path is provided
if [ $# -eq 0 ]; then
    echo ""
    echo "Usage:"
    echo "  ./run.sh <video/image_path>"
    echo ""
    echo "Examples:"
    echo "  ./run.sh data/videos/tennis_match.mp4"
    echo "  ./run.sh data/videos/tennis_frame.jpg"
    echo ""
    echo "Or run directly:"
    echo "  python main.py <video/image_path>"
    echo ""
    deactivate
    exit 1
fi

# Check if file exists
if [ ! -f "$1" ]; then
    echo "ERROR: File does not exist: $1"
    deactivate
    exit 1
fi

# Run main program (use -u parameter to ensure unbuffered output)
echo "Starting processing..."
echo ""
python -u main.py "$@"

# Deactivate virtual environment
deactivate

echo ""
echo "Completed!"

