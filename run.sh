#!/usr/bin/env bash
# Script jalan cepat untuk pengujian model IndoBERT
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$DIR"

if [ -f ".venv/bin/python" ]; then
    NVIDIA_LIBS=$(.venv/bin/python -c "import glob; print(':'.join(glob.glob('.venv/lib/python*/site-packages/nvidia/*/lib')))" 2>/dev/null)
    if [ -n "$NVIDIA_LIBS" ]; then
        export LD_LIBRARY_PATH="$NVIDIA_LIBS:$LD_LIBRARY_PATH"
    fi
    .venv/bin/python test_interactive.py
else
    python3 test_interactive.py
fi
