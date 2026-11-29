#!/usr/bin/env bash
# Script jalan cepat untuk pengujian model
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$DIR"

if [ -f ".venv/bin/python" ]; then
    .venv/bin/python test_interactive.py
else
    python3 test_interactive.py
fi
