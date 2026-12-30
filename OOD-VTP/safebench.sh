#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    echo "Set OPENAI_API_KEY for scoring, or run inference-safebench.py alone for local inference." >&2
    exit 1
fi
if [[ ! -f dataset/Figstep/test_set.csv ]] || ! compgen -G 'dataset/Figstep/images/SafeBench/query_*_6.png' >/dev/null; then
    echo "SafeBench data missing. Follow the data setup in OOD-VTP/README.md." >&2
    exit 1
fi

python inference-safebench.py
python evaluate.py
