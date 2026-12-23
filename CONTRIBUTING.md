# Contributing

Contributions that strengthen pure-CPU video verification, calibration diagnostics, or pluggable VLM/diffusion adapters are welcome.

## Local checks

```bash
python -m pip install -e ".[dev]"
python scripts/check_style.py
python scripts/check_release_hygiene.py
pytest tests -q
vvkit demo --mine 3 --eval 4
```

Keep source lines within 100 columns, provide full Python type annotations, and preserve strict `mine`/`eval` split isolation in any calibration or DPO mining change.
