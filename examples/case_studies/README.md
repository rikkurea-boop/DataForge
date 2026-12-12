# Run the Forge Impact case studies

From the repository root, run these commands individually with Python 3.11 or later.

```bash
PYTHONPATH=src python examples/case_studies/01_unsloth_regression_check/run_case_study.py
PYTHONPATH=src python examples/case_studies/02_vietnamese_adapter_retention/run_case_study.py
PYTHONPATH=src python examples/case_studies/03_gguf_release_artifact_gate/run_case_study.py
```

```powershell
# PowerShell: the same three runs with a session-local PYTHONPATH.
# One output directory (spaces are fine) keeps all fixtures and reports.
$env:PYTHONPATH = "src"
python examples\case_studies\01_unsloth_regression_check\run_case_study.py --output-dir "D:\Forge Impact Runs"
python examples\case_studies\02_vietnamese_adapter_retention\run_case_study.py --output-dir "D:\Forge Impact Runs"
python examples\case_studies\03_gguf_release_artifact_gate\run_case_study.py --output-dir "D:\Forge Impact Runs"
```

After the first command, `$LASTEXITCODE` is `1`: case 01 deliberately fails its gate with a `FAIL` verdict. The second and third commands exit with code `0`. Open the first case's report at `D:\Forge Impact Runs\reports\unsloth-regressions.html`; each script also writes a JSON summary into `reports\` under the output directory.

The first script deliberately returns `1` with a `FAIL` verdict. The second returns `0` after showing `STALE` and a fresh `PASS`. The third returns `0` after showing a digest mismatch and a `PASS` for the exact GGUF. Each script prints a JSON summary with gate results and paths to JSON and offline HTML reports.

The scripts create a temporary directory by default. Pass `--output-dir /path/to/new-directory` to choose where to keep the generated fixtures, SQLite workspace, and `reports/` directory. Each script uses the Python CLI entry point also exposed as `dforge` by the Python package. The examples use synthetic `.safetensors`, adapter metadata, and evaluation JSONL. The release case also creates a tiny GGUF file. All three use `--allow-report-only` for the synthetic scores.

[Case study outcomes and release workflow](../../docs/CASE_STUDIES.md).
