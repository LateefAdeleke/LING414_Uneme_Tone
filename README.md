# Does Lexical Tone Leave an Acoustic Trace?

**Hierarchical Modeling of Grammatical H-Tone Overwriting in Uneme**  
Lateef Adeleke · LING 414, Statistical Methods in Linguistics · University of Rochester · Fall 2026

[Final paper](paper/paper.pdf) · [Script audit](docs/script_audit.csv) · [Code and AI disclosure](docs/LLM_CODE.md) · 

This project asks whether vowels with lexical H and L origins differ in mean fundamental frequency (F0) when a modifier assigns grammatical H, and whether that difference varies between first and second syllables. The primary analysis uses 220 vowels from 125 word tokens and 15 lexical items produced by one speaker (GAB). The outcome is the mean F0 over the central 20–80% of each vowel, converted to semitones relative to 1 Hz.

**Data access.** [220-row extract](data/processed/annotated_GAB_220.csv). The original recordings, TextGrids, complete 725-vowel dataset and individual review records remain outside the repository.

## Quick start

Run the commands from the repository root with Python 3.12. Choose a new output directory for each run. 

### 1. Verify the sample and rebuild the frequency table

This command uses only the Python standard library.

```sh
python code/analysis/check_sample.py review/counts
```

The script checks the file checksum, unique vowel, word-token and lexical-item counts, the conversion `12 * log2(mean_central_hz)`, and counts by speaker, modifier, position and origin against the archived Phase 7 table. A successful run prints `Verified sample, identifiers, semitone conversion and support cells.` and writes `counts.csv` and `frequency.tex` under `review/counts/`.

### 2. Regenerate the statistical figures

Use a fresh Python 3.12 virtual environment. The following commands use PowerShell on Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --group plots
.\.venv\Scripts\python.exe code/analysis/check_sample.py review/plots --plots
```

On macOS or Linux, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. With pip older than 25.1, replace `--group plots` with `numpy==2.5.5 matplotlib==3.10.8`.

This repeats the sample checks and produces `posterior_intervals` and `predictive_checks` as PDF and PNG files in `review/plots/figures/`. The figures use **saved posterior summaries**. 
## Repository guide

| Path | Contents |
|---|---|
| [data/raw](data/raw/README.md) | Access restrictions and withheld on audio and 774 inputs |
| [data/processed](data/processed/README.md) | Authorized annotated sample  |
| [code/preprocessing](code/preprocessing/) | Calibration, extraction, annotation reconciliation and sample selection |
| [code/analysis](code/analysis/) | Replay checks, estimation, diagnostics and sensitivity analyses |
| [code/visualization](code/visualization/) | Frequency table and plotting scripts |
| [results/tables](results/tables/) and [results/figures](results/figures/) | Numerical and graphical outputs |
| [paper](paper/) | Paper PDF, [LaTeX entry point](paper/latex/FINAL_PAPER.tex)  |
| [docs](docs/) | [Inventory and hashes](docs/INVENTORY.csv), [software references](docs/SOURCES.md), [available prompts](docs/prompts/) and limitations |

## Research workflow and dependencies

1. **Annotation and extraction.** A research assistant annotated the recordings in Praat. The researcher reviewed and verified the annotations. Calibration and acoustic review preceded [provisional extraction](code/preprocessing/codex/provisional_full_v1/extract_provisional_v1.py). This stage used native Praat 6.4.31 and Parselmouth 0.4.7. The [acoustic environment](code/preprocessing/outputs/uneme_phase2_v1/requirements-lock.txt) requires its own Python environment. Installing Parselmouth alone does not install the native executable.
2. **Preprocessing and selection.** Phase 5 reconciled linguistic labels and acoustic review decisions. Phase 6 checked design support. The [final selection script](code/preprocessing/codex/final_readiness_v2/reproduce_selection_and_audit.py) requires the full adjudicated inputs. 
3. **Frequentist analysis.** The [Phase 7 scripts](code/analysis/phase7_models_v1/) run in order from 01 through 03 on complete Design C and B files, followed by validation and sensitivity checks. [DESCRIPTION](DESCRIPTION) records the direct R dependencies. Compare the [original R session](code/analysis/phase7_models_v1/sessionInfo.txt) for the wider environment. 
4. **Design and measurement checks.** Phases 11–14 examined lexical support, trajectories, acoustic uncertainty and controls. They require additional observations and review inventories.
5. **Bayesian analysis.** [Phase 15](docs/model15.md) used a Gaussian likelihood. [Phase 16](docs/model16.md) evaluated Student-t residuals. These workflows need the original inputs, checksums and sampler outputs for postprocessing. The `bayesian` group in [pyproject.toml](pyproject.toml) mirrors [requirements.txt](requirements.txt). In a separate environment use `python -m pip install --group bayesian`. Do not combine this group with `acoustic`, which pins different NumPy and pandas versions.



