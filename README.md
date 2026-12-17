# Does Lexical Tone Leave an Acoustic Trace?

**Hierarchical Modeling of Grammatical H-Tone Overwriting in Uneme**  
Lateef Adeleke · LING 414, Statistical Methods in Linguistics · University of Rochester · Fall 2026

[Paper](paper/) · [Saved results](results/) · [Software references](docs/SOURCES.md)

This project asks whether vowels with lexical H and L origins differ in mean fundamental frequency (F0) when a modifier assigns grammatical H, and whether that difference varies between first and second syllables. The primary analysis uses 220 vowels from 125 word tokens and 15 lexical items produced by one speaker (GAB). The outcome is the mean F0 over the central 20–80% of each vowel, converted to semitones relative to 1 Hz.

**Data access.** The [220-row extract](data/processed/annotated_GAB_220.csv) is authorized for the course instructor only. Do not redistribute it. The original recordings, TextGrids, complete 725-vowel dataset and individual review records remain outside the repository.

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

| Location | What it contains |
|---|---|
| [Paper](paper/) | Submitted PDF |
| [Data access](data/raw/README.md) and [processed sample](data/processed/) | Access restrictions and the GAB extract |
| [Preprocessing](code/preprocessing/) | Praat extraction, final adjudication, design checks and sample selection |
| [Analysis](code/analysis/) | R mixed models, Bayesian models, measurement checks and lexical controls |
| [Visualization](code/visualization/) | Frequency display and statistical figures |
| [Tables](results/tables/) and [figures](results/figures/) | Saved estimates, diagnostics and plots |
| [Software sources](docs/SOURCES.md) | References for the analysis tools |

## Design check without model fitting

From the repository root, use base R and a fresh output directory.

```sh
Rscript --vanilla code/analysis/01_preflight.R review/design --sample
```

The [preflight script](code/analysis/01_preflight.R) verifies the sample counts and writes design matrices and `GAB_rank.csv`. Adding origin and its interaction with position raises the rank from 19 to 21 with additive lexical-item indicators. With item-by-position indicators the rank remains 32. The design cannot distinguish lexical origin within a given item and position.

## Research workflow and reproducibility

The quick start checks the supplied extract and regenerates displays. The scripts below include estimation procedures. Re-running them requires the appropriate inputs and separate output directories.

1. **Annotation and extraction.** A research assistant annotated the recordings in Praat. The researcher reviewed and verified the annotations. The [extractor](code/preprocessing/01_extract_f0.py) uses native Praat 6.4.31 and Parselmouth 0.4.7. It requires private audio, historical exports, calibration and review files, and the environment variables `UNEME_PROJECT`, `UNEME_WORK` and `PRAAT_EXE`. See [acoustic dependencies](docs/acoustic-requirements.txt).
2. **Preparation and selection.** The [preparation script](code/preprocessing/02_prepare_dataset.py) applies adjudications and calls [design checks](code/preprocessing/design_checks.py) and [sample selection](code/preprocessing/select_sample.py). These steps require the earlier reviewed master tables, human decisions and cleaned TextGrids.
3. **Central mean F0.** After preflight, [02_models.R](code/analysis/02_models.R) fits models and estimates contrasts. [03_checks_and_summaries.R](code/analysis/03_checks_and_summaries.R) checks estimates and summarizes sensitivity. Both take the preflight output directory as their first argument. The sample branch covers GAB only. The all-speaker analyses and whole-vowel coverage check require additional inputs. See the [recorded R environment](docs/R_session.txt) and [saved contrasts](results/tables/phase7_selected_model_contrasts.csv).
4. **Measurement robustness.** The original Phase 12 scripts are described below. They use the same vowel identities as the central-mean analysis.
5. **Bayesian analyses.** [design15.py](code/analysis/bayesian/design15.py) prepares model inputs. Run [fit15.py](code/analysis/bayesian/fit15.py) before [summarize15.py](code/analysis/bayesian/summarize15.py). For likelihood sensitivity, [fit16.py](code/analysis/bayesian/fit16.py) has separate Gaussian (`gauss`) and Student-t runs, followed by [refine16.py](code/analysis/bayesian/refine16.py) and [post16.py](code/analysis/bayesian/post16.py). In sample mode, pass the repository root, a fresh family-specific output directory and `--sample`. Reuse that directory within each family. Scenario A uses 220 vowels. Scenario B omits three unresolved measurements. Scenario C needs private comparison measurements. The sample postprocessor compares against archived Phase 15 summaries. Use a separate Python 3.12 environment for each [dependency group](pyproject.toml). Install Bayesian dependencies with `python -m pip install --group bayesian`. The acoustic group pins different versions.
6. **Lexical controls.** The [control comparison](code/analysis/lexical_controls.py) depends on the Phase 11, 12C and 13 inventories. The [matched summaries](results/tables/matched_contrasts.csv) are available for inspection.

## Phase 12 midpoint analysis

The midpoint is the **50% time point**, the third of five measurements at 20%, 35%, 50%, 65% and 80% of vowel duration. The scripts convert each frequency to semitones relative to 1 Hz before selecting that point. The central 20–80% mean cannot recover the midpoint.

- [p12.R](code/analysis/phase12_analysis/p12.R) estimates midpoint, change and bend contrasts. It also checks sensitivity to the disputed measurements and to individual items and recordings.
- [reduced12.R](code/analysis/phase12_analysis/reduced12.R) checks simpler random-effects structures. For the GAB midpoint model, it retains the word-token intercept after the full model estimated zero lexical variance.

To inspect the original midpoint results without fitting models, filter [phase12_contrasts.csv](results/tables/phase12_contrasts.csv) to `sample=GAB`, `outcome=midpoint` and `run=full`. The saved estimates are +0.24 ST at S1 and −0.16 ST at S2. The full fit converged and was singular. The supplied contrast table contains the full fit and omission results. The reduced fit writes its own files.

### Authorized full replay only

Both original scripts require R, lme4 and lmerTest. The first argument is the private project root containing these files.

```text
phase7_models_v1/
  selected_model_contrasts.csv
  analysis_GAB.csv
  analysis_All_C.csv
  analysis_All_B.csv
provisional_full_v1/
  vowel_f0_wide.csv
  pitch_frames.csv
```

From the repository root, replace the example private path below. Both commands fit models. Give each a new output directory that does not already exist. An optional third argument specifies an R library directory.

```sh
Rscript --vanilla code/analysis/phase12_analysis/p12.R "/path/to/private/codex" "/path/to/private/replay/phase12"
Rscript --vanilla code/analysis/phase12_analysis/reduced12.R "/path/to/private/codex" "/path/to/private/replay/phase12_reduced"
```

The first run produces `contrasts.csv`, diagnostics, measurements and refit outputs. The second produces `reduced_contrasts.csv` and `reduced_diagnostics.csv`. Keep private outputs outside the shared repository when working with restricted inputs. Neither script has a 220-row-only mode.
