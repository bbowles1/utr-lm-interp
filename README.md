# utr-lm-interp

Interpreting a fine-tuned UTR-LM model of 5'UTR mean ribosome load (MRL). This repo wraps functional code sourced from https://codeocean.com/capsule/4214075/tree/v1, which is a reproducible codebase from Chu et al (see full attribution at the end). Because the code-ocean example includes minimal reproducible examples and data, I preferred to download it directly instead of forking the [UTR-LM codebase](https://github.com/a96123155/UTR-LM).

This repository keeps only the code needed to run and interpret the model:

- `capsule-4214075/` — the reproducible Code Ocean capsule from the paper: the fine-tuned
  checkpoint, the patched `esm` package, the predictor, the Streamlit demo, and the reference data.
- `mrl_interp/` — the interpretation framework: in-silico mutagenesis, factor-isolated
  counterfactuals, Shapley attribution, matched nulls, reading-frame experiments, and mechanism cards.
- `SISS_model.pt` — the released fine-tuned weights (identical to `capsule-4214075/code/model.pt`).
- `pyproject.toml`, `uv.lock`, `.python-version` — the reproducible Python environment.
- `justfile` — the common commands.

The original UTR-LM training/model code is not included; `capsule-4214075/` is the maintained,
reproducible copy of what is needed to run the model. See `AGENTS.md` for the full project map,
design rules, and current status, and `token.md` for how the `[CLS]` representation is produced.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and [just](https://github.com/casey/just).

```bash
uv sync                 # or let `uv run` create the environment on first use

just test               # full suite: simulator + real checkpoint (torch, CPU/accelerator)
just test-fast          # simulator only, no torch (~18 s)
just self-check         # verify the wrapper reproduces the held-out model
just run-co              # score 5 held-out 5'UTRs and print a digest
just run-co --seq <UTR>  # score one sequence
just run-co-app          # Streamlit demo in a browser
```

`just run-co` writes to `capsule-4214075/results/utrlm_predictions.csv` unless `--out` is given.
The default device is CPU; pass `--device mps`, `--device cuda`, or `--device auto` to the CLI.

## Data

The reference datasets live under `capsule-4214075/data/` (Code Ocean mounts them at `/data`).
They are required by the real-model tests and by `just self-check`. `capsule-4214075/data/` and
`capsule-4214075/results/` are gitignored: they are large local reference data, not source.

## Interpretation

```bash
uv run python mrl_interp/examples/run_real_model.py --weights SISS_model.pt
```

`mrl_interp` separates *where the model looks* (ISM) from *why a change matters* (factor-isolated
counterfactuals with Shapley attribution and a residual). Predictions are model predictions, not
measurements of ribosome behaviour. IRES contributions are deliberately not scored because the
training library contains no IRES biology.

## Provenance

The model and capsule come from UTR-LM:

> Chu, Yanyi, et al. "A 5'UTR Language Model for Decoding Untranslated Regions of mRNA and Function
> Predictions." bioRxiv (2023). https://doi.org/10.1101/2023.10.11.561938

The original Code Ocean capsule is <https://codeocean.com/capsule/4214075/tree/v1>.
