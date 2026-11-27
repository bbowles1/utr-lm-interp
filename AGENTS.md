# AGENTS.md

Guidance for AI coding agents (and humans) working on `mrl_interp`.

## Project goal

Make a fine-tuned UTR-LM mean-ribosome-load (MRL) predictor interpretable to a researcher. Given a
baseline 5'UTR and a variant, answer: **what is driving the change in predicted MRL?** Candidate
drivers: secondary structure, reading-frame/uORF changes, start-codon context, base composition, and
(in principle) IRES disruption.

The framework separates two questions:

1. **Where does the model look?** In-silico mutagenesis (ISM), single and pairwise (`attribution.py`).
2. **Why does a change matter?** Factor-isolated counterfactuals with Shapley attribution and a
   residual for what the factor library cannot explain (`decompose.py`).

Success means a per-variant mechanism card (`card.py`) a biologist can read, with honest flags when
the answer is unreliable. It does not mean maximizing any single score.

## The model being interpreted

- UTR-LM (`a96123155/UTR-LM`): ESM-2-style transformer, 6 layers, 16 heads, 128-d, pretrained with MLM
  plus MFE/secondary-structure targets, then fine-tuned for MRL on the Sample et al. eGFP library
  (GSM3130435, random 50-nt 5'UTRs).
- Prediction is read from the `<cls>` embedding of the last layer, through a small MLP head.
- Only one fine-tuned checkpoint is available: `SISS_model.pt` (fold 0, epoch 190). The pretrained
  `.pkl` files are language models, not MRL predictors.
- Tokenizer alphabet is **ACGT (DNA)**, not U. Inputs are fixed **50-mers**.

## Repository map

| Path | Purpose |
|---|---|
| `seq.py` | Sequence utilities (DNA alphabet, edits, hamming) |
| `factors/` | One class per mechanistic factor: `annotate`, `footprint`, and (discrete factors) `transfer` |
| `decompose.py` | Coalition counterfactuals, Shapley values, residual, flags |
| `attribution.py` | ISM, pairwise epistasis, region tracks, factor-footprint overlap |
| `nulls.py` | Matched-null controls (size-matched, structure-matched) |
| `frame.py` | Length-neutral indel experiments for reading frame |
| `card.py` | Mechanism card rendering |
| `predictor.py` | Predictor interface, cache, ensemble |
| `utrlm.py` | Wrapper for the real model, mirroring the MJ5 notebook |
| `sim.py` | Simulated predictor with planted mechanisms, for tests |
| `selfcheck.py` | Verifies the wrapper reproduces the real model |

## Commands

```
just test                                        # all tests (~20 s; capsule tests need torch)
just test-fast                                   # simulator only, no torch (~17 s)
uv run pytest mrl_interp/tests -q                # same as `just test`, for extra flags
uv run python -m mrl_interp.selfcheck --weights SISS_model.pt --csv <4.1_test csv>
uv run python mrl_interp/examples/run_real_model.py --weights SISS_model.pt
just run-co                                      # headless capsule example, prints a digest
just run-co --seq <UTR> --limit 10               # extra args go to predict_cli.py
just run-co --device mps --limit 1024            # MPS only pays off for large batches
just run-co-app                                  # Streamlit demo (browser)
```

Dependencies: numpy, ViennaRNA (`pip install ViennaRNA`), pytest (dev group). `torch` and the
patched `esm` (the copy in `capsule-4214075/code/esm`) are needed for `utrlm.py`, the capsule
predictor, and their tests. Working through `uv run` uses the versions in `uv.lock`.

## Running the predictor (read this before producing numbers)

`capsule-4214075/` ships the fine-tuned checkpoint (`code/model.pt`, the same weights as
`SISS_model.pt`) and the patched `esm` package. `mrl_interp` does not depend on the capsule; the two
wrappers are independent and are tested against each other.

```
just run-co                                      # 5 held-out 4.1_test sequences, CPU, prints a digest
just run-co --seq <UTR>                          # one sequence
just run-co --fasta my_utrs.fasta --limit 100    # FASTA, any length, AGCT or ACGU
just run-co --csv library.csv --column utr       # any CSV with a sequence column
just run-co --strict ...                         # require exactly 50 nt instead
just run-co --device mps --limit 1024            # Apple Metal, large batches
just run-co --device cuda --limit 50000          # CUDA host
just run-co --device auto ...                    # CUDA if present, else CPU
just run-co-app                                  # Streamlit UI in a browser
```

Rules:

- **Any input length is fine.** `utrlm_model.to_model_input` keeps the last 50 nt and left-pads
  shorter sequences with `<pad>`, reproducing the authors' `utr_50` column (verified on all 15,555
  VaryLength rows). Do not invent another truncation or padding scheme.
- **Ambiguous bases are skipped, not guessed.** `N`, `R`, `Y`, … drop the record with a message on
  stderr. If a run reports skipped rows, report them; don't present the surviving n as the requested n.
- **The device defaults to CPU on purpose.** `auto` means CUDA-or-CPU and never selects MPS. MPS is
  slower than CPU below a few hundred sequences and only ~1.5x faster above that. State the device
  with any reported numbers, and never compare digests across devices: CPU and MPS agree to ~1e-6,
  not bitwise.
- **Output overwrites by default** at `capsule-4214075/results/utrlm_predictions.csv`; pass `--out`
  to keep a run.
- **Do not re-enable attention weights** in `predict()` unless attention maps are wanted. The MRL
  head reads only the `<cls>` embedding, so `contacts=True` costs time for nothing; predictions are
  identical either way.
- **These are model predictions, not measurements.** The checkpoint was fine-tuned on random 50-nt
  5'UTRs; see "Things not to do" below.

## Tests

| File | Covers |
|---|---|
| `test_framework.py` | Simulator with planted mechanisms; no torch needed |
| `test_capsule_convention.py` | `to_model_input` reproduces the authors' `utr_50` (truncate/pad, U→T, reject non-ACGT) |
| `test_capsule_publication.py` | Reference predictions from the released weights; capsule vs `mrl_interp.utrlm`; published train r² = 0.915; held-out floors on `4.1_test` |
| `test_capsule_device_equivalence.py` | CPU vs CUDA/MPS agreement, row order for padded inputs, attention-weight invariance, device resolution |

The capsule tests skip (never fail) when torch, the patched `esm`, the checkpoints, or the data are
missing. `test_capsule_publication.py` is the guard that the checkpoint, head, tokenizer and length
handling still produce the published model: if it fails, suspect the pipeline before the thresholds.

## Current status (be accurate about this)

- Tested on the simulator: factors, ISM, decomposition, nulls, frame scan, card.
- **`utrlm.py` has now been executed**: it loads `SISS_model.pt` and agrees with the capsule
  predictor to ~1e-6 (`test_capsule_publication.py`). On a new machine, `selfcheck` is still the
  authority for the held-out check.
- **The real checkpoint is verified mechanically, not mechanistically.** The tests cover loading,
  the 50-nt length convention, input ordering, device equivalence, the published training fit, and
  held-out fit floors. They say nothing about whether ISM/Shapley attributions are meaningful.
- The simulator is additive in the library's factors, so recovery there is a best case; do not carry
  those recovery rates over to the real model.

## Design rules

- **Predictor interface:** anything callable as `predictor(list_of_seqs) -> 1-D array`. Keep new code
  against this interface so the simulator, the real model, and ensembles are interchangeable.
- **New factors:** implement `Factor` (`annotate`, `footprint`) and add to `default_factors()`.
  Discrete factors need a `transfer(seq, variant)`; continuous ones are handled by the compensating
  search. Mark `protects_sites = True` if the search must not edit the factor's positions. Factor
  order in `default_factors()` is the canonical transfer order.
- **Identity must hold:** `sum(phi) + residual == total` exactly. Any change to `decompose.py` needs a
  test that this still holds.
- **Validate against planted truth first.** New analyses should be shown to recover effects planted in
  `SimulatedPredictor` before being trusted on the real model. When a test fails, check whether the
  model or the test is wrong; several early failures here were wrong test assumptions.
- **Fixed length.** The model was trained on 50-mers. Indel experiments must be length-neutral pairs.
- **Capsule inputs.** `capsule-4214075/code/utrlm_model.py:to_model_input` reproduces the authors'
  `utr_50` convention for arbitrary-length 5'UTRs: keep the last 50 nt, left-pad shorter sequences
  with `<pad>`. Verified byte-identical to their `utr_50` column on all 15,555 VaryLength rows.

## Things not to do

- Do not score or report an **IRES** contribution. The training library has no IRES biology; the card
  states this deliberately.
- Do not present attributions as measurements of ribosome behavior. They describe the model.
- Do not use the notebook's r2 = 0.915 as a performance figure: it was computed on the training file.
  Use the `4.1_test` file for held-out checks.
- Do not silently ignore load mismatches when loading pretrained checkpoints (the notebook uses
  `strict=False`).
- Do not edit the user's original data or weight files; work on copies.

## Open work, roughly in priority order

1. Run `selfcheck`, then `run_real_model.py` on a variant with a known uATG effect; review the card.
2. Validate on known biology with the real model: uATGs and strong 5'-proximal structure should lower
   MRL, a good -3 purine should raise it.
3. Probing: linear probes of hidden states for MFE, paired state, uATG presence and frame, comparing
   pretrained and fine-tuned checkpoints layer by layer.
4. Causal tests: activation patching along probe directions; head ablation (96 heads is cheap).
5. Out-of-distribution flag for counterfactual sequences.
6. Ensemble spread: fine-tune additional checkpoints, or add MC dropout, via `EnsemblePredictor`.
7. Optional: sparse autoencoder on activations to find factors not in the library.
