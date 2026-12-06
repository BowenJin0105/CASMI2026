# Formula prediction from CASMI 2026 spectra

Given the observed precursor m/z, adduct, and MS/MS peaks, this workflow outputs ranked neutral molecular formulas for each molecule. It uses no spectrum library or structure candidate database. The formula table is an input to structure generation. Kaggle evaluates ranked SMILES in `submission.csv`. [Official evaluation](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/evaluation)

The repository audit found an EDA notebook with the CASMI field layout and a generation plan. The formula stage reuses those field names and the same dataset directory. Training spectra have `inchikey14` and `molecular_formula`. Test spectra have `molecule_id` and `spectrum_id`. The validation command uses training labels only to group spectra and calculate recall.

## Backends

| Backend | Formula generation | Ranking |
| --- | --- | --- |
| `physical` | Solve elemental counts within each supported precursor's neutral-mass window and take the union per molecule | Combine precursor accuracy, intensity-weighted fragment evidence, and a soft elemental-composition prior |
| `mist-cf` | Use the same enumerated formulas | Add the public MIST-CF scores for supported positive-ion spectra. Use physical evidence for other spectra and for molecules without MIST-CF coverage |

Both paths support positive and negative precursor conversions with an explicit adduct table. The enumerator searches carbon-containing formulas with C, H, N, O, P, S, F, Cl, Br, I, and Si, with fixed per-element bounds in `chemistry.py`. The default permits three total atoms drawn from F, Cl, Br, I, and Si. Increase that cap with `--max-rare-atoms` for a wider search. Unknown adducts and polarity conflicts are recorded per molecule. Multiple precursor observations contribute separate mass windows so conflicting observations can still produce hypotheses. Fragment scoring assumes singly charged product ions and uses protonated or deprotonated fragments, with sodium and potassium retention also considered for the corresponding adducts.

MIST-CF supplies a formula scorer trained on public NPLIB1/CANOPUS spectra. Its upstream quick start uses SIRIUS for elemental decomposition, which this implementation replaces with the local enumerator. The adapter takes the model's native peak preprocessing and subformula scoring from a pinned upstream commit. It maps timsTOF to the checkpoint's unknown instrument category, uses a bounded shortlist, and skips formulas whose number of subformulas exceeds the configured memory bound. The asset manifest includes the source and weight digests and license information. The model's overlap with CASMI validation is unknown, and competition eligibility has not been established. [MIST-CF code and checkpoint documentation](https://github.com/samgoldman97/mist-cf/tree/71c820b43825e0b0a58680a3690f29a7352290f4) · [Public checkpoint record](https://zenodo.org/records/8151490) · [CASMI rules](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules)

## Run on Aqua

Run commands from the repository root. Data defaults to the sibling `../data`. Each invocation needs a new output directory. Use the Python executable for an environment with NumPy and DuckDB for the physical backend.

```bash
formula_python=/path/to/python
mqsub --no-email --bg -t 1 -m 8 --hours 2 -- \
  bash formula_prediction/run_formula.sh "$formula_python" \
  --split test --top-k 5 --output-dir formula_prediction/runs/test-physical
```

For the pretrained backend, use a Python 3.10 or 3.11 base interpreter with `venv` and `pip`. An existing PyTorch installation is reused. Setup prepares an isolated environment and checks the public source archive and checkpoint against pinned SHA-256 digests. Run the second command after setup completes.

```bash
torch_python=/path/to/python
mqsub --no-email --bg -t 1 -m 8 --hours 1 -- \
  bash formula_prediction/setup_mist.sh "$torch_python"

mqsub --no-email --bg -t 1 -m 8 --hours 3 -- \
  bash formula_prediction/run_formula.sh formula_prediction/.venv/bin/python \
  --backend mist-cf --split test --top-k 5 \
  --output-dir formula_prediction/runs/test-mist
```

The two prediction commands read only local files. The pretrained scorer runs on CPU by default. Fine-tuning is optional and should be decided from held-out formula recall.

## Validate before selecting a backend

Run both backends on the same fixed set of training identities. A known source such as `enveda-np-examples` gives a closer instrument and chemistry match to evaluation data. The command below selects up to 150 identities from that source with seed 42. Omit the source flag for a mixed-source sample. Use `--train-preview-rows 384 --limit 5` without a source flag for a small smoke test.

```bash
mqsub --no-email --bg -t 1 -m 8 --hours 3 -- \
  bash formula_prediction/run_formula.sh formula_prediction/.venv/bin/python \
  --backend mist-cf --split validation --validation-source enveda-np-examples \
  --seed 42 --limit 150 --top-k 5 \
  --output-dir formula_prediction/runs/val-np-mist
```

Change `--backend` and the output path for the physical comparison. The report includes mass-only, final top-k, and enumeration recall. Enumeration recall includes the entire feasible formula set. Compare mass windows with `--mass-ppm` and ranking weights with `--fragment-weight`, `--prior-weight`, and `--mist-weight` on development data. The composition prior favours less elaborate heteroatom combinations and can be removed with `--prior-weight 0`. These scores are uncalibrated. A non-empty result only establishes that some formulas satisfied the search constraints.

## Outputs

- `ranked_formulas.tsv` has one row per ranked hypothesis, with exact mass, precursor error, scoring components, and the spectrum IDs supporting its mass.
- `molecules.tsv` includes all processed molecules, even if no formula was available. Validation rows include the true formula and its rank when available.
- `summary.json` records coverage, settings, runtime, and validation recall where labels exist.

Raw inputs, downloaded models, and run outputs stay outside tracked source files.

## Local smoke results

Both backends generated predictions on three molecules from the supplied test example. On a bounded development check of eight labelled molecules sampled from the first 64 `enveda-np-examples` spectra, both backends included all eight true formulas in the top five. The physical backend ranked seven first and MIST-CF ranked six first. This small development check informed the implementation. Use a separate validation sample to estimate accuracy and select the backend.
