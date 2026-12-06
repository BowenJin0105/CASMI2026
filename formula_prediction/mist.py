"""Use the verified public MIST-CF checkpoint to rerank compatible formulas."""

import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from chemistry import formula_text


ADDUCT_MAP = {
    "[M+H]+": "[M+H]+",
    "[M+NH4]+": "[M+H3N+H]+",
    "[M+Na]+": "[M+Na]+",
    "[M+K]+": "[M+K]+",
    "[M-H2O+H]+": "[M-H2O+H]+",
    "[M-2H2O+H]+": "[M-H4O2+H]+",
    "[M]+": "[M]+",
}
BATCH_SIZE = 32
MAX_SUBFORMULAS = 200_000


class MistScorer:
    """Run native MIST-CF peak preprocessing, subformula assignment and scoring."""

    def __init__(self, asset_dir, device):
        import pandas as pd
        import torch

        manifest = json.loads(Path(__file__).with_name("assets_manifest.json").read_text(encoding="utf-8"))
        checkpoint = asset_dir / "mist_cf_best.ckpt"
        if not checkpoint.is_file() or not (asset_dir / "src" / "mist_cf").is_dir():
            raise FileNotFoundError("Prepare the public MIST-CF assets with prepare_mist.py first.")
        self.checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if self.checkpoint_sha256 != manifest["checkpoint"]["sha256"]:
            raise ValueError("The MIST-CF checkpoint SHA-256 does not match the public release.")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch cannot access a GPU.")
        if device == "cpu":
            torch.set_num_threads(1)

        sys.path.insert(0, str((asset_dir / "src").resolve()))
        from mist_cf import common
        from mist_cf.mist_cf_score import mist_cf_data, mist_cf_model

        contents = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = mist_cf_model.MistNet(**contents["hyper_parameters"])
        model.load_state_dict(contents["state_dict"], strict=True)
        self.model = model.eval().to(device)
        self.common = common
        self.dataset = mist_cf_data.PredDataset
        self.device = device
        self.pd = pd
        self.torch = torch

    def supports(self, spectrum):
        return spectrum.adduct.charge == 1 and spectrum.adduct_name in ADDUCT_MAP

    def rank(self, spectrum, candidates, shortlist):
        if not len(shortlist):
            return []
        instrument = spectrum.instrument
        if instrument not in self.common.instrument_to_type:
            if "orbitrap" in instrument.lower():
                instrument = "Orbitrap (LCMS)"
            else:
                instrument = "Unknown (LCMS)"
        ion = ADDUCT_MAP[spectrum.adduct_name]
        peaks = self.common.merge_spec_tuples(
            [np.column_stack((spectrum.mz, spectrum.intensity))], parent_mass=spectrum.precursor,
        )
        peaks = self.common.max_thresh_spec(peaks, max_peaks=self.model.max_subpeak, inten_thresh=0.003)
        if not len(peaks):
            return []

        entries = {}
        for index in shortlist:
            counts = candidates[index]
            if math.prod(int(count) + 1 for count in counts) <= MAX_SUBFORMULAS:
                entries[formula_text(counts)] = int(index)
        if not entries:
            return []

        jobs = [
            dict(spec_name="query", spec=peaks, form=form, ion_type=ion,
                 mass_diff_type="ppm", mass_diff_thresh=self.common.get_instr_tol(instrument))
            for form in entries
        ]
        scores = {}
        with TemporaryDirectory(prefix="casmi-mist-") as directory:
            self.common.assign_single_spec("query", jobs, Path(directory))
            # Each dataset item batches up to 256 formulas. Pass smaller groups to
            # the native collator so the transformer's pairwise tensors stay bounded.
            forms = list(entries)
            with self.torch.inference_mode():
                for start in range(0, len(forms), BATCH_SIZE):
                    selected = forms[start:start + BATCH_SIZE]
                    frame = self.pd.DataFrame(
                        dict(spec="query", cand_form=selected, cand_ion=ion,
                             instrument=instrument, parentmass=spectrum.precursor)
                    )
                    dataset = self.dataset(
                        frame, subform_dir=directory, max_subpeak=self.model.max_subpeak,
                        ablate_cls_error=not self.model.cls_mass_diff,
                    )
                    batch = self.dataset.collate_fn([dataset[0]])
                    feature_names = (
                        "num_peaks", "types", "form_vec", "ion_vec",
                        "instrument_vec", "intens", "rel_mass_diffs",
                    )
                    values = self.model(*(batch[key].to(self.device) for key in feature_names))
                    for formula, value in zip(batch["str_forms"], values.flatten().tolist()):
                        if math.isfinite(value):
                            scores[entries[formula]] = value
        return sorted(scores, key=lambda index: (-scores[index], index))
