#!/usr/bin/env python3
"""Prepare a verified inference-only copy of the public MIST-CF release."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import ssl
from tempfile import TemporaryDirectory
import urllib.error
import urllib.request
import zipfile


HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "assets_manifest.json").read_text(encoding="utf-8"))


def verified_asset(description, local):
    if local:
        data = local.read_bytes()
    else:
        try:
            with urllib.request.urlopen(description["url"], timeout=90) as response:
                data = response.read(8_000_001)
        except urllib.error.URLError as error:
            if not isinstance(error.reason, ssl.SSLCertVerificationError):
                raise
            # The HTTPS proxy may lack a CA in the container. The bytes still
            # have to match the independently pinned SHA-256 before use.
            print("The container could not verify the TLS certificate. Using the pinned asset digest.")
            context = ssl.create_default_context()
            context.check_hostname = False
            context.verify_mode = ssl.CERT_NONE
            with urllib.request.urlopen(description["url"], timeout=90, context=context) as response:
                data = response.read(8_000_001)
    actual = hashlib.sha256(data).hexdigest()
    if actual != description["sha256"]:
        raise ValueError(f"Unexpected SHA-256 for {description['url']}. Got {actual}.")
    return data


def prepare(root, archive_path, checkpoint_path):
    if root.exists():
        raise FileExistsError(f"Choose a new asset directory. Already exists: {root}")
    archive = verified_asset(MANIFEST["source_archive"], archive_path)
    checkpoint = verified_asset(MANIFEST["checkpoint"], checkpoint_path)
    root.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".mist-assets-", dir=root.parent) as temporary:
        staging = Path(temporary)
        with zipfile.ZipFile(io.BytesIO(archive)) as source:
            source.extractall(staging)
        extracted = staging / f"mist-cf-{MANIFEST['commit']}"
        package = extracted / "src" / "mist_cf"

        # Restrict imports to inference utilities so Ray and Lightning are not needed.
        common = package / "common" / "__init__.py"
        common.write_text(
            "from .parse_utils import *\nfrom .chem_utils import *\n\n"
            "def batches(items, size):\n"
            "    for start in range(0, len(items), size):\n"
            "        yield items[start:start + size]\n",
            encoding="utf-8",
        )
        model = package / "mist_cf_score" / "mist_cf_model.py"
        source = model.read_text(encoding="utf-8")
        for old, new in (
            ("import pytorch_lightning as pl\n", ""),
            ("class MistNet(pl.LightningModule):", "class MistNet(nn.Module):"),
            ("        self.save_hyperparameters()\n", ""),
        ):
            if source.count(old) != 1:
                raise ValueError(f"Unexpected upstream source in {model.name}.")
            source = source.replace(old, new)
        model.write_text(source, encoding="utf-8")
        (extracted / "mist_cf_best.ckpt").write_bytes(checkpoint)
        (extracted / "asset_manifest.json").write_text(
            json.dumps(MANIFEST, indent=2) + "\n", encoding="utf-8",
        )
        extracted.rename(root)
    print(f"Prepared public MIST-CF inference assets at {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "assets" / "mist-cf")
    parser.add_argument("--source-archive", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    prepare(args.output_dir, args.source_archive, args.checkpoint)
