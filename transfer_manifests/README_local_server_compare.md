# Local/server manifest compare

This folder is for temporary CSV inventories used to reconcile the local copy
and the server copy before creating the first Git baseline commit.

## 1. Local manifest

Run this from the local project root:

```powershell
python scripts/build_file_manifest.py --profile source
```

The generated file will look like:

```text
transfer_manifests/manifest_source_<local-host>_<timestamp>.csv
```

## 2. Server manifest

Run this from the server project root:

```bash
cd ~/MY-AMHGCN
python scripts/build_file_manifest.py --profile source
```

Download the generated server CSV back into this local `transfer_manifests/`
folder.

## 3. Compare

Run this locally after both CSV files are present:

```powershell
python scripts/compare_file_manifests.py transfer_manifests/<local>.csv transfer_manifests/<server>.csv --output transfer_manifests/local_vs_server.diff.csv
```

Interpretation:

- `added`: exists only in the server manifest.
- `removed`: exists only in the local manifest.
- `modified`: same path, different content.
- `maybe_modified`: same size but timestamp differs and at least one hash was skipped.

After reviewing the diff, choose which side should win for each source file,
then create the first Git baseline commit.
