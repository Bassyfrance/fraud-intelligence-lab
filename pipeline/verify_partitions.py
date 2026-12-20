"""Create a local Stage 1 validation record from verified public reference hashes.

This is a local technical check, not the historical human approval.
"""
from .config import cli, sha256, load, dump, require, EXPECTED_HASH, RECORD_HASHES
from .checkpoints import Checkpoints
from . import stage1_split

def main():
    raw, root = cli(__doc__)
    s1 = root / "stage1"
    marker = load(s1 / "04_summary" / "_COMPLETE.json")
    require(marker["context"]["source_sha256"] == EXPECTED_HASH, "Unexpected source.")
    engine = Checkpoints(s1, marker["context"], stage1_split.FILES, stage1_split.DEPS)
    require(all(engine.verified(n) for n in stage1_split.NAMES), "Checkpoint verification failed.")
    validation = s1 / "03_validate" / "partition_validation.json"
    v = load(validation)
    require(v["partition_record_sha256"] == RECORD_HASHES
            and v["exact_parsed_row_content_match"] is True
            and v["row_counts_match"] is True, "Partition reference check failed.")
    record = {"status": "PASS", "source_sha256": EXPECTED_HASH,
              "partition_record_sha256": RECORD_HASHES, "partition_fingerprints_matched": 4,
              "reproduced_validation_sha256": sha256(validation),
              "scope": "Local public-reference partition verification; not historical human approval."}
    dest = root / "stage1_reproduction_validation.json"
    if dest.exists():
        require(load(dest) == record, "Existing validation differs; use a fresh output directory.")
    else:
        dump(dest, record)
    print("PASS: Four reference partition fingerprints verified.")

if __name__ == "__main__":
    main()
