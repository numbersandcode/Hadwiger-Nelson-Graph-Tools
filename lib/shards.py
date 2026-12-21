"""Check coverage reported by a homogeneous set of native shard receipts."""

import json
from pathlib import Path
import re


def unique_fields(items):
    row = {}
    for key, value in items:
        if key in row:
            raise ValueError(f"duplicate receipt field {key}")
        row[key] = value
    return row


def audit(paths):
    identity = None
    intervals = []
    for path in paths:
        row = json.loads(Path(path).read_text(encoding="utf8"), object_pairs_hook=unique_fields)
        if not isinstance(row, dict) or row.get("format") != "fabshard-v1":
            raise ValueError(f"{path} is not a fabshard-v1 receipt")
        if row.get("status") != "SHARD_UNSAT" or row.get("stopped_early") is not False:
            raise ValueError(f"unfinished or inapplicable shard in {path}")

        def count(key):
            value = row.get(key)
            if type(value) is not int or not 0 <= value < 2**64:
                raise ValueError(f"invalid {key} in {path}")
            return value

        graph, manifest = row.get("graph_sig"), row.get("manifest_hash")
        for value in (graph, manifest):
            if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{16}", value) or not int(value, 16):
                raise ValueError(f"missing graph or manifest fingerprint in {path}")
        total = count("total_jobs")
        mode = row.get("mode")
        modulus = count("shard_total")
        group = graph, manifest, total, mode, modulus
        if identity is not None and identity != group:
            raise ValueError(f"inconsistent graph, manifest or partition in {path}")
        identity = group

        if mode == "modulo" and modulus:
            lo, hi = count("slice_lo"), count("slice_hi") + 1
            if not lo < hi <= modulus:
                raise ValueError(f"invalid residues in {path}")
            # A final incomplete period contains only the first remainder residues.
            cycles, remainder = divmod(total, modulus)
            size = cycles * (hi - lo) + max(0, min(hi, remainder) - lo)
            end = min(total, modulus)
            hi = min(hi, end)
        elif mode == "range":
            lo, hi = count("range_begin"), count("range_end")
            if not lo < hi <= total:
                raise ValueError(f"invalid range in {path}")
            size, end = hi - lo, total
        else:
            raise ValueError(f"invalid shard selector in {path}")
        if not size or count("assigned_jobs") != size or count("closed_jobs") != size:
            raise ValueError(f"wrong job count in {path}")
        intervals.append((lo, hi))

    if not intervals:
        raise ValueError("no receipts")
    cursor = 0
    for lo, hi in sorted(intervals):
        if lo != cursor:
            raise ValueError(f"gap or overlap at position {cursor}")
        cursor = hi
    if cursor != end:
        raise ValueError(f"incomplete coverage through position {cursor}")
    return dict(graph_sig=graph, manifest_hash=manifest, total_jobs=total, receipts=len(intervals))


def merge_shards(args):
    result = audit(args.receipts)
    print("Complete reported coverage. No proof checked.")
    print(json.dumps(result, sort_keys=True))
