"""Replay the seeded split to recover the canonical train/val/test assignment.

The cache was built with n_val=10 / n_test=10 per anatomy (that is why exactly 20
subjects per anatomy carry a cached mask), then the index labels were hand-patched
down to val=2 / test=1 for the 6-subject VJ016 benchmark. This script replays
`assign_splits` from scratch and checks whether it reproduces the patched labels,
which tells us whether we can trust it to restore the larger split.
"""
import argparse
import collections
import dataclasses
import json

from nextrt.cbct.config import Config
from nextrt.cbct.data.manifest import assign_splits, discover


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", default="configs/rrdb2d_abth_nongf.yaml")
    ap.add_argument("--val", type=int, default=10)
    ap.add_argument("--test", type=int, default=10)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    cfg.data = dataclasses.replace(cfg.data, anatomies=("AB", "TH", "HN"))
    entries = discover(cfg)
    print(f"discovered {len(entries)} subjects")

    old = json.load(open(cfg.index_path))["subjects"]
    old_split = {u: r["split"] for u, r in old.items()}

    # 1. Replay the *old* parameters; must reproduce the patched labels exactly
    #    (modulo the 8+9 subjects the patch demoted, which we cannot know).
    replay = {e["uid"]: e for e in assign_splits(
        dataclasses.replace(cfg, data=dataclasses.replace(
            cfg.data, n_val_per_anatomy=2, n_test_per_anatomy=1)), entries)}
    mismatch = [u for u, e in replay.items()
                if old_split.get(u) != e["split"]]
    print(f"replay with val=2/test=1 -> {len(mismatch)} label mismatches "
          f"out of {len(replay)}")
    for u in mismatch[:10]:
        print(f"   {u}: index={old_split.get(u)} replay={replay[u]['split']}")

    # 2. New split.
    new = {e["uid"]: e for e in assign_splits(
        dataclasses.replace(cfg, data=dataclasses.replace(
            cfg.data, n_val_per_anatomy=args.val,
            n_test_per_anatomy=args.test)), entries)}
    cnt = collections.Counter((e["anatomy"], e["split"]) for e in new.values())
    print("\nnew split counts:")
    for k in sorted(cnt):
        print(f"  {k} {cnt[k]}")

    keep = ("AB_2ABB011", "AB_2ABB037", "TH_2THB019", "TH_2THC095",
            "HN_2HNB060", "HN_2HNB106")
    print(f"\nbenchmark subjects stay in val: "
          f"{all(new[u]['split'] == 'val' for u in keep if u in new)}")
    nomask = [u for u, e in new.items()
              if e["split"] in ("val", "test") and not old[u].get("mask")]
    print(f"missing cached masks for new val/test: {len(nomask)}")

    if args.write:
        for u, e in new.items():
            old[u]["split"] = e["split"]
        idx = json.load(open(cfg.index_path))
        idx["subjects"] = old
        json.dump(idx, open(cfg.index_path, "w"))
        print(f"\nwrote {cfg.index_path}")
    else:
        print("\n(dry run; pass --write to apply)")


if __name__ == "__main__":
    main()
