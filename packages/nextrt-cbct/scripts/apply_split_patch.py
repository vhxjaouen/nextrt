"""Apply a uid->split patch to a cache index (split field only, paths untouched)."""
import argparse
import collections
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", required=True, help="JSON {uid: split}")
    ap.add_argument("--index", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    patch = json.load(open(args.patch))
    idx = json.load(open(args.index))
    subs = idx["subjects"]

    missing = [u for u in patch if u not in subs]
    changed = collections.Counter()
    for u, sp in patch.items():
        if u in subs and subs[u]["split"] != sp:
            changed[(subs[u]["split"], sp)] += 1
            subs[u]["split"] = sp

    print(f"{args.index}: {len(subs)} subjects, {len(patch)} in patch, "
          f"{len(missing)} missing")
    for (a, b), n in sorted(changed.items()):
        print(f"   {a} -> {b}: {n}")

    # sanity: new val subjects must have a cached mask, else masked metrics break
    nomask = [u for u, r in subs.items()
              if r["split"] in ("val", "test") and not r.get("mask")]
    if nomask:
        raise SystemExit(f"ERROR: {len(nomask)} val/test subjects lack a cached "
                         f"mask, e.g. {nomask[:5]}")

    if args.dry_run:
        print("   (dry run, not written)")
        return
    json.dump(idx, open(args.index, "w"))
    print(f"   written")


if __name__ == "__main__":
    main()
