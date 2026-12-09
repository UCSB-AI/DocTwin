#!/usr/bin/env python3
"""Pages where two generators rendered the same plan and both passed the OCR check.

    python3 eval/build_pair_set.py --setting F2 --generators flux2-klein,qwen-image-edit --report
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path


def load_logs(fakes: Path, setting: str, include_qc_failed: bool) -> dict[str, dict[str, dict]]:
    """generator -> {doctwin_id: row}, accepted rows only unless asked otherwise."""
    by_gen: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    logs = sorted((fakes / "renders").glob("*.jsonl"))
    if not logs:
        sys.exit(f"no render logs under {fakes / 'renders'}")
    for f in logs:
        for ln in f.open():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("setting") != setting:
                continue
            if r.get("status") != "ok" and not include_qc_failed:
                continue


            by_gen[r["generator"]][r["doctwin_id"]] = r
    return by_gen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fakes", default="doctwin_data/fakes")
    ap.add_argument("--setting", default="F2", choices=["F1", "F2", "F3"],
                    help="F2 is the single-edit splice — the setting both generators have covered")
    ap.add_argument("--generators", default="flux2-klein,qwen-image-edit",
                    help="two or more, comma-separated. The set is their INTERSECTION")
    ap.add_argument("--out", type=Path, default=None, help="write the page ids here")
    ap.add_argument("--include-qc-failed", action="store_true",
                    help="⚠️ a QC-failed render is a render whose edit did not land; including it "
                         "measures the QC gate, not the detector")
    ap.add_argument("--report", action="store_true", help="print the audit, write nothing")
    a = ap.parse_args()

    want = [g.strip() for g in a.generators.split(",") if g.strip()]
    if len(want) < 2:
        sys.exit("--generators needs at least two; a pair set of one generator is just that cell")
    by_gen = load_logs(Path(a.fakes), a.setting, a.include_qc_failed)
    missing = [g for g in want if g not in by_gen]
    if missing:
        sys.exit(f"no accepted {a.setting} rows for {', '.join(missing)}. "
                 f"Present: {', '.join(sorted(by_gen)) or 'none'}")

    print(f"\n=== {a.setting}: accepted renders per generator")
    for g in want:
        print(f"  {g:<20} {len(by_gen[g]):>6}")

    common = set(by_gen[want[0]])
    for g in want[1:]:
        common &= set(by_gen[g])


    ok, bad_plan, bad_box = [], [], []
    for d in sorted(common):
        rows = [by_gen[g][d] for g in want]
        if len({r["edit_plan_id"] for r in rows}) != 1:
            bad_plan.append(d)
        elif len({json.dumps(r.get("tampered_bboxes")) for r in rows}) != 1:
            bad_box.append(d)
        else:
            ok.append(d)

    print(f"\n=== the paired set")
    print(f"  intersection            {len(common):>6}")
    print(f"  same edit_plan_id + bbox {len(ok):>6}   ← the ablation set")
    if bad_plan or bad_box:
        print(f"  ⛔ DROPPED {len(bad_plan)} for a differing edit_plan_id and {len(bad_box)} for a "
              f"differing bbox.\n     Two generators rendering different plans for one page is not a "
              f"generator comparison; find out\n     which plan file each run read before using this "
              f"set. First few: {(bad_plan + bad_box)[:4]}")
    if not ok:
        sys.exit("the paired set is empty — no page has an accepted render from every generator")

    ref = by_gen[want[0]]
    print(f"\n=== what is held fixed, and what is not")
    corp = collections.Counter(ref[d]["source_dataset"] for d in ok)
    print(f"  corpora (paired, so identical on both sides): "
          + "  ".join(f"{k} {v}" for k, v in corp.most_common()))
    if len(corp) < 3:
        print(f"  ⚠️  only {len(corp)} corpus/corpora. Pairing controls corpus WITHIN the comparison, "
              f"but the\n      result is a statement about these corpora, not about the benchmark's "
              f"six.")
    n_edits = collections.Counter(ref[d]["n_edits"] for d in ok)
    print(f"  edits per page: " + "  ".join(f"{k}→{v}" for k, v in sorted(n_edits.items())))
    for g in want:
        w = collections.Counter(x.split(":")[0] for d in ok for x in (by_gen[g][d].get("warnings") or []))
        print(f"  {g:<20} warnings: " + ("  ".join(f"{k} {v}" for k, v in w.most_common(4)) or "none"))


    sizes = {g: sum(1 for d in ok if any(x.startswith("size_out_mismatch")
                                        for x in (by_gen[g][d].get("warnings") or [])))
             for g in want}
    if any(sizes.values()):
        worst = max(sizes, key=lambda g: sizes[g])
        print(f"\n  ⚠️  size_out_mismatch: " + "  ".join(f"{g} {n}/{len(ok)}" for g, n in sizes.items())
              + f"\n      {worst} resamples the edited band (it returns a fixed pixel budget whatever "
                f"goes in), so the\n      region's high-frequency content differs from its "
                f"surroundings by construction. A gap between\n      the two cells may be that round "
                f"trip rather than the synthesis — and it could make {worst}\n      EASIER to detect, "
                f"not harder. State it either way.")

    if a.report:
        print(f"\n(--report: nothing written. {len(ok)} pages would be the set.)")
        return 0
    if not a.out:
        sys.exit("give --out (or --report)")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(ok) + "\n")
    print(f"\nwrote {len(ok)} page ids -> {a.out}")
    print(f"  every arm in the ablation must be given THIS file: `--ids {a.out} --settings {a.setting}`.\n"
          f"  Two arms on two id sets is the thing the paired set exists to prevent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
