"""Run every config in configs/ through the CLI pipeline and tabulate the metrics.

Usage: python experiments/benchmarks.py
"""

from __future__ import annotations

import pandas as pd
from _common import RESULTS, ROOT

from optics.io import load_config
from optics.simulate import run


def main() -> None:
    rows = []
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        cfg = load_config(path)
        res = run(cfg, RESULTS / cfg["name"], plots=True, save_field=True)
        m = res["metrics"]
        m["config"] = path.name
        m["fresnel_fft_chirp_ok"] = res["sampling"]["fresnel_fft_chirp_ok"]
        rows.append(m)
        print(f"{path.name:28s} done ({m['runtime_s']:.3f} s)")
    df = pd.DataFrame(rows)
    cols = ["config", "method"] + [c for c in df.columns if c not in ("config", "method", "name")]
    df[cols].to_csv(RESULTS / "benchmarks.csv", index=False)
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(df[cols].T.to_string())


if __name__ == "__main__":
    main()
