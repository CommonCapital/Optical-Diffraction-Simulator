"""Command-line interface.

``python -m optics --config configs/circle.yaml``  run one configured simulation
``python -m optics --validate``                     run the analytic validation suite
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .io import load_config
from .simulate import run


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="optics", description="Scalar diffraction simulator")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", help="YAML configuration file")
    mode.add_argument(
        "--validate",
        action="store_true",
        help="run the analytic validation suite and exit (non-zero on failure)",
    )
    ap.add_argument("--out", help="output directory (default: results/<config name>)")
    ap.add_argument("--no-plots", action="store_true", help="skip figures")
    ap.add_argument("--no-field", action="store_true", help="skip field.h5")
    args = ap.parse_args(argv)

    if args.validate:
        from .validation import run_validation

        results = run_validation()
        for r in results:
            mark = "PASS" if r.passed else "FAIL"
            print(f"{mark}  {r.name:30s} {r.metric:24s} {r.value:.2e} (tol {r.tolerance:.0e})")
        n = sum(r.passed for r in results)
        print(f"{n}/{len(results)} checks passed")
        return 0 if n == len(results) else 1

    cfg = load_config(args.config)
    out = Path(args.out) if args.out else Path("results") / cfg.get("name", Path(args.config).stem)
    res = run(cfg, out, plots=not args.no_plots, save_field=not args.no_field)
    print(f"wrote {out}/")
    for k, v in res["metrics"].items():
        print(f"  {k:28s} {v:.6g}" if isinstance(v, float) else f"  {k:28s} {v}")
    s = res["sampling"]
    if not (s["fresnel_fft_chirp_ok"] or s["angular_spectrum_chirp_ok"]):
        print("  warning: neither FFT chirp condition is met")
    if res["metrics"]["method"] == "fraunhofer_fft" and s.get("far_field") is False:
        print("  warning: Fresnel number >= 0.1, Fraunhofer approximation is questionable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
