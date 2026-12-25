"""Command-line interface for managing and running the local BB-DOP / BB-POP instance."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from bbpop import checkpoint

from bbdop.instance import KNOWN_MODELS, configure_instance, instance_status, provision_instance
from bbdop.multigpu import parse_gpu_ids, run_sharded_forecast, run_worker


def build_parser() -> argparse.ArgumentParser:
	"""Construct the argument parser for bbdop-instance.

	Returns:
		Configured ArgumentParser with status, provision, and forecast subcommands.
	"""
	parser = argparse.ArgumentParser(prog="bbdop-instance", description="Manage the local BB-DOP and BB-POP instance.")
	parser.add_argument(
		"--root",
		type=Path,
		default=Path("instance"),
		help="Path to the isolated instance directory (default: ./instance).",
	)
	sub = parser.add_subparsers(dest="command", required=True)

	sub.add_parser("status", help="Print JSON status of local weights, demo stores, and forecasts.")

	prov = sub.add_parser("provision", help="Download and link checkpoints and demo stores into the instance.")
	prov.add_argument(
		"--models",
		default=",".join(KNOWN_MODELS),
		help="Comma-separated model names to fetch (default: bb-dop,bb-pop).",
	)
	prov.add_argument("--skip-demo", action="store_true", help="Skip downloading the demo observation stores.")

	fc = sub.add_parser("forecast", help="Run a global or CONUS regional forecast inside the instance.")
	fc.add_argument("--model", default="bb-dop", choices=KNOWN_MODELS, help="Model variant to run.")
	fc.add_argument("--init", default=checkpoint.DEMO_INIT, help="Initialization time (00, 06, 12, or 18 UTC).")
	fc.add_argument("--steps", type=int, default=2, help="Number of 6-hour steps (default: 2 = 12 hours).")
	fc.add_argument("--members", type=int, default=1, help="Number of ensemble members for bb-pop.")
	fc.add_argument("--seed", type=int, default=0, help="Random seed for ensemble noise.")
	fc.add_argument("--products", default="surface,upper", help="Comma-separated products to decode.")
	fc.add_argument("--region", choices=("global", "conus"), default="global", help="Spatial output domain.")
	fc.add_argument("--resolution", type=float, default=0.25, help="Regional grid resolution in degrees.")
	fc.add_argument("--chunk", type=int, default=2, help="Members decoded together per GPU (2 fits a 24 GB RTX 3090).")
	fc.add_argument("--gpus", default="0", help='Comma-separated GPU indices such as "0,1,2,3", or "cpu".')
	fc.add_argument("--stagger", type=float, default=3.0, help="Seconds between GPU worker launches.")
	fc.add_argument("--out", type=Path, default=None, help="Output directory (defaults to <root>/forecasts/<run>).")
	fc.add_argument(
		"--decode-interval-hours",
		type=int,
		default=6,
		help="Spacing of CONUS output times in hours (1 gives hourly output from +3 h).",
	)
	fc.add_argument("--write-fields", action="store_true", help="Write the 17-variable CONUS fields store.")
	fc.add_argument("--obs-root", type=Path, default=None, help="Observation stores directory (defaults to demo).")

	wk = sub.add_parser("shard-worker", help="Run one ensemble shard. Used by the multi-GPU forecast.")
	wk.add_argument("--model", required=True, help="Model name or checkpoint path.")
	wk.add_argument("--init", required=True, help="Initialization time.")
	wk.add_argument("--steps", type=int, required=True, help="Number of 6-hour steps.")
	wk.add_argument("--member-ids", required=True, help="Comma-separated global member indices.")
	wk.add_argument("--seed", type=int, default=0, help="Random seed for ensemble noise.")
	wk.add_argument("--chunk", type=int, default=2, help="Members decoded together.")
	wk.add_argument("--device", default="cuda:0", help="Torch device name.")
	wk.add_argument("--obs", required=True, help="Path to the observation stores.")
	wk.add_argument("--out-file", required=True, help="Path of the shard forecast file.")
	return parser


def main(argv: Sequence[str] | None = None) -> int:
	"""Run the bbdop-instance CLI command.

	Args:
		argv: Optional argument list. Uses sys.argv when None.

	Returns:
		Process exit code (0 on success).
	"""
	args = build_parser().parse_args(argv)
	root: Path = args.root

	if args.command == "status":
		print(json.dumps(instance_status(root), indent=2))
		return 0

	if args.command == "provision":
		models = tuple(m.strip() for m in args.models.split(",") if m.strip())
		result = provision_instance(root, models=models, include_demo=not args.skip_demo)
		print(json.dumps({k: str(v) for k, v in result.items()}, indent=2))
		return 0

	if args.command == "shard-worker":
		run_worker(
			args.model,
			args.obs,
			args.init,
			args.steps,
			parse_gpu_ids(args.member_ids),
			args.seed,
			args.chunk,
			args.device,
			args.out_file,
		)
		return 0

	paths = configure_instance(root)
	products = [p.strip() for p in args.products.split(",") if p.strip()]
	run_name = f"{args.model}_{args.init}_{args.region}"
	out_dir: Path = args.out if args.out is not None else paths.forecasts / run_name
	summary = run_sharded_forecast(
		args.model,
		str(args.obs_root if args.obs_root is not None else paths.demo_obs),
		args.init,
		args.steps,
		args.members,
		args.seed,
		args.chunk,
		args.gpus,
		args.stagger,
		out_dir,
		products,
		args.region,
		args.resolution,
		args.decode_interval_hours,
		args.write_fields,
	)
	print(json.dumps(summary, indent=2))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
