"""
The fink-model command.

    fink-model login                                   save your MLflow access token
    fink-model check ~/fink-client/ftransfer_ztf_...   check your preprocessing on your alerts
    fink-model publish my-model                        register the last run, start the build
    fink-model publish --run <run_id>                  publish this run instead
    fink-model status my-model                         versions, aliases, build state

check runs pre_processing() on the alerts exactly as in production, and stops
with the list of alerts that fail, or if it is too slow for the stream.
"""

import argparse
import sys

from fink_model import FinkModelError, check
from fink_model.registry import BUILD_ALIASES, PublishError, login, publish, status


def main():
    parser = argparse.ArgumentParser(prog="fink-model", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("login", help="save your MLflow username and access token")

    check_parser = commands.add_parser("check", help="check your preprocessing on your alerts")
    check_parser.add_argument("path", help="file or folder of alerts (.parquet, .avro, .jsonl)")
    check_parser.add_argument("--all", action="store_true", help="read every alert (default: 2000)")

    publish_parser = commands.add_parser("publish", help="register a run and start the build of its images")
    publish_parser.add_argument("model_name", nargs="?", help="publish the last finished run of this model")
    publish_parser.add_argument("--run", dest="run_id", help="publish this run instead")
    publish_parser.add_argument("--alias", default="release", choices=BUILD_ALIASES)

    status_parser = commands.add_parser("status", help="versions of a model and state of their build")
    status_parser.add_argument("model_name")

    args = parser.parse_args()
    try:
        if args.command == "login":
            login()
        elif args.command == "check":
            check(args.path, limit=None if args.all else 2000)
        elif args.command == "publish":
            publish(args.model_name, run_id=args.run_id, alias=args.alias)
        elif args.command == "status":
            status(args.model_name)
    except (FinkModelError, PublishError, FileNotFoundError, ValueError) as exc:
        sys.exit(f"\nNOT OK: {exc}")
