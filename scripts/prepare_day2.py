"""Explicit pinned source download and frozen manifest preparation."""
import argparse
from laya_gateway.evaluation.prepare import prepare


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--offline', action='store_true', help='rebuild from existing snapshots without downloading')
    parser.add_argument('--previous', help='earlier manifest whose prompt IDs and splits must be unchanged')
    args = parser.parse_args()
    prepare(offline=args.offline, previous=args.previous)
