import argparse
import json
from pathlib import Path
from evalkit.runner import evaluate, regressions


def main() -> int:
    parser = argparse.ArgumentParser(description='Offline reference-based LLM evaluation')
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--k', type=int, default=3)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--tolerance', type=float, default=0.0)
    args = parser.parse_args()
    try:
        cases = json.loads(args.dataset.read_text(encoding='utf-8'))
        report = evaluate(cases, args.k)
        failures = regressions(report, json.loads(args.baseline.read_text(encoding='utf-8')), args.tolerance) if args.baseline else []
        report['regressions'] = failures
        args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report['aggregate'], indent=2))
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
