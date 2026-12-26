#!/usr/bin/env python3
"""Convert Darshan parser output into CSV and standardized JSON."""

import csv
import json
import re
import sys
from pathlib import Path
from datetime import datetime, timezone


def parse_report(report_path, output_dir, metadata=None):
    report_path = Path(report_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    text = report_path.read_text(errors="replace")
    rows = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        fields = re.split(r"\t+|\s{2,}", stripped)
        rows.append({
            "section": fields[0] if fields else "unknown",
            "raw_line": stripped,
        })

    csv_path = output_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["section", "raw_line"])
        writer.writeheader()
        writer.writerows(rows)

    result = {
        "schema_version": "1.0",
        "tool": "darshan",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_report": str(report_path),
        "metadata": metadata or {},
        "metrics": rows,
        "metric_row_count": len(rows),
        "outputs": {"csv": str(csv_path)},
    }

    json_path = output_dir / "metrics.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"Parsed report: {report_path}")
    print(f"Metric rows:   {len(rows)}")
    print(f"CSV:           {csv_path}")
    print(f"JSON:          {json_path}")

    return result


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(
            "Usage: python3 darshan_parser.py REPORT.txt OUTPUT_DIRECTORY",
            file=sys.stderr,
        )
        sys.exit(2)

    parse_report(sys.argv[1], sys.argv[2])
