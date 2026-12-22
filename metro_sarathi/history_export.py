"""Export minute means from the local history database for forecasting."""
import argparse
from contextlib import closing
import csv
from datetime import datetime, timezone
from pathlib import Path
import sqlite3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", default="runs/core.sqlite3")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if not Path(a.db).is_file():
        raise FileNotFoundError(a.db)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(a.db)) as db, out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "station", "zone", "count", "headway"])
        for station, zone, minute, count, headway in db.execute("""
            SELECT station, zone, CAST(epoch/60 AS INTEGER), AVG(count), AVG(json_extract(payload, '$.headway'))
            FROM events GROUP BY station, zone, CAST(epoch/60 AS INTEGER)
            ORDER BY CAST(epoch/60 AS INTEGER)
        """):
            w.writerow([datetime.fromtimestamp(minute*60, timezone.utc).isoformat(), station, zone, count, headway])
    print("Wrote", out)


if __name__ == "__main__":
    main()
