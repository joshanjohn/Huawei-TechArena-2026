"""Stream raw CSVs into compact Parquet.

Each raw file becomes two tables:
  * events_<split>.parquet     one row per event (user, time, history, parsed as lists)
  * cands_<split>.parquet      one row per candidate (rowid, event_id, item_id, pos, [clicked])
`pos` is the 0-based order of the candidate inside its event in the raw file, kept only so the
audit can test whether row order leaks the label. Raw files are never modified.
"""
import sys
from pathlib import Path

import polars as pl
import pyarrow.csv as pacsv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "interim"

STR_COLS = ["rowid", "event_id", "user_id", "item_id", "history_item_ids", "history_timestamps"]


def ingest(split: str, path: Path, block_mb: int = 256):
    OUT.mkdir(parents=True, exist_ok=True)
    opts = pacsv.ConvertOptions(column_types={c: "string" for c in STR_COLS})
    reader = pacsv.open_csv(path, read_options=pacsv.ReadOptions(block_size=block_mb << 20),
                            convert_options=opts)
    ev_parts, cand_parts = [], []
    n = 0
    for batch in reader:
        df = pl.from_arrow(batch)
        df = df.with_columns(pl.int_range(n, n + df.height, dtype=pl.Int64).alias("raw_idx"))
        n += df.height
        cand_cols = ["rowid", "event_id", "item_id", "raw_idx"] + (["clicked"] if "clicked" in df.columns else [])
        cand_parts.append(df.select(cand_cols).with_columns(pl.col("clicked").cast(pl.Int8)
                                                            if "clicked" in df.columns else pl.lit(None)))
        ev = (df.unique("event_id", keep="first", maintain_order=True)
                .select("event_id", "user_id", "timestamp", "time_bucket", "day_type",
                        "history_item_ids", "history_timestamps"))
        ev = ev.with_columns(
            pl.col("history_item_ids").str.json_decode(pl.List(pl.String)),
            pl.col("history_timestamps").str.json_decode(pl.List(pl.Int64)),
        )
        ev_parts.append(ev)
        print(f"  {split}: {n:,} rows", file=sys.stderr, flush=True)
    cands = pl.concat(cand_parts)
    if "clicked" not in cands.columns or cands["clicked"].null_count() == cands.height:
        cands = cands.drop([c for c in cands.columns if c in ("clicked", "literal")])
    cands = cands.drop([c for c in cands.columns if c == "literal"])
    # position of candidate within its event (raw file order)
    cands = cands.with_columns((pl.col("raw_idx") - pl.col("raw_idx").min().over("event_id")).cast(pl.Int8).alias("pos"))
    events = pl.concat(ev_parts).unique("event_id", keep="first", maintain_order=True)
    cands.write_parquet(OUT / f"cands_{split}.parquet")
    events.write_parquet(OUT / f"events_{split}.parquet")
    print(f"{split}: {cands.height:,} candidates, {events.height:,} events", file=sys.stderr)


if __name__ == "__main__":
    which = sys.argv[1:] or ["evaluation", "train"]
    for s in which:
        ingest(s, ROOT / f"{s}.csv")
