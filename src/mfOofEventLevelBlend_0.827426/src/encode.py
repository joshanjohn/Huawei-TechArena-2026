"""Map string IDs to dense int32 codes and merge train + evaluation into one encoded store.

Outputs (data/interim):
  enc_events.parquet  event_idx, user, ts, is_eval, hist_items list[i32], hist_ts list[i64]
  enc_cands.parquet   event_idx, item, clicked (null for eval), rowid (string)
  maps_user.parquet / maps_item.parquet
"""
import polars as pl

from common import INTERIM, Timer


def main():
    with Timer("load"):
        et = pl.read_parquet(INTERIM / "events_train.parquet").with_columns(pl.lit(False).alias("is_eval"))
        ee = pl.read_parquet(INTERIM / "events_evaluation.parquet").with_columns(pl.lit(True).alias("is_eval"))
        ct = pl.read_parquet(INTERIM / "cands_train.parquet", columns=["rowid", "event_id", "item_id", "clicked"])
        ce = pl.read_parquet(INTERIM / "cands_evaluation.parquet", columns=["rowid", "event_id", "item_id"])
    ev = pl.concat([et, ee], how="vertical")
    del et, ee
    cands = pl.concat([ct, ce.with_columns(pl.lit(None, pl.Int8).alias("clicked"))], how="vertical")
    del ct, ce

    with Timer("maps"):
        users = ev.select(pl.col("user_id").unique().sort())
        users = users.with_columns(pl.int_range(pl.len(), dtype=pl.Int32).alias("user"))
        items = pl.concat([cands.select("item_id"),
                           ev.select(pl.col("history_item_ids").explode().alias("item_id"))]).drop_nulls().unique().sort("item_id")
        items = items.with_columns(pl.int_range(pl.len(), dtype=pl.Int32).alias("item"))
        ev = ev.sort("timestamp", "event_id").with_columns(pl.int_range(pl.len(), dtype=pl.Int32).alias("event_idx"))
        evmap = ev.select("event_id", "event_idx")

    with Timer("histories"):
        h = (ev.select("event_idx", pl.col("history_item_ids").alias("item_id"))
               .with_columns(pl.int_ranges(pl.col("item_id").list.len()).alias("k"))
               .explode("item_id", "k").drop_nulls("item_id")
               .join(items, on="item_id").sort("event_idx", "k")
               .group_by("event_idx", maintain_order=True).agg(pl.col("item").alias("hist_items")))
        out_ev = (ev.join(users, on="user_id")
                    .join(h, on="event_idx", how="left")
                    .select("event_idx", "user", pl.col("timestamp").alias("ts"), "is_eval",
                            pl.col("hist_items").fill_null(pl.lit([], pl.List(pl.Int32))),
                            pl.col("history_timestamps").alias("hist_ts"))
                    .sort("event_idx"))
        assert (out_ev["hist_items"].list.len() == out_ev["hist_ts"].list.len()).all()
    with Timer("cands"):
        out_c = (cands.join(evmap, on="event_id").join(items, on="item_id")
                     .select("event_idx", "item", "clicked", "rowid").sort("event_idx", "item"))
    out_ev.write_parquet(INTERIM / "enc_events.parquet")
    out_c.write_parquet(INTERIM / "enc_cands.parquet")
    users.write_parquet(INTERIM / "maps_user.parquet")
    items.write_parquet(INTERIM / "maps_item.parquet")
    print(out_ev.height, out_c.height, users.height, items.height)


if __name__ == "__main__":
    main()
