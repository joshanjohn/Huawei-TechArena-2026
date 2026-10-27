"""Data inspection and quality checks on the ingested Parquet tables.

Prints a human-readable report and writes reports/audit.json. Read-only with respect to data.
"""
import json
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "interim"
CUTOFF = 1737936000
R = {}


def sec(title):
    print(f"\n=== {title} ===")


def rec(key, val):
    R[key] = val
    print(f"{key}: {val}")


def main():
    ct = pl.read_parquet(D / "cands_train.parquet")
    et = pl.read_parquet(D / "events_train.parquet")
    ce = pl.read_parquet(D / "cands_evaluation.parquet")
    ee = pl.read_parquet(D / "events_evaluation.parquet")

    sec("Shapes")
    rec("train_rows", ct.height); rec("train_events", et.height)
    rec("eval_rows", ce.height); rec("eval_events", ee.height)

    sec("Integrity")
    rec("train_dup_rowid", ct.height - ct["rowid"].n_unique())
    rec("eval_dup_rowid", ce.height - ce["rowid"].n_unique())
    rec("rowid_overlap_train_eval", ct.join(ce, on="rowid", how="semi").height)
    rec("event_overlap_train_eval", et.join(ee, on="event_id", how="semi").height)
    for name, c in (("train", ct), ("eval", ce)):
        sz = c.group_by("event_id").agg(pl.len().alias("n"), pl.col("item_id").n_unique().alias("u"))
        rec(f"{name}_event_size_dist", dict(sz["n"].value_counts().sort("n").iter_rows()))
        rec(f"{name}_events_with_dup_items", int((sz["u"] < sz["n"]).sum()))
        # are events contiguous in the file?
        span = c.group_by("event_id").agg((pl.col("raw_idx").max() - pl.col("raw_idx").min()).alias("s"))
        rec(f"{name}_events_noncontiguous", int((span["s"] != 9).sum()))
    rec("train_null_counts", {k: int(v) for k, v in ct.null_count().row(0, named=True).items() if v})
    rec("train_event_null_counts", {k: int(v) for k, v in et.null_count().row(0, named=True).items() if v})

    sec("Target")
    rec("train_ctr", float(ct["clicked"].mean()))
    clicks_per_event = ct.group_by("event_id").agg(pl.col("clicked").sum().alias("k"))
    rec("clicks_per_event_dist", dict(clicks_per_event["k"].value_counts().sort("k").iter_rows()))
    rec("event_click_rate", float((clicks_per_event["k"] > 0).mean()))
    rec("ctr_by_pos", {int(p): round(v, 5) for p, v in ct.group_by("pos").agg(pl.col("clicked").mean()).sort("pos").iter_rows()})

    sec("Time")
    for name, e in (("train", et), ("eval", ee)):
        rec(f"{name}_ts_range", [int(e["timestamp"].min()), int(e["timestamp"].max())])
        rec(f"{name}_ts_whole_minutes", bool((e["timestamp"] % 60 == 0).all()))
        d = e.with_columns(pl.from_epoch("timestamp").dt.date().alias("d"))
        rec(f"{name}_events_per_day", {str(k): v for k, v in d["d"].value_counts().sort("d").iter_rows()})
        tb_ok = (e["time_bucket"] == pl.from_epoch(e["timestamp"]).dt.hour() // 6).all()
        dt_ok = (e["day_type"] == (pl.from_epoch(e["timestamp"]).dt.weekday() >= 6).cast(pl.Int64)).all()
        rec(f"{name}_time_bucket_consistent", bool(tb_ok)); rec(f"{name}_day_type_consistent", bool(dt_ok))
    tl = ct.join(et.select("event_id", "timestamp", "time_bucket", "day_type"), on="event_id")
    tl = tl.with_columns(pl.from_epoch("timestamp").dt.date().alias("d"))
    rec("ctr_by_day", {str(k): round(v, 5) for k, v in tl.group_by("d").agg(pl.col("clicked").mean()).sort("d").iter_rows()})
    rec("ctr_by_time_bucket", {int(k): round(v, 5) for k, v in tl.group_by("time_bucket").agg(pl.col("clicked").mean()).sort("time_bucket").iter_rows()})
    rec("ctr_by_day_type", {int(k): round(v, 5) for k, v in tl.group_by("day_type").agg(pl.col("clicked").mean()).sort("day_type").iter_rows()})
    del tl

    sec("Users")
    rec("train_users", et["user_id"].n_unique()); rec("eval_users", ee["user_id"].n_unique())
    epu = et.group_by("user_id").len()["len"]
    rec("train_events_per_user_quantiles", {q: float(epu.quantile(q)) for q in (0, .25, .5, .75, .9, .99, 1)})
    rec("eval_users_not_in_train", ee.join(et, on="user_id", how="anti").height)
    rec("eval_users_in_train_frac", round(1 - R["eval_users_not_in_train"] / ee.height, 4))
    last_tr = et.group_by("user_id").agg(pl.col("timestamp").max().alias("last"))
    gap = ee.join(last_tr, on="user_id").select((pl.col("timestamp") - pl.col("last")) / 3600)
    rec("eval_hours_since_last_train_event_q", {q: round(float(gap.to_series().quantile(q)), 2) for q in (.1, .5, .9)})

    sec("Items")
    rec("train_items", ct["item_id"].n_unique()); rec("eval_items", ce["item_id"].n_unique())
    rec("eval_rows_item_unseen_in_train", ce.join(ct.select("item_id").unique(), on="item_id", how="anti").height)
    ist = ct.group_by("item_id").agg(pl.len().alias("n"), pl.col("clicked").sum().alias("c"))
    rec("item_impr_quantiles", {q: float(ist["n"].quantile(q)) for q in (0, .25, .5, .75, .9, .99, 1)})
    top = ist.sort("n", descending=True)
    rec("top1pct_items_share_of_impr", round(float(top["n"][: max(1, top.height // 100)].sum() / ct.height), 4))
    big = ist.filter(pl.col("n") >= 500).with_columns((pl.col("c") / pl.col("n")).alias("ctr"))
    rec("item_ctr_quantiles_(n>=500)", {q: round(float(big["ctr"].quantile(q)), 4) for q in (.01, .1, .5, .9, .99)})
    hist_items = et.select(pl.col("history_item_ids").explode()).drop_nulls().unique()
    rec("history_distinct_items", hist_items.height)
    rec("history_items_not_in_train_candidates", hist_items.join(ct.select("item_id").unique(), left_on="history_item_ids", right_on="item_id", how="anti").height)

    sec("History")
    for name, e in (("train", et), ("eval", ee)):
        hl = e["history_item_ids"].list.len()
        rec(f"{name}_hist_len_dist", dict(hl.value_counts().sort("history_item_ids").iter_rows()))
        rec(f"{name}_hist_len_mismatch", int((hl != e["history_timestamps"].list.len()).sum()))
        bad = e.filter(pl.col("history_timestamps").list.max() >= pl.col("timestamp")).height
        rec(f"{name}_hist_not_strictly_before", bad)
        unsorted = e.filter(pl.col("history_timestamps").list.diff(null_behavior="drop").list.min() < 0).height
        rec(f"{name}_hist_unsorted", unsorted)
    rec("eval_empty_history", int((ee["history_item_ids"].list.len() == 0).sum()))

    # candidate-in-history signal
    h = et.select("event_id", pl.col("history_item_ids").list.unique().alias("h"))
    x = ct.join(h, on="event_id").with_columns(pl.col("h").list.contains(pl.col("item_id")).alias("in_hist")).drop("h")
    rec("train_frac_rows_in_history", round(float(x["in_hist"].mean()), 4))
    rec("ctr_by_in_history", {str(k): round(v, 4) for k, v in x.group_by("in_hist").agg(pl.col("clicked").mean()).iter_rows()})
    he = ee.select("event_id", pl.col("history_item_ids").list.unique().alias("h"))
    xe = ce.join(he, on="event_id").with_columns(pl.col("h").list.contains(pl.col("item_id")).alias("in_hist"))
    rec("eval_frac_rows_in_history", round(float(xe["in_hist"].mean()), 4))
    del x, xe

    sec("History consistency / label leakage across events")
    # Does a user's next event history contain the click from the previous event?
    clicked = ct.filter(pl.col("clicked") == 1).join(et.select("event_id", "user_id", "timestamp"), on="event_id")
    nxt = et.select("user_id", "timestamp", "history_item_ids", "history_timestamps").sort("user_id", "timestamp")
    sample = clicked.sample(min(20000, clicked.height), seed=0).sort("user_id", "timestamp")
    j = sample.join_asof(nxt.rename({"timestamp": "next_ts"}).sort("next_ts"), left_on="timestamp", right_on="next_ts",
                         by="user_id", strategy="forward", allow_exact_matches=False).drop_nulls("next_ts")
    j = j.with_columns(pl.col("history_timestamps").list.contains(pl.col("timestamp")).alias("ts_in"),
                       pl.col("history_item_ids").list.contains(pl.col("item_id")).alias("item_in"))
    rec("next_event_history_contains_click_ts", round(float(j["ts_in"].mean()), 4))
    rec("next_event_history_contains_clicked_item", round(float(j["item_in"].mean()), 4))
    # Are there history clicks inside the train window that do not correspond to a train click? (other activity)
    hx = et.select("user_id", "timestamp", pl.col("history_timestamps")).explode("history_timestamps").drop_nulls()
    inwin = hx.filter(pl.col("history_timestamps") >= 1737331200).select("user_id", "history_timestamps").unique()
    click_ts = clicked.select("user_id", pl.col("timestamp").alias("history_timestamps")).unique()
    rec("history_clicks_in_train_window", inwin.height)
    rec("history_clicks_in_train_window_matching_train_click", inwin.join(click_ts, on=["user_id", "history_timestamps"], how="semi").height)
    # eval history after the last train event -> clicks between train and eval?
    eh = ee.select("user_id", "timestamp", "history_timestamps").explode("history_timestamps").drop_nulls()
    rec("eval_history_clicks_at_or_after_cutoff", eh.filter(pl.col("history_timestamps") >= CUTOFF).height)

    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "audit.json").write_text(json.dumps(R, indent=1, default=str))


if __name__ == "__main__":
    main()
