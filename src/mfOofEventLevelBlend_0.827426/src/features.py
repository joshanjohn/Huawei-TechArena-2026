"""Point-in-time feature construction.

For a split with cutoff C, each query row gets an "effective time" eff_ts = min(ts, C):
  * fit rows (ts < C) see labelled data strictly before their own timestamp;
  * holdout / evaluation rows see all labelled data before C, exactly like the official setup.
Label-derived statistics (impressions, clicks) come only from train events with ts < C.
The click log is the union of all history entries; a history click is a past fact at its own timestamp, and is
only ever looked up strictly before eff_ts.
"""
import polars as pl

from common import DAY, INTERIM, Timer
from validation import Split

FEATURE_SETS = {}


def load():
    ev = pl.read_parquet(INTERIM / "enc_events.parquet")
    ca = pl.read_parquet(INTERIM / "enc_cands.parquet", columns=["event_idx", "item", "clicked"])
    return ev, ca


def click_log(ev: pl.DataFrame, lab: pl.DataFrame) -> pl.DataFrame:
    """All known clicks (user, item, ts): history entries plus labelled clicks, deduplicated."""
    h = (ev.select("user", pl.col("hist_items").alias("item"), pl.col("hist_ts").alias("ts"))
           .explode("item", "ts").drop_nulls())
    return pl.concat([h, lab.filter(pl.col("c") == 1).select("user", "item", "ts")]).unique()


def pit(query: pl.DataFrame, contrib: pl.DataFrame, keys: list, vals: list, prefix: str,
        windows=(), last_ts=False) -> pl.DataFrame:
    """Sums of `vals` over contrib rows sharing `keys` with ts strictly before query.eff_ts.

    windows: extra look-back lengths (seconds) giving sums over [eff_ts - w, eff_ts).
    """
    tl = (contrib.group_by(keys + ["ts"]).agg([pl.col(v).sum() for v in vals])
                 .sort(keys + ["ts"])
                 .with_columns([pl.col(v).cum_sum().over(keys).alias(v) for v in vals]))
    if last_ts:
        tl = tl.with_columns(pl.col("ts").alias("_last"))
    tl = tl.sort("ts")
    q = query.select(keys + ["eff_ts", "_rid"]).sort("eff_ts")
    out = q.join_asof(tl, left_on="eff_ts", right_on="ts", by=keys, strategy="backward",
                      allow_exact_matches=False).drop("ts")
    ren = {v: f"{prefix}_{v}" for v in vals}
    out = out.rename(ren).with_columns([pl.col(c).fill_null(0) for c in ren.values()])
    if last_ts:
        out = out.rename({"_last": f"{prefix}_last_ts"})
    for w in windows:
        tag = f"{w // 3600}h"
        qw = q.with_columns((pl.col("eff_ts") - w).alias("eff_w")).sort("eff_w")
        ow = qw.join_asof(tl.select(keys + ["ts"] + vals), left_on="eff_w", right_on="ts", by=keys,
                          strategy="backward", allow_exact_matches=False)
        ow = ow.select("_rid", *[pl.col(v).fill_null(0).alias(f"{prefix}_{v}_w") for v in vals])
        out = out.join(ow, on="_rid").with_columns(
            [(pl.col(f"{prefix}_{v}") - pl.col(f"{prefix}_{v}_w")).alias(f"{prefix}_{v}_{tag}") for v in vals]
        ).drop([f"{prefix}_{v}_w" for v in vals])
    return out.drop(keys + ["eff_ts"])


def build_base(split: Split, ev: pl.DataFrame, ca: pl.DataFrame) -> pl.DataFrame:
    """Feature set 'base' (E1): user, item, user x item and context features."""
    C = split.cutoff
    evq = pl.concat([
        ev.join(split.fit_events.to_frame(), on="event_idx").with_columns(pl.lit(0, pl.Int8).alias("is_holdout")),
        ev.join(split.holdout_events.to_frame(), on="event_idx").with_columns(pl.lit(1, pl.Int8).alias("is_holdout")),
    ]).with_columns(pl.min_horizontal("ts", pl.lit(C)).alias("eff_ts"))
    q = (ca.join(evq.select("event_idx", "user", "ts", "eff_ts", "is_holdout"), on="event_idx")
           .with_columns(pl.int_range(pl.len(), dtype=pl.Int64).alias("_rid")))

    lab_ev = ev.filter(~pl.col("is_eval") & (pl.col("ts") < C)).select("event_idx", "user", "ts")
    lab = ca.join(lab_ev, on="event_idx").with_columns(pl.lit(1, pl.Int32).alias("n"),
                                                       pl.col("clicked").cast(pl.Int32).alias("c"))
    gctr = lab["c"].mean()
    # only histories observable at the cutoff: events before C plus the holdout events themselves
    known_ev = ev.filter((pl.col("ts") < C) | pl.col("event_idx").is_in(split.holdout_events.implode()))
    clog = click_log(known_ev, lab).with_columns(pl.lit(1, pl.Int32).alias("k"))
    feats = [q]

    with Timer("item stats"):
        feats.append(pit(q, lab, ["item"], ["n", "c"], "i", windows=(DAY,)))
        feats.append(pit(q, clog, ["item"], ["k"], "ilog", windows=(DAY,)))
    with Timer("user stats"):
        uev = lab.group_by("event_idx", "user", "ts").agg(pl.lit(1, pl.Int32).alias("ev"), pl.col("c").max().alias("evc"))
        uq = q.unique("event_idx").select("event_idx", "user", "eff_ts", "_rid")
        u = pit(uq, uev, ["user"], ["ev", "evc"], "u", windows=(DAY,), last_ts=True)
        u2 = pit(uq, clog, ["user"], ["k"], "ulog", windows=(DAY, 7 * DAY))
        ufe = uq.select("event_idx", "_rid").join(u, on="_rid").join(u2, on="_rid").drop("_rid")
    with Timer("user x item stats"):
        feats.append(pit(q, lab, ["user", "item"], ["n", "c"], "ui", last_ts=True))
        feats.append(pit(q, clog, ["user", "item"], ["k"], "uilog", last_ts=True))
    with Timer("history"):
        hev = evq.select("event_idx", "ts", "hist_items", "hist_ts")
        h_user = hev.select(
            "event_idx",
            pl.col("hist_items").list.len().alias("h_len"),
            (pl.col("ts") - pl.col("hist_ts").list.last()).alias("h_since_last"),
            (pl.col("hist_ts").list.last() - pl.col("hist_ts").list.first()).alias("h_span"),
            pl.col("hist_items").list.n_unique().alias("h_nuniq"),
        )
        hx = (hev.select("event_idx", "ts", pl.col("hist_items").alias("item"), "hist_ts",
                         pl.int_ranges(pl.col("hist_items").list.len()).alias("k"),
                         pl.col("hist_items").list.len().alias("L"))
                 .explode("item", "hist_ts", "k"))
        h24 = hx.filter(pl.col("ts") - pl.col("hist_ts") <= DAY).group_by("event_idx").agg(pl.len().alias("h_cnt24h"))
        h_ui = hx.group_by("event_idx", "item").agg(
            pl.len().alias("uih_cnt"),
            (pl.col("L").first() - 1 - pl.col("k").max()).alias("uih_pos_from_end"),
            (pl.col("ts").first() - pl.col("hist_ts").max()).alias("uih_since"),
        )
    out = q
    for f in feats[1:]:
        out = out.join(f, on="_rid")
    out = (out.join(ufe, on="event_idx").join(h_user, on="event_idx").join(h24, on="event_idx", how="left")
              .join(h_ui, on=["event_idx", "item"], how="left"))
    out = out.with_columns(
        pl.col("h_cnt24h").fill_null(0), pl.col("uih_cnt").fill_null(0),
        ((pl.col("i_c") + 50 * gctr) / (pl.col("i_n") + 50)).alias("i_ctr"),
        ((pl.col("i_c_24h") + 10 * gctr) / (pl.col("i_n_24h") + 10)).alias("i_ctr_24h"),
        ((pl.col("u_evc") + 5 * 0.63) / (pl.col("u_ev") + 5)).alias("u_rate"),
        (pl.col("ts") - pl.col("u_last_ts")).alias("u_since_last_ev"),
        (pl.col("ts") - pl.col("ui_last_ts")).alias("ui_since_last_impr"),
        (pl.col("ts") - pl.col("uilog_last_ts")).alias("uilog_since_last_click"),
        (pl.col("ui_n") - pl.col("ui_c")).alias("ui_noclick"),
        ((pl.col("ts") // 3600) % 24).alias("hour"),
        (((pl.col("ts") // DAY) + 3) % 7).alias("dow"),  # 0 = Monday
    ).drop("u_last_ts", "ui_last_ts", "uilog_last_ts", "eff_ts", "_rid")
    return out.sort("event_idx", "item")


META_COLS = ["event_idx", "item", "user", "ts", "clicked", "is_holdout"]
