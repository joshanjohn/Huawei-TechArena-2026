# Convert train/eval CSV into compact integer-encoded numpy arrays (event-level + row-level).
import sys, json, time, numpy as np, pyarrow as pa, pyarrow.csv as pcsv, pickle
src, out, has_label = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
vocab_path = sys.argv[4] if len(sys.argv) > 4 else None
items, users = ({}, {})
if vocab_path:
    items, users = pickle.load(open(vocab_path, "rb"))
def iid(s):
    v = items.get(s)
    if v is None: v = items[s] = len(items)
    return v
def uid(s):
    v = users.get(s)
    if v is None: v = users[s] = len(users)
    return v
cols = ["rowid","event_id","user_id","item_id","timestamp","time_bucket","day_type","history_item_ids","history_timestamps"] + (["clicked"] if has_label else [])
ct = {c: pa.string() for c in ["rowid","event_id","user_id","item_id","history_item_ids","history_timestamps"]}
reader = pcsv.open_csv(src, read_options=pcsv.ReadOptions(block_size=256<<20), convert_options=pcsv.ConvertOptions(column_types=ct, include_columns=cols))
R_item, R_evt, R_click, rowids = [], [], [], []
E_user, E_ts, E_hlen, E_hitem, E_hts = [], [], [], [], []
evmap = {}
t0 = time.time(); n = 0
for batch in reader:
    d = batch.to_pydict()
    ev = d["event_id"]; it = d["item_id"]
    for i in range(len(ev)):
        e = ev[i]
        k = evmap.get(e)
        if k is None:
            k = evmap[e] = len(evmap)
            E_user.append(uid(d["user_id"][i])); E_ts.append(d["timestamp"][i])
            h = json.loads(d["history_item_ids"][i]); ht = json.loads(d["history_timestamps"][i])
            E_hlen.append(len(h))
            row = [-1]*20; rt = [0]*20
            for j,(a,b) in enumerate(zip(h,ht)): row[j] = iid(a); rt[j] = b
            E_hitem.append(row); E_hts.append(rt)
        R_evt.append(k); R_item.append(iid(it[i]))
    if has_label: R_click.extend(d["clicked"])
    if not has_label: rowids.extend(d["rowid"])
    n += len(ev); print(n, time.time()-t0, flush=True)
np.savez(out, r_item=np.array(R_item, np.int32), r_evt=np.array(R_evt, np.int32),
         r_click=np.array(R_click, np.int8), e_user=np.array(E_user, np.int32), e_ts=np.array(E_ts, np.int64),
         e_hlen=np.array(E_hlen, np.int8), e_hitem=np.array(E_hitem, np.int32), e_hts=np.array(E_hts, np.int64))
if not has_label:
    with open(out + ".rowids.txt", "w") as f: f.write("\n".join(rowids))
pickle.dump((items, users), open(out + ".vocab.pkl", "wb"))
print("items", len(items), "users", len(users), "events", len(evmap))
