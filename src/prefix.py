"""Run beside the full, CRC-checked source before staging on the Linux benchmark host."""
import gzip, hashlib, json, numpy as np
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        while b:=f.read(1<<20):
            h.update(b)
    return h.hexdigest()
with gzip.open('stackoverflow.gz','rb') as f:
    rows=np.fromstring(f.read(),dtype=np.int32,sep=' ').reshape(-1,3)
assert len(rows)==63497050
order=np.argsort(rows[:,2],kind='stable')
cut=10000000
prefix=rows[order[:cut]]
with open('prefix.bin','wb') as out:
    with gzip.GzipFile(filename='',fileobj=out,mode='wb',mtime=0,compresslevel=2) as f:
        f.write(prefix.astype('<i4').tobytes())
print(json.dumps(dict(source_events=len(rows),source_sha256=sha('stackoverflow.gz'),
  events=cut,format='gzip little-endian int32 rows (src,dst,unix_time), stable chronological order',
  prefix_sha256=sha('prefix.bin'),raw_sha256=hashlib.sha256(prefix.tobytes()).hexdigest(),
  cutoff=int(prefix[-1,2]),next_time=int(rows[order[cut],2]),direct_timeout_seconds=180,
  direct_partial_bytes=150503424)))
