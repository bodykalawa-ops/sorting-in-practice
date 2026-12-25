#!/usr/bin/env python3
"""Real keys: 3,000,000 US flight records (flights-3m.parquet from vega-datasets 3.2.0). Needs pyarrow."""
import io, os, tarfile, urllib.request
import numpy as np, pandas as pd
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
url = 'https://registry.npmjs.org/vega-datasets/-/vega-datasets-3.2.0.tgz'
tar = tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(url).read()))
d = pd.read_parquet(io.BytesIO(tar.extractfile('package/data/flights-3m.parquet').read()))
os.makedirs('data/flights', exist_ok=True)
def save(name, a):   # SOSD layout: uint64 count, then the keys
    with open(f'data/flights/{name}', 'wb') as f:
        np.array([len(a)], '<u8').tofile(f); a.tofile(f)
t = d.date.values.astype('datetime64[s]').astype(np.uint64)
ap = {c: i for i, c in enumerate(sorted(set(d.origin) | set(d.destination)))}
o, x = d.origin.map(ap).values.astype(np.uint64), d.destination.map(ap).values.astype(np.uint64)
save('delay_raw_uint32', (d.delay.values - d.delay.min()).astype('<u4'))
save('distance_raw_uint32', d.distance.values.astype('<u4'))
save('time_raw_uint64', t.astype('<u8'))
save('route_raw_uint64', ((o << np.uint64(48)) | (x << np.uint64(32)) | t).astype('<u8'))
print('wrote data/flights,', len(d), 'records')
