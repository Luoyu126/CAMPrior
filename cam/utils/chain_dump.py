"""Per-chain diagnostic dump at test time (CAM_CHAIN_DUMP=FILE): for every graph, one JSON line with the graph index,
the number of nodes, and for each of the K chains the raw end state of the sampler (before decoding) and the decoded
solution, both as hex strings of the bit vector (node 0 = least significant bit). Used to compare the spread and
diversity of the K chains across methods (docs/20261130/status_route2_v2.md, chain diversity). Off unless the
environment variable is set; no effect on the returned results."""
import json
import os

import torch


def _hex(col):
    bits = col.reshape(-1).round().long().tolist()
    return format(sum(b << i for i, b in enumerate(bits)), 'x')


def chain_dump(graph, raw, decoded):
    """raw, decoded: (n, K) 0/1 tensors of one graph."""
    path = os.environ.get('CAM_CHAIN_DUMP')
    if not path:
        return
    idx = int(torch.as_tensor(graph.idx).reshape(-1)[0]) if hasattr(graph, 'idx') else -1
    rec = dict(idx=idx, n=int(decoded.shape[0]),
               raw=[_hex(raw[:, k]) for k in range(raw.shape[1])],
               decoded=[_hex(decoded[:, k]) for k in range(decoded.shape[1])])
    with open(path, 'a') as f:
        f.write(json.dumps(rec) + '\n')
