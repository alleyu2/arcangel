#!/usr/bin/env python3
"""logits_kl.py A.bin B.bin [n_vocab]: KL(A||B) and top-1 agreement per row of two prefill-logits dumps."""
import sys, numpy as np
nv = int(sys.argv[3]) if len(sys.argv) > 3 else 200058
a = np.fromfile(sys.argv[1], np.float32).reshape(-1, nv).astype(np.float64)
b = np.fromfile(sys.argv[2], np.float32).reshape(-1, nv).astype(np.float64)
for i, (x, y) in enumerate(zip(a, b)):
    px = np.exp(x - x.max()); px /= px.sum()
    ly = y - y.max(); ly -= np.log(np.exp(ly).sum())
    lx = np.log(px + 1e-30)
    kl = float((px * (lx - ly)).sum())
    print(f"row {i}: KL {kl:.5f}  top-1 {x.argmax()} / {y.argmax()} {'same' if x.argmax() == y.argmax() else 'DIFF'}")
