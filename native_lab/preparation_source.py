# Exact method body extracted from pinned Nornweave memory_kernel.py; no services imported.
# MIT, Copyright (c) 2026 pzychozen; see vendor/notices/TORMENT_LICENSE.txt.
import numpy as np

def _omega_from_embedding(self, emb: np.ndarray) -> np.ndarray:
    e = np.asarray(emb, dtype=float).reshape(-1)
    dim = e.size
    if dim < 6:
        e = np.pad(e, (0, 6 - dim))
        dim = e.size

    # --- fold embedding into 6 aggregate values ----------------
    # Fixed-index sampling fails for HashEmbedding (sparse, non-zero
    # positions are unpredictable) and concentrates signal for dense
    # embedders.  Instead we fold the full vector into 6 buckets by
    # splitting into 6 equal chunks and summing each.  This captures
    # information from the ENTIRE embedding regardless of sparsity
    # pattern, producing genuinely different weights and phases for
    # each oscillator.
    chunk = dim // 6
    folded = np.array([
        np.sum(e[i * chunk : (i + 1) * chunk])
        for i in range(6)
    ])
    # If dim isn't divisible by 6, absorb remainder into last bucket
    if dim % 6:
        folded[5] += np.sum(e[6 * chunk :])

    w = np.abs(folded[:3]) + 1e-6
    w = w / np.sum(w)
    phases = folded[3:6] * np.pi
    Omega = np.sqrt(w) * (np.cos(phases) + 1j * np.sin(phases))
    return Omega.astype(np.complex128)
