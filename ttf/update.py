"""TTF, the update of the ternary layers (no momentum): the low-rank accumulator A = U V^T per layer, its
firings into trit moves, the storage codecs of U and V, host offload, and the step statistics."""
from __future__ import annotations
import os
import math
import torch

from .layers import _rf


def _store_codec(name):
    """--ttf-store: compressed storage of the accumulator's low-rank pair. Returns enc(X) -> tuple of stored tensors:
    fp12s keeps 12-bit codes (X scaled per column to |X| <= 32768, then fp16 with the low 4 mantissa bits rounded off:
    sign, 5 exponent, 6 mantissa bits) + the per-column fp32 scale (1 x r); bf16 keeps the tensor in bf16. (The removed
    codecs int8 / int8det / fp8 / fp16s / fp16 still decode: _decode, _load_pair.)"""
    if name in ("", "none", "fp32"):
        return None
    if name == "fp12s":
        def enc(X):
            sc = X.abs().amax(0, keepdim=True).clamp_min(1e-30) / 32768
            if X.is_cuda and X.dim() == 2:   # one kernel, identical codes (kernel.pack12_scaled)
                from .kernel import pack12_scaled
                return (pack12_scaled(X.float(), sc), sc)
            return (_pack12((X / sc).to(torch.float16)), sc)
    elif name == "bf16":
        def enc(X):
            return (X.to(torch.bfloat16),)
    else:
        raise ValueError(f"--ttf-store {name}: fp32, bf16 or fp12s")
    return enc


def _pack12(Y):
    """fp16 (..., n) -> uint8 (..., 3 * ceil(n / 2)): each value rounded (nearest, ties to even) to 12 bits (sign, 5
    exponent, 6 mantissa bits) and two values packed into 3 bytes. |Y| <= 32768 (the fp16s scaling), so rounding up
    never reaches the infinity code."""
    if Y.shape[-1] % 2:
        Y = torch.cat([Y, torch.zeros_like(Y[..., :1])], -1)
    h = Y.view(torch.int16).to(torch.int32) & 0xFFFF
    m = h & 0x7FFF
    m = (m + 7 + ((m >> 4) & 1)) >> 4
    v = (((h >> 15) << 11) | m).reshape(*Y.shape[:-1], Y.shape[-1] // 2, 2)
    a, b = v[..., 0], v[..., 1]
    return torch.stack([a & 0xFF, (a >> 8) | ((b & 0xF) << 4), b >> 4], -1).reshape(*Y.shape[:-1], -1).to(torch.uint8)


def _unpack12(P, n):
    """inverse of _pack12 -> fp16 (..., n)"""
    p = P.reshape(*P.shape[:-1], -1, 3).to(torch.int32)
    a = p[..., 0] | ((p[..., 1] & 0xF) << 8)
    b = (p[..., 1] >> 4) | (p[..., 2] << 4)
    v = torch.stack([a, b], -1).reshape(*P.shape[:-1], -1)[..., :n]
    h = ((v >> 11) << 15) | ((v & 0x7FF) << 4)
    return torch.where(h >= 32768, h - 65536, h).to(torch.int16).view(torch.float16)


def _decode(c, s):
    """stored codes (int8 / fp8 / fp16 / packed 12-bit) times their per-column scale"""
    if c.dtype == torch.uint8 and c.is_cuda and c.dim() == 2:   # one kernel, identical values
        from .kernel import unpack12_scaled
        return unpack12_scaled(c, s)
    return (_unpack12(c, s.shape[-1]) if c.dtype == torch.uint8 else c).float() * s


def _store_pair(enc, U, V):
    with _rf("ttf.codec"):
        return _store_pair_(enc, U, V)


def _store_pair_(enc, U, V):
    """(U, V) -> flat tuple of stored tensors (U codes[, U scale], V codes[, V scale]), so checkpoint / resume code that
    moves tuples of tensors works unchanged"""
    return enc(U) + enc(V)


def _load_pair(t):
    with _rf("ttf.codec"):
        return _load_pair_(t)


def _load_pair_(t):
    """inverse of _store_pair (and a no-op on a plain fp32 (U, V)); (U fp32, V codes[, V scale]): --ttf-step-fp32"""
    if len(t) == 4:
        return _decode(t[0], t[1]), _decode(t[2], t[3])
    if len(t) == 3:
        return t[0], _decode(t[1], t[2])
    return t[0].float(), t[1].float()


def _ts_on_host(args, i, n):
    """--ttf-offload async with --ttf-offload-keep F: layer i of n (module order) keeps its state in host memory
    unless it is among the first round(F n)"""
    return args.ttf_offload != "none" and i >= round(args.ttf_offload_keep * n)


class _PinnedPool:
    """Page-locked host memory of exactly the requested size for the offloaded TTF state. torch's pinned allocator
    rounds every block up to a power of two (measured on the lab PCs, torch 2.13: 100 x 9 MiB took 1600 MiB, one 900 MiB
    block 1024 MiB), which at 27B ranks 1024 turns 21.3 GiB of state into 29.7 GiB. Here every tensor of at least
    BIG bytes gets its own ordinary host buffer, padded so that a page-aligned slice of the rounded size fits inside it,
    and that slice is page-locked with cudaHostRegister (so two registrations never share a page, and every tensor has its
    own storage, as torch.save requires). Smaller tensors (scales, v's rows / columns) use torch's pinned allocator, where
    the rounding costs little. Buffers are never freed: the state lives for the whole run."""
    BIG = 1 << 20

    def __init__(self):
        self.keep, self.ptrs, self.reg = [], set(), 0

    def empty(self, shape, dtype):
        n = math.prod(shape) * dtype.itemsize
        if n < self.BIG:
            return torch.empty(shape, dtype=dtype, pin_memory=True)
        m = (n + 4095) // 4096 * 4096
        raw = torch.empty(m + 8192, dtype=torch.uint8)
        a = (-raw.data_ptr()) % 4096
        err = torch.cuda.cudart().cudaHostRegister(raw.data_ptr() + a, m, 0)
        if int(err) != 0:
            raise RuntimeError(f"cudaHostRegister failed ({err}) for {m} bytes")
        t = raw[a:a + n].view(dtype).view(shape)
        self.keep.append(raw); self.ptrs.add(t.data_ptr()); self.reg += m
        return t

    def owns(self, t):
        # (an empty tensor, the dense state's marker, has no storage and reads as not pinned: the write-back then took the
        # whole tuple for new buffers at every put, never freed; 27B r1536 lab, 27 Oct: a 30 GB PC's RAM gone in ~25 steps)
        return t.numel() == 0 or t.is_pinned() or t.data_ptr() in self.ptrs


_PINNED = _PinnedPool()


class _AsyncOffload:
    """--ttf-offload async: the TTF state in pinned host memory, its copies on two side streams (host-to-device prefetch, device-to-host
    write-back), so the PCIe traffic overlaps with the backward pass instead of stalling it. The order in which the
    update reads its states (v, m, accumulator per layer) is recorded during the first step that reads them and repeats
    every step; from then on, reading state j prefetches states j+1 .. j+AHEAD (wrapping into the next step). Each
    write-back records an event that the next fetch of the same state waits for; tensors used on another stream than the
    one they were allocated on are marked with record_stream, so the caching allocator cannot hand them out early.
    Host buffers are read by the host only in save_ckpt, which synchronizes first."""
    AHEAD = 3                                     # one layer's states

    def __init__(self):
        self.up = self.down = None
        self.order, self.idx, self.pre, self.done, self.fixed = [], {}, {}, {}, False

    def _fetch(self, d, k, dev):
        tag = (id(d), k)
        with torch.cuda.stream(self.up):
            if tag in self.done:
                self.up.wait_event(self.done[tag])
            y = tuple(x.to(dev, non_blocking=True) for x in d[k])
            ev = self.up.record_event()
        return y, ev

    def get(self, d, k, dev):
        if self.up is None:
            self.up, self.down = torch.cuda.Stream(dev), torch.cuda.Stream(dev)
        cur, tag = torch.cuda.current_stream(dev), (id(d), k)
        if not self.fixed:
            if tag in self.idx:
                self.fixed = True
            else:
                self.idx[tag] = len(self.order); self.order.append((d, k))
        y, ev = self.pre.pop(tag, None) or self._fetch(d, k, dev)
        cur.wait_event(ev)
        for x in y:
            x.record_stream(cur)
        if self.fixed and tag in self.idx:
            n, j = len(self.order), self.idx[tag]
            for a in range(1, min(self.AHEAD, n - 1) + 1):
                d2, k2 = self.order[(j + a) % n]
                if (id(d2), k2) not in self.pre and k2 in d2:
                    self.pre[(id(d2), k2)] = self._fetch(d2, k2, dev)
        return y

    def put(self, d, k, v):
        dev = v[0].device
        if self.up is None:
            self.up, self.down = torch.cuda.Stream(dev), torch.cuda.Stream(dev)
        cur, tag = torch.cuda.current_stream(dev), (id(d), k)
        self.pre.pop(tag, None)                   # a prefetch issued before this write would be stale
        self.down.wait_stream(cur)
        old = d.get(k)
        with torch.cuda.stream(self.down):
            if (old is not None and len(old) == len(v) and all(o.device.type == "cpu" and o.shape == x.shape and
                                                               o.dtype == x.dtype and _PINNED.owns(o) for o, x in zip(old, v))):
                for o, x in zip(old, v):
                    o.copy_(x, non_blocking=True)
            else:
                d[k] = tuple(_PINNED.empty(x.shape, x.dtype).copy_(x, non_blocking=True) for x in v)
            for x in v:
                x.record_stream(self.down)
            self.done[tag] = self.down.record_event()


_OFFLOAD = _AsyncOffload()


def _host_get(d, k, dev, off):
    with _rf("ttf.store"):
        return _host_get_(d, k, dev, off)


def _host_get_(d, k, dev, off):
    """--ttf-offload async: a state tuple kept in pinned host memory, prefetched to the GPU for this layer's update"""
    return _OFFLOAD.get(d, k, dev) if off else d[k]


def _host_put(d, k, v, off):
    with _rf("ttf.store"):
        return _host_put_(d, k, v, off)


def _host_put_(d, k, v, off):
    """--ttf-offload async: write a state tuple back to its pinned host buffers (reused across steps)"""
    if not off:
        _keep(d, k, v)
        return
    _OFFLOAD.put(d, k, v)


GRAPH_STATE = [False]   # --cuda-graph: a state write goes into the tensors that state already has (_keep), so its
                        # address stays fixed and a replayed micro-batch graph reads what the previous replay wrote
_PERSIST = {}           # (id(dict), key) -> the state's own tensors (made on its first write, outside a capture)


def _same(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
    if isinstance(a, (tuple, list)):
        return isinstance(b, (tuple, list)) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return not torch.is_tensor(b) and not isinstance(b, (tuple, list)) and a == b


def _copy_into(a, b):
    if torch.is_tensor(a):
        if a is not b:
            a.copy_(b)
    elif isinstance(a, (tuple, list)):
        for x, y in zip(a, b):
            _copy_into(x, y)


def _keep(d, k, v):
    """d[k] = v; with --cuda-graph into d[k]'s own tensors (the same values: a copy)"""
    if not GRAPH_STATE[0]:
        d[k] = v
        return
    rk = (id(d), k)
    old = _PERSIST.get(rk)
    if old is not None and _same(old, v):
        _copy_into(old, v)
        d[k] = old
        return
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"--cuda-graph: TTF state {k!r} first written inside a capture (no warm-up step made it)")
    _PERSIST[rk] = v
    d[k] = v


def _ts_state_bytes(lr_state):
    """bytes held by the TTF state (accumulator pairs, short momentum, factored v), counted per stored tensor"""
    n = 0
    for k, v in lr_state.items():
        if k == "_ts":
            for kk, vv in v.items():
                if isinstance(vv, tuple):
                    n += sum(x.numel() * x.element_size() for x in vv if torch.is_tensor(x))
        elif isinstance(v, tuple):
            n += sum(x.numel() * x.element_size() for x in v if torch.is_tensor(x))
    return n


def _acc_turn(U, V, S_):
    """the basis turn at the end of a micro-batch step: one subspace iteration of the step's tally A' = A + sum u from
    U = lk U_0 + sum u V (the step's u entered on its basis; U_0 is not kept): X = A'^T U = V (U^T U) + (I - V V^T) S_
    with S_ = (sum u)^T U [K, r] (_sketch_cross), and A kept on the new basis, A <- U V^T Vn Vn^T. The step's mass outside
    V is not kept. A one-batch step instead turns exactly from U_0 (ts_layer / _ts_layer_factored).
    Measured against the alternatives (26 Oct, Qwen 0.8B P2h recipe, 1 x 16 micro-batches, 1000 steps): the mass added
    from k = 256 sketches of sum g (accfix 0412490) ran the moves away within 100 steps (noise ~sqrt(K / k) x the signal);
    the exact one-batch turn at every micro-batch trained worse (+0.08 train loss over steps 300-576, twice the moves)
    at 2.5-5x the update's cost at 27B shapes; this rule is ahead of the one before it (the turn from M u_M^T U, the last micro-batch's u x
    M: wiki 2.9478 vs 2.9536 at 999). Returns (U, V)"""
    S_ = S_ - V @ (V.T @ S_)
    Vn = _orth(V @ (U.T @ U) + S_); del S_
    return U @ (V.T @ Vn), Vn


def _sketch_cross(U, SPt, Sc, ia, ib, lr_ratio, neg_lr=None):
    """(sum u)^T U [K, r] without sum u: through the step's own k-row sketch of its gradient, SPt = (Sc sum g)^T [K, k],
    which the update keeps for v anyway (E[Sc^T Sc] = I; Sc regenerated from its seed), with the step's v (ia, ib):
    -lr diag(ib) SPt (Sc diag(ia) U)"""
    return (neg_lr if neg_lr is not None else -lr_ratio) * ib[:, None] * (SPt.float() @ (Sc @ (ia[:, None] * U)))


def _dv(c, k, v):
    """--cuda-graph: the step's value k as a device scalar (c["_dev"], rewritten before each replay) when the trainer set
    them, else the Python value v"""
    d = c.get("_dev")
    return d[k] if d is not None else v


def _step_scale(R, C, b2, n, inv=None):
    """1 / a_i, 1 / b_j of the step's v (R, C after n steps), as the update's u uses them. inv: --cuda-graph's device
    scalar fp32(1 / (1 - b2^n)), the reciprocal in double (PyTorch divides a CUDA tensor by a Python number so: the same
    bits)"""
    if inv is not None:
        a = (R / R.mean().clamp_min(1e-30) * inv).sqrt()
    else:
        a = (R / R.mean().clamp_min(1e-30) / (1 - b2 ** n)).sqrt()
    b = C.sqrt()
    return 1.0 / torch.maximum(a, a.max() * 1e-12 + 1e-30), 1.0 / torch.maximum(b, b.max() * 1e-12 + 1e-30)


def _micro_t(l, st, key, M_, c):
    """a layer's update count t (in micro-batches with --accum M > 1). From the trainer's micro-batch index (l._ts_micro)
    and step (c["step"]) when it gives them: a layer that sees no tokens in some micro-batches (an --moe expert) keeps
    its count aligned with the step (the leak on the step's first call, the step's sketch seed in all its calls), and a
    step it left without its last micro-batch drops that step's running v sums (no move, v not stepped for it). Without
    gaps this is the count + 1, as without the index"""
    t0 = st.get(("t", key), 0)
    i = getattr(l, "_ts_micro", None) if M_ > 1 else None
    if i is None or c.get("step") is None:
        t = t0 + 1
    else:
        s0 = st.get(("ls", key))
        ts = (t0 - 1) // M_ if (s0 == c["step"] and t0) else -(-t0 // M_)   # this step's index: as before, or the next
        if s0 != c["step"] and t0 % M_:
            st.pop(("mx", key), None)
        t = ts * M_ + i + 1; st[("ls", key)] = c["step"]
    st[("t", key)] = t
    return t


def _hspend_basis(st, key, x, V, c):
    """--ttf-hspend F: a move spends theta (D H~) instead of theta D, H~ = I + F (C - I), C the correlation of the layer's
    input factor x (an EMA, ~100 steps, of x^T x from the last micro-batch of each step; the second moment, not the
    covariance: a move's output change is dW x with x the input the trits multiply, already centred in a centred
    layer): a move at (i, j)
    also takes theta d C_jk from the row's entry (i, k) fed by a correlated input, whose evidence was for the same
    output change (P2h 500 -> 999: a row's moves changed the output 1.2-1.6 x what independent inputs would, chance
    1.0-1.1). Low rank exactly: U -= theta D (H~ V), the spend's basis Vs = H~ V [K, r]. State: H [K, K] fp32 and a count"""
    H, n = st.get(("hs", key), (None, 0))
    Hn = _dpm(torch.mm(x.T, x, out_dtype=torch.float32) if x.dtype == torch.bfloat16 else x.T.float() @ x.float())
    Hn = Hn / x.shape[0]
    w = max(0.01, 1.0 / (n + 1))
    H = Hn if H is None else H.mul_(1 - w).add_(Hn, alpha=w); del Hn
    st[("hs", key)] = (H, n + 1)
    d = H.diag().clamp_min(1e-30).rsqrt()
    CV = d[:, None] * (H @ (d[:, None] * V.float()))
    return V + float(c["hspend"]) * (CV - V)


def _band_fire(l, st, key, c, U, V, A_prev, u, lk, theta):
    """--ttf-band F: the exact tally on the entries near the threshold. A band of at most F N K entries (where |A| >=
    --ttf-band-lo x theta after the step's moves) keeps E, the exact tally there (lk A + u, the moves' spends) minus
    the low-rank accumulator's value (the part of each step's evidence the rank-r projection drops, and the part of a
    spend the low-rank spend misses); the moves are decided by A + E on the band, by A elsewhere. An entry entering the
    band starts at E = 0; one leaving it loses E. State: the band's flat indices (int64) and E (fp32). (Phase 1: the
    torch path, dense [N, K] temporaries and g from its factors; one batch per step.) Returns (U, moves)"""
    from .kernel import unpack_rows, pack_rows
    N, K = l.N, l.K
    A = U @ V.T
    bd = st.get(("bd", key))
    if bd is not None and A_prev is not None:
        idx, e = bd
        Ex = lk * (A_prev.view(-1)[idx] + e) + u.view(-1)[idx]       # the exact tally after this step's evidence
        A.view(-1)[idx] = Ex
    w0 = unpack_rows(l.wpacked, K).to(torch.int8)
    d = A.sign()
    fire = (A.abs() >= theta) & ((w0.float() + d).abs() <= 1)
    D = torch.where(fire, d, torch.zeros_like(d)); nf = fire.sum(); del d, fire
    l.wpacked.copy_(pack_rows(w0 + D.to(torch.int8))); del w0
    sp = c["spend"] * theta
    A.sub_(sp * D)                                                   # the exact spend (on the band; elsewhere A is replaced)
    U = U - sp * (D @ V); del D
    Alr = U @ V.T
    E = torch.zeros(N * K, device=U.device)
    if bd is not None and A_prev is not None:
        E[idx] = A.view(-1)[idx] - Alr.view(-1)[idx]
    del A
    score = (Alr.view(-1) + E).abs_(); del Alr
    n_ = max(1, int(c["band"] * N * K))
    score[score < c.get("band_lo", 0.5) * theta] = 0
    top = score.topk(n_, sorted=False)
    keep = top.values > 0
    idx = top.indices[keep].sort().values; del score, top, keep
    st[("bd", key)] = (idx, E[idx])
    return U, nf


def _orth(X):
    tf = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False      # (--tf32: the Gram products and QR need full fp32)
    try:
        with _rf("ttf.orth"):
            return _orth_(X)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf


STEP_FP32 = [False]   # --ttf-step-fp32: the accumulator's U in fp32 between a step's micro-batches (see _ts_layer_factored)
ORTH = ["qr"]   # --ttf-orth: qr (Householder) or spanqr (the spanqr package; --ttf-orth auto picks it where it runs)
SPANQR_MIN = [64]   # spanqr for ranks from this up (--ttf-orth spanqr / auto; 14 Nov, 4070 Ti Super: 1.4-2.4x faster than
                    # Householder already at rank 192, the sketch-warm basis [N, 0.75 k]; it was 256)
_SPANQR = [None]  # (the spanqr package's orth: robust shifted Cholesky QR, no host sync; above r 512 block Gram-Schmidt)


def _orth_(X):
    """orthonormal basis of the columns of X (tall, K x r): Householder QR, or spanqr's (--ttf-orth spanqr). Only the
    span matters to TTF (A = U V^T does not depend on the basis chosen)."""
    if ORTH[0] == "qr" or X.dtype != torch.float32 or X.shape[0] < X.shape[1]:
        return torch.linalg.qr(X)[0]
    # spanqr (github.com/oguzeldereli/spanqr: robust Cholesky QR with its own kernels, no host sync; above r 512 block
    # Gram-Schmidt over 256-column blocks). Widths: a multiple of 64 (<= 512) or of 256 (above); others are padded
    # with zero columns and the first r columns of Q kept (Cholesky QR is triangular, X = Q[:, :r] R[:r, :r], so
    # they span X; the padding's columns come out as arbitrary completing directions and are dropped). spanqr
    # 4986987 returns NaN at odd multiples of 32 (32, 96, 160 on a 4070 Ti Super, 9 Nov), hence 64. CPU, or K
    # below the padded width: Householder
    K, r = X.shape
    rp = -(-r // 64) * 64 if r <= 512 else -(-r // 256) * 256
    if not X.is_cuda or K < rp or r < SPANQR_MIN[0]:   # (0.8B at ranks 31-307 before --cuda-graph: all through
        return torch.linalg.qr(X)[0]                    # spanqr 16.1 vs 15.1 s/step; launch bound then)
    if ORTH[0] == "c2":   # (21 Nov: real accumulators have cond(U^T U) <= ~2e3: two shifted Cholesky-QR passes suffice)
        return _orth_c2(X if rp == r else torch.cat([X, X.new_zeros(K, rp - r)], 1))[:, :r].contiguous() if rp != r \
            else _orth_c2(X.contiguous())
    if _SPANQR[0] is None:
        from orth import orth as _o
        _SPANQR[0] = _o
    if rp == r:
        return _SPANQR[0](X.contiguous())
    Xp = X.new_zeros(K, rp); Xp[:, :r] = X
    return _SPANQR[0](Xp)[:, :r].contiguous()


DENSE_G = [False]   # --ttf-dense-g: the update from the dense gradient g = gy^T x (one int8 GEMM from the layer's int8
                    # factors with --ttf-upd-i8, else one bf16 GEMM), through the dense path (exact v sums, no sketch)
FAST1 = [True]      # the dense path's one-batch v sums and u in fused kernels (False: the torch expressions; tests)


class _RowBlock:
    """--fuse-proj split: rows a:b of a fused layer (q / k / v, gate / up) as a layer of its own for the update: its own
    accumulator, v and rank; the trits are a view of the fused layer's packed rows (fired in place)"""
    def __init__(self, l, a, b):
        self.parent, self.a, self.b = l, a, b
        self.N, self.K = b - a, l.K
        self.track = False
        self.ts_rank = getattr(l, "ts_rank", None)
        self._ts_host = getattr(l, "_ts_host", True)

    @property
    def wpacked(self):
        return self.parent.wpacked[self.a:self.b]

    def _after_fire(self, dnnz):
        self.parent._after_fire(dnnz)


SPLIT_BLOCKS = [False]   # --fuse-proj split


def _row_blocks(l):
    if not SPLIT_BLOCKS[0] or getattr(l, "row_blocks", None) is None:
        return None
    b = l.__dict__.get("_rblk")
    if b is None:
        b, a = [], 0
        for n_ in l.row_blocks:
            b.append(_RowBlock(l, a, a + n_)); a += n_
        l.__dict__["_rblk"] = b
    return b


def _dense_g_of(fg, c):
    """--ttf-dense-g: g = gy^T x fp32 [N, K] from the backward's factors (gy, x[, I8Factors]); data parallel: the mean"""
    gy, x = fg[:2]
    F8 = fg[2] if len(fg) > 2 else None
    with _rf("ttf.dense_g"):
        if F8 is not None:
            from . import i8upd
            g = i8upd.dense_g(F8)
        else:
            g = (torch.mm(gy.T, x, out_dtype=torch.float32) if gy.is_cuda and gy.dtype == torch.bfloat16
                 else gy.T.float() @ x.float())
    return _dpm(g)




def _orth_c2(X):
    """--ttf-orth c2: Cholesky QR, two passes on spanqr's kernels (its cooperative Cholesky with clamped
    pivots: no breakdown, no host sync; its triangular solve), the Gram by cuBLAS in fp32, the first pass shifted by
    1e-7 ||G||_F. Two passes leave orthogonality at fp32 rounding for cond(X) up to ~1e3-1e4 (measured on the 110M
    combo checkpoint 21 Nov: cond(U) <= 42, so cond(X) ~ cond(U^T U) <= ~2e3); spanqr's 3 passes + 2 polish steps are
    built for any conditioning. Zero / dependent columns come out as arbitrary directions only if the clamp lifts them
    (the first update's X is a random projection: full rank)"""
    from candidates import kchol, tri
    from candidates.kcholqr import _pow2_scale
    K, r = X.shape
    s = _pow2_scale(torch.linalg.vector_norm(X, ord=float("inf"))).reshape(1)
    Y = X
    for p in range(2):
        G = tri.gram_f(Y, s=s) if p == 0 else Y.T @ Y
        nrm = torch.linalg.matrix_norm(G)
        if p == 0:
            G.diagonal().add_(1e-7 * nrm)
        L, Li = kchol.chol32(G, (1e-8 * nrm + 1e-30).reshape(1))
        Y = tri.trsm_f(Y, L, Li, s=s if p == 0 else None)
    return Y


DEFER = [None]   # --pipe, a stage after the first: the last micro-batch's per-layer updates collected here (qwen.pp_train)


SKIP = object()     # a grad hook's return value: this call updates nothing (the layer's state and trits stay)
GRAD_HOOKS = []     # fn(l, g, state, c) -> None (observe), a gradient (replaces g, same form: dense or (gy, x)) or SKIP;
                    # called in order for every layer update (main layers, int-k matrices, the ternary embedding;
                    # not for ts_frozen layers; under --pipe once, when the deferred update runs). For analysis and
                    # experiment plug-ins (--ext), in place of patching ts_layer: the trainer holds its own reference to
                    # ts_layer (and runs as __main__ under python -m ttf.train), so a patched module attribute is not
                    # what it calls; this list is read by the one ts_layer there is.


def add_grad_hook(fn):
    """register fn in GRAD_HOOKS (returns fn, so it works as a decorator); remove_grad_hook(fn) takes it out"""
    GRAD_HOOKS.append(fn)
    return fn


def remove_grad_hook(fn):
    if fn in GRAD_HOOKS:
        GRAD_HOOKS.remove(fn)


BATCH = [False]   # --ttf-batch-update
BATCH_N = [12]    # --ttf-batch-update N: a group's update runs once N layers of one shape are queued
BATCH_VEC = [True]     # --ttf-batch-update: the group's per-layer bookkeeping (the v sums, the scales, the fp12s store) as
# stacked tensor ops: the same elementwise arithmetic, about half the kernel launches (the 0.8B conversion step was
# CPU-bound on ~20k small update kernels; 22 Nov); False: the per-layer loops
BATCH_BF16 = [False]   # --ttf-batch-bf16: the turn's two big products (g with the bases) on the bf16 tensor cores
BATCH_F16 = [False]    # --ttf-batch-f16: the turn's r x r products and the batched orth on the fp16 tensor cores (fp32 sums,
                       # each operand scaled by a power of two per matrix; Cholesky and the triangular inverse in fp32)
BATCHQ = {}       # the deferred (layer, dense g, state, settings) of this backward, by group key


def _bkey(l, state, c):
    ra = min(getattr(l, "ts_rank", None) or c["r"], l.N, l.K)
    return (l.N, l.K, ra, c["lr_ratio"], c["tau"], c["b2"], id(state), c.get("store_a", ""))


def _batchable(l, g, state, c):
    """the one-batch dense path with its fused kernels, a layer with state already (not its first update), nothing
    that needs the per-layer path (micro-batches, offload, int-k codes, flip tracking, frozen start, --pipe)"""
    if not (g.is_cuda and g.dtype == torch.float32 and FAST1[0] and FIRE_FUSED[0] and DEFER[0] is None):
        return False
    if int(c.get("micro") or 1) > 1 or c.get("vdiag") or c.get("offload") or c.get("band") or c.get("hspend"):
        return False
    if getattr(l, "codes", None) is not None or not hasattr(l, "_after_fire") or getattr(l, "track", False):
        return False
    if c.get("start") and c.get("step", 0) < c["start"]:
        return False
    key = id(l)
    return key in state and not is_dense_state(state[key])


def _basis_cholesky(G):
    """A singular Gram must not feed an invalid factor into a triangular solve."""
    L, info = torch.linalg.cholesky_ex(G)
    failed = (info != 0)[:, None, None]
    eye = torch.eye(G.size(-1), dtype=G.dtype, device=G.device)
    return torch.where(failed, eye, L), failed


def _valid_basis(Y, previous, failed):
    # The half-precision inverse can overflow even with a successful factorization.
    # Retain just that layer's previous basis. It still receives the new evidence.
    norm = torch.linalg.vector_norm(Y, ord=float("inf"), dim=(1, 2), keepdim=True)
    return torch.where(failed | ~torch.isfinite(norm), previous, Y)


def _borth(X, previous):
    """orthonormal bases of a batch of tall X [B, K, r]: two Cholesky QR passes (the first shifted by 1e-7 ||G||_F), the
    Gram and the triangular solve in full fp32 (torch batched Cholesky / trsm); only the span matters to TTF"""
    tf = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        Y = X
        for p in range(2):
            G = Y.transpose(1, 2) @ Y
            if p == 0:
                G.diagonal(dim1=1, dim2=2).add_(1e-7 * torch.linalg.matrix_norm(G).reshape(-1, 1))
            L, bad = _basis_cholesky(G)
            failed = bad if p == 0 else failed | bad
            Y = torch.linalg.solve_triangular(L, Y.transpose(1, 2), upper=False).transpose(1, 2)
        return _valid_basis(Y, previous, failed)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf


def _p2(X):
    """a power of two per matrix of X [B, ., .] near its largest |entry| (shape [B, 1, 1]): X / s fits fp16"""
    m = torch.linalg.vector_norm(X, ord=float("inf"), dim=(1, 2), keepdim=True)
    return torch.exp2(torch.round(torch.log2(m.clamp_min(1e-30))))


def _h16(X, s=None):
    """fp16 copy of X [B, M, N] (fp32), divided by s [B, 1, 1] (a power of two: exact) in the same pass"""
    if s is None:
        return X.half()
    from .kernel import scale_half
    return scale_half(X, s)


def _borth16(X, previous):
    """_borth with the Grams and the solves on the fp16 tensor cores: two Cholesky QR passes, Y <- Yh L^-T with L the
    fp32 Cholesky factor of the fp16 Gram (L^-1 by an fp32 triangular solve, r x r). The first pass's X scaled by a
    power of two per matrix (fp16 range); the second's Y has orthonormal-scale columns. Orthogonality ~3e-4 rms (b27
    shapes; the fp12s store's own rounding of the basis: 1.9e-3)"""
    Y = X
    for p in range(2):
        Yh = _h16(Y, _p2(Y) if p == 0 else None)
        G = torch.bmm(Yh.transpose(1, 2), Yh, out_dtype=torch.float32)
        if p == 0:
            G.diagonal(dim1=1, dim2=2).add_(1e-7 * torch.linalg.matrix_norm(G).reshape(-1, 1))
        L, bad = _basis_cholesky(G)
        failed = bad if p == 0 else failed | bad
        Li = torch.linalg.solve_triangular(L, torch.eye(L.shape[-1], device=L.device).expand_as(L), upper=False)
        Y = torch.bmm(Yh, Li.transpose(1, 2).half(), out_dtype=torch.float32)
    return _valid_basis(Y, previous, failed)


def ts_flush():
    """--ttf-batch-update: the deferred layers' updates, grouped by shape and settings: v, then the basis turn on the
    whole group at once (u = -lr a_i g_ij b_j with 1 / sqrt(v) = a_i b_j, never formed: u^T U = -lr b (g^T (a U)),
    u V' = -lr a (g (b V'))), the batched orth, then each layer's fused firing and spend. The same update as ts_layer's
    dense path up to rounding (and its eps 1e-8 in u, below any v that occurs)"""
    groups = list(BATCHQ.values())
    BATCHQ.clear()
    with _rf("ttf.batch"):
        for its in groups:
            _flush_group(its)


def _enc12_stack(Xs):
    """the fp12s store of each matrix of Xs [n, N, r] (r even): [(codes, scale)] as _store_codec("fp12s") gives them one
    matrix at a time (the same per-column scales and codes), the group packed in one kernel call side by side"""
    from .kernel import pack12_scaled
    n, N, r = Xs.shape
    sc = Xs.abs().amax(1, keepdim=True).clamp_min(1e-30) / 32768                  # [n, 1, r]
    P = pack12_scaled(Xs.float().permute(1, 0, 2).reshape(N, n * r), sc.reshape(1, n * r))
    w = 3 * (r // 2)
    return [(P[:, i * w:(i + 1) * w].contiguous(), sc[i]) for i in range(n)]


def _flush_group(its):
    from .kernel import sq_sums, ttf_fire
    l0, g0, state, c0 = its[0]
    lr_ratio, tau, b2 = c0["lr_ratio"], c0["tau"], c0["b2"]
    lk = 1 - 1 / tau
    st = state.setdefault("_ts", {})
    dev = g0.device
    sa = _store_codec(c0.get("store_a", ""))
    a_, b_, Us, Vs = [], [], [], []
    vec = BATCH_VEC[0] and g0.is_cuda
    if vec:
        tt = [_micro_t(l, st, id(l), 1, c) for l, _, _, c in its]
        have = [("v", id(l)) in st for l, _, _, _ in its]
        vec = len(set(tt)) == 1 and (all(have) or not any(have))
        if not vec:      # (undo the counts: the loop below takes them again)
            for (l, _, _, _), t_ in zip(its, tt):
                st[("t", id(l))] = t_ - 1
    if vec:
        sq = [sq_sums(g) for _, g, _, _ in its]
        rsq = torch.stack([q[0] for q in sq]); csq = torch.stack([q[1] for q in sq]); del sq
        if have[0]:
            pr = [_host_get(st, ("v", id(l)), dev, False) for l, _, _, _ in its]
            R = torch.stack([q[0] for q in pr]); C = torch.stack([q[1] for q in pr]); del pr
            R = b2 * R + (1 - b2) * (rsq / l0.K); C = b2 * C + (1 - b2) * (csq / l0.N)
        else:
            R, C = (1 - b2) * (rsq / l0.K), (1 - b2) * (csq / l0.N)
        for i, (l, _, _, _) in enumerate(its):
            _host_put(st, ("v", id(l)), (R[i], C[i]), False)
        m = torch.stack([R[i].mean() for i in range(len(its))]).clamp_min(1e-30)
        A = (m[:, None] / R.clamp_min(1e-30)).sqrt()[:, :, None]
        Bc = (C / (1 - b2 ** tt[0])).clamp_min(1e-30).rsqrt()[:, :, None]
        for l, _, _, _ in its:
            U, V = _load_pair(_host_get(state, id(l), dev, False))
            Us.append(U); Vs.append(V)
    for l, g, _, c in (() if vec else its):
        key = id(l); t = _micro_t(l, st, key, 1, c)
        _rsq, _csq = sq_sums(g)
        if ("v", key) in st:
            R, C = _host_get(st, ("v", key), dev, False); R = b2 * R + (1 - b2) * (_rsq / l.K); C = b2 * C + (1 - b2) * (_csq / l.N)
        else:
            R, C = (1 - b2) * (_rsq / l.K), (1 - b2) * (_csq / l.N)
        _host_put(st, ("v", key), (R, C), False)
        m = R.mean().clamp_min(1e-30)
        a_.append((m / R.clamp_min(1e-30)).sqrt()); b_.append((C / (1 - b2 ** t)).clamp_min(1e-30).rsqrt())
        U, V = _load_pair(_host_get(state, key, dev, False))
        Us.append(U); Vs.append(V)
    lp = torch.bfloat16 if BATCH_BF16[0] else torch.float32   # (g is an int8 product: bf16 keeps what it has)
    G = torch.empty((len(its),) + tuple(g0.shape), dtype=lp, device=dev)
    for i, it in enumerate(its):
        G[i].copy_(it[1])
    its = [(l, None, s_, c) for l, _, s_, c in its]     # (the per-layer g freed)
    if not vec:
        A = torch.stack(a_)[:, :, None]; Bc = torch.stack(b_)[:, :, None]
    U = torch.stack(Us).float().mul_(lk); V = torch.stack(Vs).float()
    del Us, Vs, a_, b_
    P = torch.bmm(G.transpose(1, 2), (A * U).to(lp), out_dtype=torch.float32) if lp != torch.float32 else \
        torch.bmm(G.transpose(1, 2), A * U)
    if BATCH_F16[0]:   # (U scaled by a power of two per matrix, one fp16 copy for both of its products; V, Vn and
        # V^T Vn have orthonormal-scale entries, U^T U is r x r)
        sU = _p2(U); Uh = _h16(U, sU); Vh = V.half()
        UtU = torch.bmm(Uh.transpose(1, 2), Uh, out_dtype=torch.float32)
        sM = _p2(UtU)
        X = P.mul_(Bc).mul_(-lr_ratio).add_(torch.bmm(Vh, (UtU / sM).half(), out_dtype=torch.float32).mul_(sM * sU * sU))
        del UtU
    else:
        X = torch.baddbmm(P.mul_(Bc).mul_(-lr_ratio), V, torch.bmm(U.transpose(1, 2), U))
    del P
    Vn = _borth16(X, V) if BATCH_F16[0] else _borth(X, V)
    del X
    Q = torch.bmm(G, (Bc * Vn).to(lp), out_dtype=torch.float32) if lp != torch.float32 else torch.bmm(G, Bc * Vn)
    if BATCH_F16[0]:
        VtV = torch.bmm(Vh.transpose(1, 2), Vn.half(), out_dtype=torch.float32)
        U = Q.mul_(A).mul_(-lr_ratio).add_(torch.bmm(Uh, VtV.half(), out_dtype=torch.float32).mul_(sU))
        del Uh, Vh, VtV
    else:
        U = torch.baddbmm(Q.mul_(A).mul_(-lr_ratio), U, torch.bmm(V.transpose(1, 2), Vn))
    del G, V, Q
    e12 = vec and sa is not None and c0.get("store_a", "") == "fp12s" and U.shape[-1] % 2 == 0
    Un = []
    for i, (l, g, _, c) in enumerate(its):
        key = id(l)
        th_ = _dv(c, "theta", c["theta"])
        Ui, Vi = U[i], Vn[i]
        DV, nf, dnnz = ttf_fire(Ui, Vi, l.wpacked, l.K, th_)
        DV = _dpm(DV)
        l._after_fire(dnnz)
        Ui = Ui - c["spend"] * (th_ * DV); del DV
        if e12:
            Un.append(Ui)
        else:
            _host_put(state, key, _store_pair(sa, Ui, Vi.clone()) if sa else (Ui, Vi.clone()), False)
        st["_nf"] = st.get("_nf", 0) + nf; st["_nt"] = st.get("_nt", 0) + l.N * l.K
    if e12:
        with _rf("ttf.codec"):
            cu, cv = _enc12_stack(torch.stack(Un)), _enc12_stack(Vn)
        for i, (l, _, _, _) in enumerate(its):
            _host_put(state, id(l), cu[i] + cv[i], False)


def _mag_grads(l, g):
    """--mag-fused: the float adapter a = (xs B) A^T's gradients from the dense TTF gradient G = sum_t gy_t x_t^T
    (gy = bf16(g r) beta, x the int8 codes x row scale): dA = sum_t gt_t h_t^T = G B / beta, dB = sum_t x_t gh_t^T =
    G^T A / beta (A, B the forward's bf16 copies); added to .grad (micro-batches sum)"""
    bb, Ab, Bb = l._mag_pend
    l._mag_pend = None
    ib = 1.0 / bb.float()
    for p_, v_ in ((l.mag_A, torch.mm(g, Bb.float()).mul_(ib)), (l.mag_B, torch.mm(g.t(), Ab.float()).mul_(ib))):
        v_ = v_.to(p_.dtype)
        if p_.grad is None:
            p_.grad = v_
        else:
            p_.grad.add_(v_)


def ts_layer(l, g, state, c):
    """one layer of TTF (the no-momentum update): g is this layer's gradient (fp32), or its factors (gy, x) with
    --dw factored; c holds the settings and lr_ratio. Called from the layer's backward right after its input gradient
    is computed, so only one layer's fp32 gradient exists at a time.
    Per layer: v, the factored row x column EMA of g^2 (decay b2); u = -lr_ratio g / sqrt(v); A, the accumulator, rank
    r: A <- (1 - 1 / tau) A + u projected on its basis (V turns with the evidence); a trit moves by sign(A_ij)
    when |A_ij| >= theta (and stays in {-1, 0, 1}), and the move spends theta: A -= theta D (kept low-rank: U -= theta
    D V). With one dense gradient and full rank the update uses A directly. With --accum M > 1 every micro-batch's u enters the accumulator, normalised by the v of the steps before;
    v, the basis turn (_acc_turn), the firing and the spend once per step, on the last micro-batch."""
    from .kernel import unpack_rows, pack_rows
    if getattr(l, "ts_frozen", False):   # (a plug-in's frozen layer: its trits stay, no state)
        return
    _tm = getattr(l, "ts_theta_mult", 1.0)   # (--tern-adapter-theta-mult: the adapter layers' own bar)
    if _tm != 1.0 and "theta" in c:
        c = dict(c, theta=c["theta"] * _tm)
    if DEFER[0] is not None and getattr(l, "_ts_final", True) and int(c.get("micro") or 1) > 1:
        DEFER[0].append((l, g, state, c))   # (run after the stage's input gradient is sent: same inputs, later)
        return
    for h_ in GRAD_HOOKS:                # (after the defer: a deferred update calls ts_layer again, hooks run once)
        r_ = h_(l, g, state, c)
        if r_ is SKIP:
            return
        if r_ is not None:
            g = r_
    if not torch.is_tensor(g) and DENSE_G[0]:   # --ttf-dense-g: the dense gradient from the factors, then the dense path
        g = _dense_g_of(g, c)
        if getattr(l, "_mag_pend", None) is not None:   # --mag-fused: the float adapter's gradients from this g
            _mag_grads(l, g)
        blk = _row_blocks(l)
        if blk is not None:              # --fuse-proj split: each sub-layer's rows keep their own accumulator and v
            for p_ in blk:
                ts_layer(p_, g[p_.a:p_.b], state, c)
            return
    if not torch.is_tensor(g):           # --dw factored: the backward passed (gy, x) instead of the dense gradient
        return _ts_layer_factored(l, g, state, c)
    # A full-rank accumulator fits in fewer entries than its two factors.
    # Keep the INT8 gradient and skip the redundant basis turn. At full
    # width X can be singular, so batched Cholesky QR can lose the update.
    r = getattr(l, "ts_rank", None) or c["r"]
    M_ = int(c.get("micro") or 1)
    # A rank reduction on resume can also retain a dense state at the storage break-even.
    key = id(l)
    was_dense = key in state and is_dense_state(state[key])
    direct = (DENSE_G[0] and M_ == 1 and getattr(l, "codes", None) is None
              and dense_acc(l, r) and (r >= min(l.N, l.K) or was_dense))
    if not direct and BATCH[0] and _batchable(l, g, state, c):
        k_ = _bkey(l, state, c)
        BATCHQ.setdefault(k_, []).append((l, g, state, c))   # (inside the backward, overlapping it), the rest after it
        if len(BATCHQ[k_]) >= BATCH_N[0]:
            with _rf("ttf.batch"):
                _flush_group(BATCHQ.pop(k_))
        return
    lr_ratio, theta, tau, b2 = c["lr_ratio"], c["theta"], c["tau"], c["b2"]
    final_ = getattr(l, "_ts_final", True) if M_ > 1 else True   # firing and the spend only on the last one
    b2o = b2
    if M_ > 1:
        b2 = b2 ** (1.0 / M_)
    sa = _store_codec(c.get("store_a", ""))                                            # --ttf-store: real storage
    st = state.setdefault("_ts", {})
    off, dev = (c.get("offload", False) if getattr(l, "_ts_host", True) else False), g.device  # --ttf-offload async (--ttf-offload-keep)
    t = _micro_t(l, st, key, M_, c)
    if was_dense and not direct:
        raise SystemExit("--dw dense: this layer's TTF state is a dense accumulator (a --dw factored run's, "
                         "update.dense_acc); resume it with --dw factored")
    mic_nm = M_ > 1
    if mic_nm:    # --accum M > 1: the accumulator takes every micro-batch's u, normalised by the v of the steps before
        # (this step's v needs all of its micro-batches); on the first step there is none, so each micro-batch uses its
        # own g^2 x M^2 (each g_i carries the loss / M). Firing and the spend once per step, on the last one. As Adam's
        # v includes the current gradient (which bounds a step at 1 / sqrt(1 - beta2) per weight), this micro-batch's
        # own square (x M^2, the batch's scale) joins with weight 1 - beta2; without it a gradient spike passes into the
        # accumulator whole (110M: a 6% flip burst at step ~55, 5.64 vs 4.42 at 600 steps)
        ts_ = (t - 1) // M_
        if g.is_cuda:   # one pass for both sums of g^2 (rounding-level differences only)
            from .kernel import sq_sums as _sq_sums
            _rsq, _csq = _sq_sums(g)
            r0, c0 = _rsq * (M_ * M_ / l.K), _csq * (M_ * M_ / l.N)
        else:
            _rsq = None
            r0, c0 = torch.linalg.vector_norm(g, dim=1).square_().mul_(M_ * M_ / l.K), \
                torch.linalg.vector_norm(g, dim=0).square_().mul_(M_ * M_ / l.N)
        if ("v", key) in st and ts_ > 0:
            R0, C0 = _host_get(st, ("v", key), dev, off)
            bc_ = 1 - b2o ** ts_
            r0 = b2o * R0 / bc_ + (1 - b2o) * r0; c0 = b2o * C0 / bc_ + (1 - b2o) * c0; del R0, C0
        if g.is_cuda:     # the fused kernel: u in one pass, sqrt(v) never formed (bit-identical to the expression below)
            sq_prev = (r0, c0, r0.mean().clamp_min(1e-30))
        else:
            sq_prev = (r0[:, None] * c0[None, :] / r0.mean().clamp_min(1e-30)).sqrt_()
        del r0, c0
    fs_ = mic_nm and _rsq is not None and not c.get("vdiag")   # the fused sums stand in for g^2's means
    f1_ = not mic_nm and g.is_cuda and not c.get("vdiag") and FAST1[0]   # one batch on the GPU: sq_sums + ttf_u
    g2 = None if (fs_ or f1_) else g * g
    if M_ > 1:    # --accum M > 1: v is the batch's, stepped once per step with the step's beta2 as without micro-batches:
        # row / column means of (sum_i g_i)^2 = the micro-batches' own squares + 2 <g_i, sum of earlier g_i'>, the
        # cross terms through a k-dim random sketch of the running sum (unbiased; k (N + K) floats, held within the step)
        Sr, Sc = _micro_sketch(l, dev, (t - 1) // M_)
        PS, SP, rs, cs, ds, es = st.pop(("mx", key), None) or (0, 0, 0, 0, 0, 0)
        gS, Sg = g @ Sr, Sc @ g
        d1, d0 = (_rsq / l.K, _csq / l.N) if fs_ else (g2.mean(1), g2.mean(0))
        rs = rs + d1 + (2.0 / l.K) * (gS * PS).sum(1) if torch.is_tensor(PS) else d1
        cs = cs + d0 + (2.0 / l.N) * (Sg * SP).sum(0) if torch.is_tensor(SP) else d0
        ds, es = ds + d1, es + d0
        PS, SP = PS + gS, SP + Sg
        del gS, Sg, d1, d0
        if final_:
            rs, cs = torch.maximum(rs, ds / M_), torch.maximum(cs, es / M_)   # sketch noise: never below pure noise
            if ("v", key) in st:
                R, C = _host_get(st, ("v", key), dev, off); R = b2o * R + (1 - b2o) * rs; C = b2o * C + (1 - b2o) * cs
            else:
                R, C = (1 - b2o) * rs, (1 - b2o) * cs
            _host_put(st, ("v", key), (R, C), off)
            turn_ = (SP.T, PS) + _step_scale(R, C, b2o, t // M_)       # (Sc sum g)^T, (sum g) Sr: the basis turn's sketches
            # the full [N, K] v only where it is read: --ttf-vdiag (the micro-batch u uses the factored v of the steps before)
            v = R[:, None] * C[None, :] / R.mean().clamp_min(1e-30) / (1 - b2o ** (t // M_)) if c.get("vdiag") else None
        else:
            _keep(st, ("mx", key), (PS, SP, rs, cs, ds, es)); v = None
        del PS, SP
    elif f1_:     # (the same v; its row / column means of g^2 from one pass, u below without the [N, K] v)
        from .kernel import sq_sums as _sq_sums
        _rsq, _csq = _sq_sums(g)
        if ("v", key) in st:
            R, C = _host_get(st, ("v", key), dev, off); R = b2 * R + (1 - b2) * (_rsq / l.K); C = b2 * C + (1 - b2) * (_csq / l.N)
        else:
            R, C = (1 - b2) * (_rsq / l.K), (1 - b2) * (_csq / l.N)
        _host_put(st, ("v", key), (R, C), off)
        sq1 = (R, C / (1 - b2 ** t), R.mean().clamp_min(1e-30)); v = None
    else:
        if ("v", key) in st:
            R, C = _host_get(st, ("v", key), dev, off); R = b2 * R + (1 - b2) * g2.mean(1); C = b2 * C + (1 - b2) * g2.mean(0)
        else:
            R, C = (1 - b2) * g2.mean(1), (1 - b2) * g2.mean(0)
        _host_put(st, ("v", key), (R, C), off)
        v = R[:, None] * C[None, :] / R.mean().clamp_min(1e-30) / (1 - b2 ** t)
    if c.get("vdiag") and v is not None:   # --ttf-vdiag: this step's g^2 against the second moment it is divided by
        sp_ = float(g2.mean() / v.mean().clamp_min(1e-30)); _ts_rec(st, "g2_over_v", sp_); _ts_recmax(st, "g2_over_v", sp_)
    del g2
    # u: the full-rank Adam-normalised gradient (no short momentum: the accumulator's own rank-r projection filters the
    # noise; its long-run sum is what a momentum would hold)
    if mic_nm and isinstance(sq_prev, tuple):
        from .kernel import ttf_u as _ttf_u
        u = _ttf_u(g, sq_prev[0], sq_prev[1], sq_prev[2], lr_ratio)
    elif f1_:
        from .kernel import ttf_u as _ttf_u
        u = _ttf_u(g, sq1[0], sq1[1], sq1[2], lr_ratio); del sq1
    else:
        u = -g / ((sq_prev if mic_nm else v.sqrt()) + 1e-8) * lr_ratio
    if mic_nm:
        del sq_prev
    if c.get("vdiag"):    # |u| / lr_ratio: rms, and the largest entry (a spike the leaky sum turns into a burst)
        ua_ = u.abs() / max(lr_ratio, 1e-12)
        _ts_rec(st, "u_rms", float(ua_.pow(2).mean().sqrt())); m_ = float(ua_.max())
        _ts_rec(st, "u_max", m_); _ts_recmax(st, "u_max", m_)
        _ts_rec(st, "u_gt4", float((ua_ > 4).float().mean())); del ua_
    if c.get("start") and c.get("step", 0) < c["start"]:   # --ttf-start S: the trits stay frozen (no evidence kept,
        del u, v                                             # nothing fires) until step S; v keeps learning
        return
    del v
    ra = min(r, l.N, l.K)
    lk = 1 - 1 / tau   # the leak: a memory of tau steps, whatever the step scale (since 6 Nov 2026)
    if direct:
        if key in state:
            saved = _host_get(state, key, dev, off)
            previous = load_dense(saved, l)
            if not was_dense and not torch.isfinite(previous).all():
                raise ValueError("Non-finite accumulator in the old checkpoint. Restart from a clean checkpoint or a fresh run.")
            u.add_(previous, alpha=lk)
        return _fire_dense(l, u, state, st, key, theta, c, sa, off)
    if mic_nm and key in state:   # --accum M > 1: the basis stays fixed within the step (every micro-batch's u is projected
        # on it: U += u_i V), and turns once, on the last micro-batch (_acc_turn); turning it per micro-batch lets each
        # micro-batch's noisier u rotate the evidence away (Qwen 0.8B, 1 x 16: +0.09 train loss by step 500, acc_q08a)
        U, V = _load_pair(_host_get(state, key, dev, off))
        if (t - 1) % M_ == 0:
            U = U * lk
        U = U + u @ V
        if final_:
            SPt, PS_, ia_, ib_ = turn_
            U, V = _acc_turn(U, V, _sketch_cross(U, SPt, Sc, ia_, ib_, lr_ratio))
    elif key not in state:
        gen = torch.Generator(device=g.device).manual_seed(4_000_001 + 2 * getattr(l, "_ts_idx", 0))
        V = _orth(u.T @ torch.randn(l.N, ra, device=g.device, generator=gen))
        U = u @ V
    else:
        U, V = _load_pair(_host_get(state, key, dev, off))
        U = U * lk                                    # the step is one batch: the turn from U_0 (_acc_turn), exact
        Vn = _orth(V @ (U.T @ U) + u.T @ U)
        U = U @ (V.T @ Vn) + u @ Vn; V = Vn
    if mic_nm and not final_:   # --accum M > 1: not the last micro-batch: keep the accumulator, no firing
        _host_put(state, key, _store_pair(sa, U, V) if sa else (U, V), off)
        return
    del u
    codes = getattr(l, "codes", None)         # int-k codes (intk_emb.IntKMatrix: levels 0 .. l.levels) instead of trits
    if codes is None and FIRE_FUSED[0] and dev.type == "cuda" and U.dtype == torch.float32 and hasattr(l, "_after_fire"):
        # (the factored path's fused firing: A, the moves, the repack and D V in one pass; A never formed)
        from .kernel import ttf_fire
        before = l.wpacked.clone() if l.track else None
        th_ = _dv(c, "theta", theta)
        DV, nf, dnnz = ttf_fire(U, V, l.wpacked, l.K, th_)
        DV = _dpm(DV)
        l._after_fire(dnnz)
        U = U - c["spend"] * (th_ * DV); del DV
        _host_put(state, key, _store_pair(sa, U, V) if sa else (U, V), off)
        st["_nf"] = st.get("_nf", 0) + nf; st["_nt"] = st.get("_nt", 0) + l.N * l.K
        if before is not None:
            l._record_flips(before, l.wpacked)
        return
    A = U @ V.T
    w0 = codes if codes is not None else unpack_rows(l.wpacked, l.K).to(torch.int8)
    d = A.sign()
    if codes is not None:
        nw = w0.float() + d
        fire = (A.abs() >= theta) & (nw >= 0) & (nw <= l.levels); del nw
    else:
        fire = (A.abs() >= theta) & ((w0.float() + d).abs() <= 1)
    del A
    before = l.wpacked.clone() if l.track else None
    D = torch.where(fire, d, torch.zeros_like(d))
    nf = fire.sum()                           # a device tensor: no host sync per layer
    if codes is not None:
        codes.add_(D.to(torch.int8))
    else:
        l.wpacked.copy_(pack_rows(w0 + D.to(torch.int8)))   # int8 add: exact, no [N, K] fp32 temporary
    U = U - c["spend"] * (theta * (D @ V))
    _host_put(state, key, _store_pair(sa, U, V) if sa else (U, V), off)
    st["_nf"] = st.get("_nf", 0) + nf; st["_nt"] = st.get("_nt", 0) + fire.numel()
    if before is not None:
        l._record_flips(before, l.wpacked)


def _mmb(A, B):
    """A (bf16, the factor) @ B on the bf16 tensor cores with fp32 accumulation and output (B rounded to bf16, as the
    dense path rounds the weight gradient to bf16)"""
    if A.dtype != torch.bfloat16:
        return A @ B
    if not A.is_cuda:        # (CPU: no mm with out_dtype; the same bf16 rounding of B, fp32 products)
        return A.float() @ B.to(A.dtype).float()
    return torch.mm(A, B.to(A.dtype), out_dtype=torch.float32)


def _fg_mm_r(fg, a, W):
    """u @ W for u = -lr diag(a) g diag(b), g = gy^T x, without g: -lr a * (gy^T (x (b W))) (fp32; W is K x r)"""
    gy, x, b = fg[:3]
    if len(fg) > 3 and fg[3] is not None:      # --ttf-upd-i8: on the int8 tensor cores (i8upd)
        from . import i8upd
        return i8upd.mm_r(fg[3], a, b, W)
    return a[:, None] * _mmb(gy.T, _mmb(x, b[:, None] * W))


def _fg_add_r(U, fg, a, W, alpha, cs=1.0):
    """cs U + alpha (a * (gy^T (x (b W)))), the accumulator's term from one micro-batch (cs: the step's leak on its first
    one): with bf16 factors in fewer passes (b W written straight to bf16, x (b W) out of the GEMM in bf16, the second
    product, the scale and the add in one kernel: kernel.acc_gemm); the same products, rounded at the same points,
    except the GEMM's bf16 output and the fp32 order"""
    gy, x, b = fg[:3]
    if (len(fg) > 3 and fg[3] is not None) or gy.dtype != torch.bfloat16 or x.dtype != torch.bfloat16:
        return cs * U + alpha * _fg_mm_r(fg, a, W)
    bw = torch.empty(W.shape, dtype=torch.bfloat16, device=W.device)
    torch.mul(b[:, None], W, out=bw)
    if gy.is_cuda:
        from .kernel import acc_gemm
        return acc_gemm(gy, torch.mm(x, bw), None, a, U, cs, alpha)
    return torch.addcmul(cs * U, a[:, None], torch.mm(gy.T, torch.mm(x, bw), out_dtype=torch.float32), value=alpha)


def _fg_mm_l(fg, a, W):
    """u^T @ W (W is N x r) without g: -lr b * (x^T (gy (a W))) (the -lr is applied by the caller)"""
    gy, x, b = fg[:3]
    if len(fg) > 3 and fg[3] is not None:
        from . import i8upd
        return i8upd.mm_l(fg[3], a, b, W)
    return b[:, None] * _mmb(x.T, _mmb(gy, a[:, None] * W))


DP_REDUCE = [None]     # data parallel (set by train.py): t -> the mean of t over the ranks, in place


def _dpm(t):
    """data parallel: every quantity the factored update reads from g is linear in g, so the ranks' products averaged
    are the products of the mean gradient: each rank then runs the same update and moves the same trits"""
    if DP_REDUCE[0] is not None:
        DP_REDUCE[0](t)
    return t


def _layer_gen(l, dev):
    """the layer's own random generator on dev, made once (a CUDA generator costs ~20 us to build; the callers re-seed it,
    which resets its whole state, so the numbers are those of a fresh one)"""
    g = getattr(l, "_ts_gen", None)
    if g is None or g.device != dev:
        g = l._ts_gen = torch.Generator(device=dev)
    return g


def _row_sketch(l, dev, gen, k, c, Q=None, R=None):
    """Sc [k, N] with E[Sc^T Sc] = I, fixed within a step (gen seeded by the step): dense normal / sqrt(k). Q [N, kw]
    orthonormal (--dw-sketch-warm, the accumulator's range from the step before): Sc = [Q^T; R (I - Q Q^T)] with R the
    k - kw random rows, so Sc^T Sc's expectation is Q Q^T + (I - Q Q^T) = I and the sketched products are exact on Q"""
    kr = k - (Q.shape[1] if Q is not None else 0)
    if R is None:   # (R given: drawn before a --cuda-graph capture by draw_step_sketches, the same numbers)
        R = torch.randn(kr, l.N, device=dev, generator=gen) / kr ** 0.5
    if Q is None:
        return R
    Q = Q.float()
    return torch.cat([Q.T, R - (R @ Q) @ Q.T])


_SK = {}   # --cuda-graph: id(layer) -> (step index, Sr, the row sketch's random rows R, the warm basis' random matrix)


def draw_step_sketches(layers, state, c, ts=None):
    """--cuda-graph, before a step's capture: each factored layer's random numbers for the step (a CUDA generator cannot
    be re-seeded inside a capture), drawn as _ts_layer_factored draws them: the layer's generator seeded by the step,
    Sr then R; the --dw-sketch-warm matrix from its own seed. Layers with no step before (no index yet) are skipped
    (the capture then stops with an error: the warm-up steps make every layer's state). ts: the step's index (a replayed
    step's updates do not run, so the layers' own counters are set by graph_step_done); the numbers are written into
    the tensors of the step before (fixed addresses for the replays)"""
    st = state.get("_ts", {})
    k_ = int(c.get("factored") or 0)
    M_ = int(c.get("micro") or 1)
    if not k_:
        return
    for l in layers:
        key = id(l)
        last = st.get(("tsl", key))
        if last is None:
            continue
        ts_ = last + 1 if ts is None else ts
        dev = l.wpacked.device
        Q = st.get(("wq", key)) if M_ > 1 else None
        kr = k_ - (Q.shape[1] if Q is not None else 0)
        gen = _layer_gen(l, dev).manual_seed(11_000_000 + 2 * getattr(l, "_ts_idx", 0) + 1_000_003 * ts_)
        Sr = torch.randn(l.K, k_, device=dev, generator=gen) / k_ ** 0.5
        R = torch.randn(kr, l.N, device=dev, generator=gen) / kr ** 0.5
        Wr = None
        ra = min(getattr(l, "ts_rank", None) or c["r"], l.N, l.K)
        if c.get("sketch_warm") and M_ > 1:
            kw = min(int(round(c["sketch_warm"] * k_)), k_ - 1, ra)
            if kw > 0:
                gw = torch.Generator(device=dev).manual_seed(7_000_003 + 2 * getattr(l, "_ts_idx", 0) + 1_000_003 * ts_)
                Wr = torch.randn(ra, kw, device=dev, generator=gw)
        old = _SK.get(key)
        if old is not None and _same(old[1:], (Sr, R, Wr)):
            _copy_into(old[1:], (Sr, R, Wr))
            _SK[key] = (ts_,) + tuple(old[1:])
        else:
            _SK[key] = (ts_, Sr, R, Wr)


def graph_step_done(layers, state, c, step, ts):
    """--cuda-graph: after a replayed step, the counters its updates keep in Python (their code did not run), set as the
    step's last micro-batch sets them (update count, step, step index), so a capture, an eager step or a checkpoint
    after it sees the right ones"""
    st = state.get("_ts", {})
    M_ = int(c.get("micro") or 1)
    for l in layers:
        key = id(l)
        if ("t", key) in st:
            st[("t", key)] = ts * M_ + M_
            st[("ls", key)] = step
            st[("tsl", key)] = ts


def _ts_layer_factored(l, fg, state, c):
    """--dw factored K: the TTF update (one batch per step, or --accum M > 1) from the factors of the weight gradient,
    g = gy^T x, which is never formed. Everything the update reads from g is a product with a thin matrix: the
    accumulator's projections u V and u^T U (u = -lr g / sqrt(v) with the factored v = a_i b_j, so u = -lr diag(1/a) g
    diag(1/b)), and v's row / column sums of g^2, estimated from a K-column random sketch g S (E[S S^T] = I; with
    --accum M > 1 the same sketch the cross terms use, so the batch's sums are ||(sum_i g_i) S||^2). Differences from the
    dense path: the sums of g^2 are sketch estimates (relative noise sqrt(2 / K) per row and step, before v's EMA), and
    the 1e-8 in sqrt(v) + 1e-8 is left out (a scale factor needs a product form). Cost per call 2 T (N + K)(K_s + 2 r)
    instead of the dense gradient's 2 T N K."""
    gy, x = fg[:2]                            # [T, N], [T, K] (bf16; products accumulate in fp32: _mmb)
    F8 = fg[2] if len(fg) > 2 else None       # --ttf-upd-i8: the same factors in int8 (i8upd.I8Factors), or None
    if F8 is not None:
        from . import i8upd as _I8
        if x is None and (c.get("band") or c.get("hspend") or dense_acc(l, min(getattr(l, "ts_rank", None) or c["r"], l.N, l.K))
                          or (key_ := id(l)) in state and is_dense_state(state[key_])):
            x = F8.x()                        # (the paths that read x itself: the int8 factors dequantized)
            if gy is None:
                gy = F8.gy()
    r, lr_ratio, theta, tau, b2 = c["r"], c["lr_ratio"], c["theta"], c["tau"], c["b2"]
    r = getattr(l, "ts_rank", None) or r
    M_ = int(c.get("micro") or 1)
    final_ = getattr(l, "_ts_final", True) if M_ > 1 else True
    st = state.setdefault("_ts", {})
    dev = (gy if gy is not None else F8.q1).device
    off = c.get("offload", False) if getattr(l, "_ts_host", True) else False
    sa = _store_codec(c.get("store_a", ""))
    key = id(l); t = _micro_t(l, st, key, M_, c)
    lk = 1 - 1 / tau
    k_ = int(c["factored"])
    ts_ = (t - 1) // M_
    Q_ = st.get(("wq", key)) if M_ > 1 else None
    pre = _SK.get(key) if GRAPH_STATE[0] else None
    if pre is not None and pre[0] == ts_:     # --cuda-graph: the step's random numbers, drawn before the capture
        _, Sr, R_, Wr_ = pre
        Sc = _row_sketch(l, dev, None, k_, c, Q_, R_)
    else:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"--cuda-graph: layer {getattr(l, '_ts_idx', '?')}'s sketch for step {ts_} not drawn "
                               f"before the capture (draw_step_sketches)")
        Wr_ = None
        gen = _layer_gen(l, dev).manual_seed(11_000_000 + 2 * getattr(l, "_ts_idx", 0) + 1_000_003 * ts_)
        Sr = torch.randn(l.K, k_, device=dev, generator=gen) / k_ ** 0.5
        Sc = _row_sketch(l, dev, gen, k_, c, Q_)
    if GRAPH_STATE[0]:
        st[("tsl", key)] = ts_                # (draw_step_sketches: the next step's index is this + 1)
    if MICRO_FUSED[0] and M_ > 1 and dev.type == "cuda" and not c.get("vdiag"):
        # --accum M > 1 on the GPU: each sketch side's statistics (its squares, the cross terms with the step's
        # running sum, v's EMA, the scale and its bounded reciprocal) in two kernels (kernel.micro_sketch) instead of
        # ~50 small ops; the running sum of the column side is kept as (Sc g)^T [K, k], so no transpose copy
        from .kernel import micro_sketch
        if F8 is not None:
            gS, SgT = _dpm(_I8.g_right(F8, Sr)), _dpm(_I8.g_left_t(F8, Sc))
        else:
            gS = _dpm(_mmb(gy.T, _mmb(x, Sr)))                            # g Sr  [N, k]
            SgT = _dpm(_mmb(x.T, _mmb(gy, Sc.T)))                         # (Sc g)^T  [K, k]
        R0 = C0 = None
        if ("v", key) in st and ts_ > 0:
            R0, C0 = _host_get(st, ("v", key), dev, off)
        bc_ = _dv(c, "bc", 1 - b2 ** ts_ if ts_ > 0 else 1.0)
        if c.get("_dev") is not None:
            assert c["_dev_ts"] == ts_, (c["_dev_ts"], ts_)   # (the device scalars are the step's: same index)
        PS, SP, rs, cs, ds, es = st.pop(("mx", key), None) or (None,) * 6
        ia, rs, ds, PS = micro_sketch(gS, PS, rs, ds, R0, M_, l.K, b2, bc_, True)
        ib, cs, es, SP = micro_sketch(SgT, SP, cs, es, C0, M_, l.N, b2, bc_, False)
        del gS, SgT, R0, C0
        if final_:
            rs, cs = torch.maximum(rs, ds / M_), torch.maximum(cs, es / M_)
            if ("v", key) in st:
                R, C = _host_get(st, ("v", key), dev, off); R = b2 * R + (1 - b2) * rs; C = b2 * C + (1 - b2) * cs
            else:
                R, C = (1 - b2) * rs, (1 - b2) * cs
            _host_put(st, ("v", key), (R, C), off)
            turn_ = (SP, PS) + _step_scale(R, C, b2, ts_ + 1, _dv(c, "inv_bcn", None))   # (Sc sum g)^T [K, k], (sum g) Sr
        else:
            _keep(st, ("mx", key), (PS, SP, rs, cs, ds, es))
        del PS, SP
    else:
        if F8 is not None:
            gS, Sg = _dpm(_I8.g_right(F8, Sr)), _dpm(_I8.g_left_t(F8, Sc).T.contiguous())
        else:
            gS = _dpm(_mmb(gy.T, _mmb(x, Sr)))                                # g Sr  [N, k]
            Sg = _dpm(_mmb(x.T, _mmb(gy, Sc.T)).T.contiguous())               # Sc g  [k, K]
        rsq, csq = gS.square().sum(1), Sg.square().sum(0)                     # ~ row / column sums of g^2
        if M_ > 1:   # as ts_layer's micro-batch branch, with the sketched own squares
            r0, c0 = rsq * (M_ * M_ / l.K), csq * (M_ * M_ / l.N)
            if ("v", key) in st and ts_ > 0:
                R0, C0 = _host_get(st, ("v", key), dev, off)
                bc_ = 1 - b2 ** ts_
                r0 = b2 * R0 / bc_ + (1 - b2) * r0; c0 = b2 * C0 / bc_ + (1 - b2) * c0; del R0, C0
            m_ = r0.mean().clamp_min(1e-30)
            PS, SP, rs, cs, ds, es = st.pop(("mx", key), None) or (0, 0, 0, 0, 0, 0)
            if torch.is_tensor(PS):    # the running sketch sums are held in bf16 between micro-batches (k (N + K) x 2 bytes
                PS, SP = PS.float(), SP.float()   # per layer; their rounding, 2^-9, is far below the sketch's own noise)
            d1, d0 = rsq / l.K, csq / l.N
            rs = rs + d1 + (2.0 / l.K) * (gS * PS).sum(1) if torch.is_tensor(PS) else d1
            cs = cs + d0 + (2.0 / l.N) * (Sg * SP).sum(0) if torch.is_tensor(SP) else d0
            ds, es = ds + d1, es + d0
            PS, SP = PS + gS, SP + Sg
            if final_:
                rs, cs = torch.maximum(rs, ds / M_), torch.maximum(cs, es / M_)
                if ("v", key) in st:
                    R, C = _host_get(st, ("v", key), dev, off); R = b2 * R + (1 - b2) * rs; C = b2 * C + (1 - b2) * cs
                else:
                    R, C = (1 - b2) * rs, (1 - b2) * cs
                _host_put(st, ("v", key), (R, C), off)
                turn_ = (SP.T, PS) + _step_scale(R, C, b2, ts_ + 1)
                if c.get("vdiag"):   # --ttf-vdiag: this micro-batch's g^2 against v (the u extremes need the dense u: not kept)
                    sp_ = float((rsq.sum() / (l.N * l.K)) / (C.mean() / (1 - b2 ** (t // M_))).clamp_min(1e-30))
                    _ts_rec(st, "g2_over_v", sp_); _ts_recmax(st, "g2_over_v", sp_)
            else:
                _keep(st, ("mx", key), (PS.to(torch.bfloat16), SP.to(torch.bfloat16), rs, cs, ds, es))
            del PS, SP
            a = (r0 / m_).sqrt_(); b = c0.sqrt()                              # sqrt(v_ij) = a_i b_j
        else:        # 16 x 1: v includes this step's g^2
            if ("v", key) in st:
                R, C = _host_get(st, ("v", key), dev, off); R = b2 * R + (1 - b2) * rsq / l.K; C = b2 * C + (1 - b2) * csq / l.N
            else:
                R, C = (1 - b2) * rsq / l.K, (1 - b2) * csq / l.N
            _host_put(st, ("v", key), (R, C), off)
            if c.get("vdiag"):
                sp_ = float((rsq.sum() / (l.N * l.K)) / (C.mean() / (1 - b2 ** t)).clamp_min(1e-30))
                _ts_rec(st, "g2_over_v", sp_); _ts_recmax(st, "g2_over_v", sp_)
            a = (R / R.mean().clamp_min(1e-30) / (1 - b2 ** t)).sqrt(); b = C.sqrt()
        del gS, Sg
        ia = 1.0 / torch.maximum(a, a.max() * 1e-12 + 1e-30)                 # 1 / a_i, 1 / b_j (zero rows: g is zero there;
        ib = 1.0 / torch.maximum(b, b.max() * 1e-12 + 1e-30)                 # device-side bounds: no host sync per call)
    fgb = (gy, x, ib, F8)
    if c.get("start") and c.get("step", 0) < c["start"]:                  # --ttf-start: frozen, v keeps learning
        return
    ra = min(r, l.N, l.K)
    if (dense_acc(l, ra) or (key in state and is_dense_state(state[key]))) and not c.get("band") and not c.get("hspend"):
        # (a dense state from a run at full rank stays dense at a lower --ttf-rank: no pair to read from it)
        return _ts_dense_acc(l, fgb, ia, state, st, key, t, M_, final_, lk, lr_ratio, theta, c, sa, off, dev)
    A_prev = None
    if key not in state:
        g_ = torch.Generator(device=dev).manual_seed(4_000_001 + 2 * getattr(l, "_ts_idx", 0))
        V = _orth(-lr_ratio * _dpm(_fg_mm_l(fgb, ia, torch.randn(l.N, ra, device=dev, generator=g_))))
        U = -lr_ratio * _dpm(_fg_mm_r(fgb, ia, V))
    elif M_ > 1:   # basis fixed within the step (every micro-batch's u enters on it), turned on the last (_acc_turn)
        U, V = _load_pair(_host_get(state, key, dev, off))
        U = _fg_add_r(U, fgb, ia, V, _dv(c, "neg_lr", -lr_ratio), lk if (t - 1) % M_ == 0 else 1.0)   # (data parallel: this rank's term,
        # averaged on the last one)
        if final_:
            # data parallel: the micro-batches' terms are linear in g and V is fixed within the step, so each rank
            # summed its own and one mean here replaces a mean per micro-batch (N x r per layer: 16 x less traffic)
            U = _dpm(U)
            SPt, PS_, ia_, ib_ = turn_
            U, V = _acc_turn(U, V, _sketch_cross(U, SPt, Sc, ia_, ib_, lr_ratio, _dv(c, "neg_lr", None)))
            if c.get("sketch_warm"):   # --dw-sketch-warm: the next step's sketch rows on the accumulator's range
                kw = min(int(round(c["sketch_warm"] * k_)), k_ - 1, U.shape[1])
            if c.get("sketch_warm") and kw > 0:
                if Wr_ is None:
                    gw = torch.Generator(device=dev).manual_seed(7_000_003 + 2 * getattr(l, "_ts_idx", 0) + 1_000_003 * ts_)
                    Wr_ = torch.randn(U.shape[1], kw, device=dev, generator=gw)
                _keep(st, ("wq", key), _orth(U.float() @ Wr_).to(torch.bfloat16))
    else:
        U, V = _load_pair(_host_get(state, key, dev, off))
        A_prev = U @ V.T if c.get("band") else None
        U = U * lk                                    # the step is one batch: the turn from U_0 (_acc_turn), exact
        Vn = _orth(V @ (U.T @ U) - lr_ratio * _dpm(_fg_mm_l(fgb, ia, U)))
        U = U @ (V.T @ Vn) - lr_ratio * _dpm(_fg_mm_r(fgb, ia, Vn)); V = Vn
    if not final_:
        if STEP_FP32[0] and sa and not off:   # --ttf-step-fp32: within the step U stays fp32 (V is fixed until the last
            # micro-batch: kept as stored); encoded once, on the last micro-batch. Skips U's encode / decode per micro-batch
            enc_ = st.get(("venc", key))
            if enc_ is None or (t - 1) % M_ == 0:
                enc_ = st[("venc", key)] = sa(V)
            _host_put(state, key, (U,) + tuple(enc_), off)
        else:
            _host_put(state, key, _store_pair(sa, U, V) if sa else (U, V), off)
        return
    st.pop(("venc", key), None)
    from .kernel import unpack_rows, pack_rows
    before = l.wpacked.clone() if l.track else None
    Vs = _hspend_basis(st, key, x, V, c) if c.get("hspend") else V
    if c.get("band"):
        if A_prev is not None:
            g_ = torch.mm(gy.T, x, out_dtype=torch.float32) if gy.dtype == torch.bfloat16 else gy.T.float() @ x.float()
            u_ = (-lr_ratio) * ia[:, None] * g_ * ib[None, :]; del g_
        else:
            u_ = None                                 # (the first step: the band starts empty)
        U, nf = _band_fire(l, st, key, c, U, V, A_prev, u_, lk, theta)
    elif FIRE_FUSED[0] and dev.type == "cuda":   # A, the moves, the repack and D V in one kernel
        from .kernel import ttf_fire
        th_ = _dv(c, "theta", theta)
        DV, nf, dnnz = ttf_fire(U, V, l.wpacked, l.K, th_, Vs=Vs)
        DV = _dpm(DV)          # data parallel: the spend's sparse sums (index_add_) are not bit-reproducible: one mean
        l._after_fire(dnnz)    # the kernel writes the trits in place (no version bump): beta follows the moves
        U = U - c["spend"] * (th_ * DV); del DV
    else:
        A = U @ V.T
        w0 = unpack_rows(l.wpacked, l.K).to(torch.int8)
        d = A.sign()
        fire = (A.abs() >= theta) & ((w0.float() + d).abs() <= 1)
        del A
        D = torch.where(fire, d, torch.zeros_like(d))
        nf = fire.sum()
        l.wpacked.copy_(pack_rows(w0 + D.to(torch.int8)))
        U = U - c["spend"] * (theta * (D @ Vs))
    _host_put(state, key, _store_pair(sa, U, V) if sa else (U, V), off)
    st["_nf"] = st.get("_nf", 0) + nf; st["_nt"] = st.get("_nt", 0) + l.N * l.K
    if before is not None:
        l._record_flips(before, l.wpacked)


DENSE_ACC = [True]     # the dense accumulator where U V^T would hold as many numbers (dense_acc); False: low-rank (tests, A/B)


def dense_acc(l, ra):
    """the layer's accumulator is held dense, A [N, K], where a U V^T of rank ra holds at least as many numbers:
    ra (N + K) >= N K, i.e. ra >= N K / (N + K) (rank ratio 0.5 of a square matrix, max(N, K) / (N + K) of a rectangular
    one: 0.78 at 1024 x 3584, 0.77 at 5120 x 17408; full rank always). The factored form then saves no memory and is
    worse: its basis drops each step's evidence outside span(V) (_acc_turn, with a sketched cross term) and pays the
    basis' products, orth and turn. Dense, A + u is exact and needs none of them, at the same memory from ratio 0.5 of
    a square matrix up"""
    return DENSE_ACC[0] and ra * (l.N + l.K) >= l.N * l.K


def _dense_mark(dev):
    return torch.zeros(0, dtype=torch.int8, device=dev)


def is_dense_state(t):
    """a stored accumulator tuple is a dense A (its codes and an empty int8 marker last), not a low-rank pair"""
    return len(t) >= 2 and t[-1].numel() == 0 and t[-1].dtype == torch.int8


def store_dense(sa, A):
    """A [N, K] -> the stored tuple: its codes (the --ttf-store codec, or fp32) and the marker"""
    return (sa(A) if sa else (A,)) + (_dense_mark(A.device),)


def load_dense(t, l):
    """the dense A from its stored tuple; from a low-rank pair (an earlier run's state): U V^T"""
    if not is_dense_state(t):
        U, V = _load_pair(t)
        return U @ V.T
    t = t[:-1]
    return t[0].float() if len(t) == 1 else _decode(t[0], t[1])


def _ts_dense_acc(l, fgb, ia, state, st, key, t, M_, final_, lk, lr_ratio, theta, c, sa, off, dev):
    """_ts_layer_factored with a dense accumulator (dense_acc): A <- lk A on the step's first micro-batch, A += u with
    u = -lr diag(ia) (gy^T (x diag(ib))) on every one (one GEMM, the factors in bf16 as the low-rank products), and on
    the last the firing on A itself (|A| >= theta, legal moves; A -= spend theta D). Stored as the low-rank pair is (the
    --ttf-store codec, fp32 within the step with --ttf-step-fp32)"""
    gy, x, ib = fgb[:3]
    A = load_dense(_host_get(state, key, dev, off), l) if key in state else None
    cs = lk if (t - 1) % M_ == 0 else 1.0
    if gy.is_cuda and gy.dtype == x.dtype == torch.bfloat16:   # (kernel.acc_gemm: x diag(ib) rounded to bf16 on load)
        from .kernel import acc_gemm
        A = acc_gemm(gy, x, ib, ia, A, cs, _dv(c, "neg_lr", -lr_ratio))
    else:
        xb = torch.empty(x.shape, dtype=x.dtype, device=x.device)      # (bf16 factors: x diag(ib) rounded to bf16)
        torch.mul(x, ib[None, :], out=xb)
        term = _mmb(gy.T, xb) if gy.dtype == xb.dtype == torch.bfloat16 else gy.T.float() @ xb.float(); del xb
        A = (-lr_ratio) * ia[:, None] * term if A is None else torch.addcmul(A * cs, ia[:, None], term, value=-lr_ratio)
        del term
    if not final_:
        _host_put(state, key, store_dense(None if STEP_FP32[0] and not off else sa, A), off)
        return
    A = _dpm(A)            # data parallel: the micro-batches' terms are linear in g: one mean of the step's sum
    return _fire_dense(l, A, state, st, key, theta, c, sa, off)


def _fire_dense(l, A, state, st, key, theta, c, sa, off):
    """Apply legal trit moves, spend their evidence and persist the remainder."""
    from .kernel import unpack_rows, pack_rows
    before = l.wpacked.clone() if l.track else None
    if FIRE_FUSED[0] and A.is_cuda and A.dtype == torch.float32 and A.is_contiguous():   # (kernel.dense_fire: one pass)
        from .kernel import dense_fire
        nf = dense_fire(A, l.wpacked, l.K, _dv(c, "theta", theta), _dv(c, "spend_theta", c["spend"] * theta))
        if GRAPH_STATE[0]:     # (the trits changed by a copy_: the layer's caches rewritten in place)
            l._graph_refresh()
        _host_put(state, key, store_dense(sa, A), off)
        st["_nf"] = st.get("_nf", 0) + nf; st["_nt"] = st.get("_nt", 0) + l.N * l.K
        if before is not None:
            l._record_flips(before, l.wpacked)
        return
    w0 = unpack_rows(l.wpacked, l.K).to(torch.int8)
    d = A.sign()
    fire = (A.abs() >= theta) & ((w0.float() + d).abs() <= 1)
    D = torch.where(fire, d, torch.zeros_like(d)); del d
    nf = fire.sum(); del fire
    l.wpacked.copy_(pack_rows(w0 + D.to(torch.int8))); del w0
    A = A.sub_(D, alpha=c["spend"] * theta); del D
    _host_put(state, key, store_dense(sa, A), off)
    st["_nf"] = st.get("_nf", 0) + nf; st["_nt"] = st.get("_nt", 0) + l.N * l.K
    if before is not None:
        l._record_flips(before, l.wpacked)


MICRO_SKETCH = [int(os.environ.get("TERN_MICRO_K", "256"))]   # the dense path's sketch size: --dw-sketch's default
# (the v cross terms and the basis turn; TERN_MICRO_K: tests only)
FIRE_FUSED = [True]           # the factored path's firing through ttf.kernel.ttf_fire on CUDA (False: the torch reference; tests)
MICRO_FUSED = [os.environ.get("TERN_MICRO_FUSED", "1") == "1"]   # --accum M > 1: kernel.micro_sketch (TERN_MICRO_FUSED=0: the torch reference path)


def _micro_sketch(l, dev, step):
    """--accum M > 1: a layer's random maps (K x k, k x N; E[S S^T] = I) for the cross terms of the batch's v; fixed within
    a step, new every step, so their errors are independent across steps and v's EMA averages them out"""
    k = MICRO_SKETCH[0]
    gen = torch.Generator(device=dev).manual_seed(11_000_000 + 2 * getattr(l, "_ts_idx", 0) + 1_000_003 * step)
    return (torch.randn(l.K, k, device=dev, generator=gen) / k ** 0.5,
            torch.randn(k, l.N, device=dev, generator=gen) / k ** 0.5)


def _ts_rec(st, name, x):
    d = st.setdefault("_dg", {}); n = d.setdefault(name, [0.0, 0]); n[0] += x; n[1] += 1


def _ts_recmax(st, name, x):
    d = st.setdefault("_dgmax", {}); d[name] = max(d.get(name, -float("inf")), x)


def ts_step(model, state, c):
    """after the backward: the layers have already updated inside their backward, so this only collects the step's
    statistics (share of trits moved, --ttf-vdiag means / maxima)"""
    st = state.setdefault("_ts", {})
    nf, nt = st.pop("_nf", 0), st.pop("_nt", 0)
    info = {"ts_frac": float(nf) / max(nt, 1)}
    for k_, n_ in st.pop("_intk_nf", {}).items():          # --intk-emb: code moves this step, per matrix
        info[k_] = int(n_)
    for k_, (tot, n_) in st.pop("_dg", {}).items():      # --ttf-vdiag: means over layers this step
        info["dg_" + k_] = tot / max(n_, 1)
    for k_, x_ in st.pop("_dgmax", {}).items():           # --ttf-vdiag: maxima over layers this step
        info["dgmax_" + k_] = x_
    return info
