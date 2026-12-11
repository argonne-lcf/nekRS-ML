"""Phase 1a unit tests: ``PerceiverPool`` and ``SummaryReadout`` in isolation.

Pure-torch, no distributed dependencies. Runs on CPU.

Run with:
    cd 3rd_party/gnn/dist-dgn && pytest tests/test_hierarchical_modules.py -v
"""

import pytest
import torch

from hierarchical import PerceiverPool, SummaryReadout

torch.manual_seed(0)

NE = 6
NP_PER = 16            # poly_order=3 in 2D-like setup
HIDDEN = 32
NUM_HEADS = 4
K_SUMMARY = 4
DIM = 3                # pos is always 3D in the existing pipeline


def _make_inputs(ne=NE, np_per=NP_PER, hidden=HIDDEN, dim=DIM):
    nodes = torch.randn(ne, np_per, hidden, dtype=torch.float32)
    centroids = torch.rand(ne, dim, dtype=torch.float32)  # already in [0, 1]
    node_pos = torch.rand(ne, np_per, dim, dtype=torch.float32)
    return nodes, centroids, node_pos


# ---------------------------------------------------------------------------
# PerceiverPool
# ---------------------------------------------------------------------------


def test_perceiverpool_shape():
    pool = PerceiverPool(HIDDEN, NUM_HEADS, K_SUMMARY)
    nodes, centroids, node_pos = _make_inputs()
    out = pool(nodes, centroids, node_pos)
    assert out.shape == (NE, K_SUMMARY, HIDDEN)
    assert out.dtype == nodes.dtype


def test_perceiverpool_element_permutation_equivariance():
    """Shuffling the element order should shuffle the output rows identically,
    provided centroids and node positions are shuffled the same way."""
    pool = PerceiverPool(HIDDEN, NUM_HEADS, K_SUMMARY)
    pool.eval()
    nodes, centroids, node_pos = _make_inputs()
    with torch.no_grad():
        out = pool(nodes, centroids, node_pos)

    perm = torch.tensor([3, 1, 5, 0, 4, 2])
    nodes_p = nodes[perm]
    centroids_p = centroids[perm]
    node_pos_p = node_pos[perm]
    with torch.no_grad():
        out_p = pool(nodes_p, centroids_p, node_pos_p)

    assert torch.allclose(out_p, out[perm], atol=1e-6)


def test_perceiverpool_gradient_flow():
    pool = PerceiverPool(HIDDEN, NUM_HEADS, K_SUMMARY)
    nodes, centroids, node_pos = _make_inputs()
    nodes.requires_grad_(True)
    out = pool(nodes, centroids, node_pos)
    out.sum().backward()
    assert nodes.grad is not None
    assert torch.isfinite(nodes.grad).all()
    for name, p in pool.named_parameters():
        assert p.grad is not None, f"{name} has no grad"
        assert torch.isfinite(p.grad).all(), f"{name} has non-finite grad"


# ---------------------------------------------------------------------------
# SummaryReadout
# ---------------------------------------------------------------------------


def _make_readout_inputs(ne_local=NE, ne_total=NE * 2, k=K_SUMMARY):
    summary = torch.randn(ne_total, k, HIDDEN, dtype=torch.float32)
    summary_centroids = torch.rand(ne_total, DIM, dtype=torch.float32)
    nodes = torch.randn(ne_local, NP_PER, HIDDEN, dtype=torch.float32)
    node_pos = torch.rand(ne_local, NP_PER, DIM, dtype=torch.float32)
    return summary, summary_centroids, nodes, node_pos


def test_summaryreadout_shape():
    readout = SummaryReadout(HIDDEN, NUM_HEADS)
    summary, summary_centroids, nodes, node_pos = _make_readout_inputs()
    out = readout(summary, summary_centroids, nodes, node_pos)
    assert out.shape == nodes.shape
    assert out.dtype == nodes.dtype


def test_summaryreadout_padding_mask_matches_unpadded():
    """Masking out padded keys must give the same output as not gathering them
    in the first place. We build a 'no-pad' reference using just the real
    elements, then a 'with-pad' input that appends random garbage and masks
    it, and check the two outputs agree."""
    readout = SummaryReadout(HIDDEN, NUM_HEADS)
    readout.eval()

    summary_real, centroids_real, nodes, node_pos = _make_readout_inputs(
        ne_total=NE
    )

    # Pad: append a couple of garbage element-summaries that the mask will reject.
    n_pad = 3
    summary_pad = torch.randn(n_pad, K_SUMMARY, HIDDEN, dtype=torch.float32)
    centroids_pad = torch.rand(n_pad, DIM, dtype=torch.float32)
    summary_full = torch.cat([summary_real, summary_pad], dim=0)
    centroids_full = torch.cat([centroids_real, centroids_pad], dim=0)

    mask = torch.zeros(NE + n_pad, dtype=torch.bool)
    mask[:NE] = True

    with torch.no_grad():
        out_pad = readout(
            summary_full, centroids_full, nodes, node_pos,
            key_padding_mask=mask,
        )
        out_ref = readout(summary_real, centroids_real, nodes, node_pos)

    assert torch.allclose(out_pad, out_ref, atol=1e-6)


def test_summaryreadout_gradient_flow():
    readout = SummaryReadout(HIDDEN, NUM_HEADS)
    summary, summary_centroids, nodes, node_pos = _make_readout_inputs()
    summary.requires_grad_(True)
    nodes.requires_grad_(True)
    out = readout(summary, summary_centroids, nodes, node_pos)
    out.sum().backward()
    assert summary.grad is not None and torch.isfinite(summary.grad).all()
    assert nodes.grad is not None and torch.isfinite(nodes.grad).all()
    for name, p in readout.named_parameters():
        assert p.grad is not None, f"{name} has no grad"
        assert torch.isfinite(p.grad).all(), f"{name} has non-finite grad"


# ---------------------------------------------------------------------------
# Roundtrip
# ---------------------------------------------------------------------------


def test_pool_then_readout_roundtrip_grad():
    """Pool nodes then read back, verify gradients flow through both modules
    and the output shape matches the input."""
    pool = PerceiverPool(HIDDEN, NUM_HEADS, K_SUMMARY)
    readout = SummaryReadout(HIDDEN, NUM_HEADS)

    nodes, centroids, node_pos = _make_inputs()
    nodes.requires_grad_(True)
    summary = pool(nodes, centroids, node_pos)
    delta = readout(summary, centroids, nodes, node_pos)
    assert delta.shape == nodes.shape

    (nodes + delta).sum().backward()
    assert nodes.grad is not None and torch.isfinite(nodes.grad).all()
    for mod in (pool, readout):
        for name, p in mod.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ---------------------------------------------------------------------------
# Fused-kernel layout regression tests
#
# SummaryReadout issues ONE SDPA call over flattened queries so the fused XPU
# attention kernel engages (705x less memory, 18x faster -- see the class
# docstring and tests/probe_sdpa_xpu.py). Two properties are load-bearing and
# easy to break by accident; these tests pin them down on CPU.
# ---------------------------------------------------------------------------


def _readout_sdpa_calls(readout, inputs):
    """Capture the (q, k, v, attn_mask) of every SDPA call made by forward."""
    import hierarchical

    calls = []
    real = hierarchical.sdpa

    def spy(q, k, v, attn_mask=None, **kw):
        calls.append((q.shape, k.shape, v.shape,
                      None if attn_mask is None else tuple(attn_mask.shape)))
        return real(q, k, v, attn_mask=attn_mask, **kw)

    hierarchical.sdpa = spy
    try:
        with torch.no_grad():
            readout(*inputs)
    finally:
        hierarchical.sdpa = real
    return calls


def test_summaryreadout_issues_single_flattened_sdpa_call():
    """The MIXED-PRECISION path must flatten queries to leading dim 1, with
    kv sharing that batch dim.

    A kv leading dim > 1, or a query tensor still in per-element shape,
    means SDPA is broadcasting kv across an element axis -- which silently
    disqualifies the fused kernel and restores the old memory behaviour.
    (The default path deliberately keeps the per-element layout; only the
    mixed path flattens.)
    """
    readout = SummaryReadout(HIDDEN, NUM_HEADS, mixed_precision=True)
    summary, centroids, nodes, node_pos = _make_readout_inputs()
    ne_local, np_per, _ = nodes.shape
    n_kv = summary.shape[0] * summary.shape[1]

    calls = _readout_sdpa_calls(readout, (summary, centroids, nodes, node_pos))

    assert len(calls) >= 1, "expected at least one SDPA call"
    q_shape, k_shape, v_shape, _ = calls[0]
    assert q_shape[0] == 1, f"queries must be flattened to leading dim 1, got {q_shape}"
    total_rows = sum(c[0][2] for c in calls)
    assert total_rows == ne_local * np_per, (
        f"query rows across calls must total {ne_local * np_per}, got {total_rows}")
    assert k_shape[0] == 1 and v_shape[0] == 1, (
        f"kv must share the singleton batch dim, got k={k_shape} v={v_shape}")
    assert k_shape[2] == n_kv, f"kv length should be n_kv={n_kv}, got {k_shape}"


def test_summaryreadout_mask_keeps_singleton_axes():
    """The key-padding mask must stay (1, 1, 1, n_kv).

    Pre-expanding it to (1, h, nq, n_kv) gives an identical result but forces
    the math fallback and materializes the full score matrix (measured ratio
    0.001 -> 1.001, 4x slower). Keep the singleton query/head axes and let the
    kernel broadcast internally.
    """
    readout = SummaryReadout(HIDDEN, NUM_HEADS)
    summary, centroids, nodes, node_pos = _make_readout_inputs()
    ne_total = summary.shape[0]
    n_kv = ne_total * summary.shape[1]
    kpm = torch.ones(ne_total, dtype=torch.bool)
    kpm[ne_total // 2:] = False

    calls = _readout_sdpa_calls(
        readout, (summary, centroids, nodes, node_pos, kpm))

    assert len(calls) == 1
    mask_shape = calls[0][3]
    assert mask_shape == (1, 1, 1, n_kv), (
        f"mask must keep singleton query/head axes; got {mask_shape}")


def test_summaryreadout_chunked_matches_unchunked():
    """The chunked fallback path (for non-fusing cases such as fp32 backward)
    must agree with the single-call path to floating-point tolerance."""
    summary, centroids, nodes, node_pos = _make_readout_inputs()
    ne_local = nodes.shape[0]
    kpm = torch.ones(summary.shape[0], dtype=torch.bool)
    kpm[-1] = False

    ref = SummaryReadout(HIDDEN, NUM_HEADS, query_chunk_size=ne_local).eval()
    for chunk in (1, 3, ne_local - 1, ne_local, ne_local + 5):
        other = SummaryReadout(
            HIDDEN, NUM_HEADS, query_chunk_size=chunk).eval()
        other.load_state_dict(ref.state_dict())
        with torch.no_grad():
            a = ref(summary, centroids, nodes, node_pos, key_padding_mask=kpm)
            b = other(summary, centroids, nodes, node_pos, key_padding_mask=kpm)
        assert torch.allclose(a, b, atol=1e-6), (
            f"chunk={chunk} disagrees with the single-call path")


def test_mixed_precision_readout_matches_default_and_keeps_fp32():
    """The mixed-precision readout is a reformulation, not a different model.

    On CPU autocast is inactive, so the two paths must agree to fp64
    round-off: this pins the flatten + token-compaction rewrite. It also
    checks the property the whole approach rests on -- parameters and
    gradients stay fp32, so only the SDPA operands are ever narrowed.
    """
    torch.manual_seed(0)
    ne_local, np_per, k = 5, 8, 4
    counts = [5, 5, 6, 8]
    max_ne = max(counts)
    ne_total = max_ne * len(counts)

    ref = SummaryReadout(HIDDEN, NUM_HEADS, query_chunk_size=16).double().eval()
    mixed = SummaryReadout(
        HIDDEN, NUM_HEADS, query_chunk_size=16, mixed_precision=True
    ).double().eval()
    mixed.load_state_dict(ref.state_dict())

    summary = torch.randn(ne_total, k, HIDDEN, dtype=torch.float64,
                          requires_grad=True)
    centroids = torch.rand(ne_total, 3, dtype=torch.float64)
    nodes = torch.randn(ne_local, np_per, HIDDEN, dtype=torch.float64)
    node_pos = torch.rand(ne_local, np_per, 3, dtype=torch.float64)

    valid = (torch.arange(max_ne).unsqueeze(0)
             < torch.tensor(counts).unsqueeze(1)).reshape(ne_total)
    vidx = valid.repeat_interleave(k).nonzero(as_tuple=True)[0]
    assert int((~valid).sum()) > 0, "this test needs real padding to exercise"

    out_ref = ref(summary, centroids, nodes, node_pos, key_padding_mask=valid)
    out_mix = mixed(summary, centroids, nodes, node_pos,
                    key_padding_mask=valid, valid_token_index=vidx)
    assert torch.allclose(out_ref, out_mix, atol=1e-11), (
        f"max err {(out_ref - out_mix).abs().max().item():.3e}")

    g_ref = torch.autograd.grad(out_ref.sum(), summary, retain_graph=True)[0]
    g_mix = torch.autograd.grad(out_mix.sum(), summary)[0]
    assert torch.allclose(g_ref, g_mix, atol=1e-11)
    assert g_mix.dtype == summary.dtype, "gradient dtype must follow the input"
    assert mixed.q_proj.weight.dtype == torch.float64, (
        "parameters must not be narrowed by the mixed path")


def test_mixed_precision_drops_mask_when_compaction_index_given():
    """Given a compaction index, the mixed path must pass NO attn_mask.

    Any mask -- including an all-True one -- disqualifies the fused XPU
    kernel once autograd is recording, which is the entire point of
    compacting padded tokens out of K/V instead of masking them.
    """
    readout = SummaryReadout(HIDDEN, NUM_HEADS, mixed_precision=True)
    summary, centroids, nodes, node_pos = _make_readout_inputs()
    ne_total, k = summary.shape[0], summary.shape[1]
    kpm = torch.ones(ne_total, dtype=torch.bool)
    kpm[-1] = False
    vidx = kpm.repeat_interleave(k).nonzero(as_tuple=True)[0]

    calls = _readout_sdpa_calls(
        readout, (summary, centroids, nodes, node_pos, kpm, vidx))
    assert calls, "expected at least one SDPA call"
    for q_shape, k_shape, _v, mask_shape in calls:
        assert mask_shape is None, (
            f"mixed path must not pass a mask when compacting; got {mask_shape}")
        assert k_shape[2] == int(kpm.sum()) * k, (
            "kv should contain only valid tokens after compaction")


def test_mixed_precision_off_by_default():
    """Default construction must leave the original path untouched."""
    assert SummaryReadout(HIDDEN, NUM_HEADS).mixed_precision is False


# ---------------------------------------------------------------------------
# apply_rope head-dim preservation
#
# With head_dim not a multiple of 2*dim (e.g. 32 with dim=3), apply_rope used
# to DROP the tail features, so q/k reached SDPA with head_dim 30 while v kept
# 32. Besides wasting two channels, mismatched q/k vs v head dims disqualify
# the fused XPU flash kernel: the bf16 readout fell back to the math path
# (measured 9.4 GB / 50 ms vs 97 MB / 16 ms at the ext_cyl shape).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("head_dim", [8, 30, 32, 64])
def test_apply_rope_preserves_head_dim_and_passes_tail_through(head_dim):
    from attn_utils import apply_rope

    x = torch.randn(2, NUM_HEADS, 5, head_dim)
    coords = torch.rand(2, 5, DIM)
    out = apply_rope(x, coords)
    assert out.shape == x.shape
    n_rot = DIM * 2 * (head_dim // (2 * DIM))
    assert torch.equal(out[..., n_rot:], x[..., n_rot:]), (
        "tail features beyond the rotated block must pass through unchanged")
    # Rotation preserves the norm of each rotated (first, second) pair block.
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-5)


@pytest.mark.parametrize("mixed", [False, True])
def test_readout_sdpa_qk_head_dim_matches_v(mixed):
    """q, k and v must reach SDPA with the same head dim (fusion requirement)."""
    readout = SummaryReadout(HIDDEN, NUM_HEADS, mixed_precision=mixed)
    calls = _readout_sdpa_calls(readout, _make_readout_inputs())
    assert calls
    for q_shape, k_shape, v_shape, _ in calls:
        assert q_shape[-1] == k_shape[-1] == v_shape[-1] == HIDDEN // NUM_HEADS, (
            f"head dims differ: q={q_shape} k={k_shape} v={v_shape}")
