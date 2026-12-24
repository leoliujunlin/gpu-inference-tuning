"""Hopper Step-5 paired-query score kernel with shared 32-region summary page reads."""
import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_scores(Q, KV, W, Lengths, Table, Out,
                    Batches, Regions,
                    QBatch: tl.constexpr, QNext: tl.constexpr, QHead: tl.constexpr,
                    WRow: tl.constexpr, WHead: tl.constexpr, KVPage: tl.constexpr,
                    TableRow: tl.constexpr, TableCol: tl.constexpr, LenStride: tl.constexpr,
                    ROWS: tl.constexpr):
    # Each pair in the native Step-5 plan shares a length and block-table row.
    page = tl.program_id(0)
    row = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    r = tl.arange(0, 32)
    region = page * 32 + r
    dim = tl.arange(0, 256)
    head_col = tl.arange(0, ROWS * 4)
    qrow = tl.program_id(1) * ROWS + head_col // 4
    lengths = tl.load(Lengths + (row // 2) * LenStride, row < Batches * 2, 0)
    live = (row < Batches * 2) & (page * 32 < lengths)
    physical = tl.load(Table + (row // 2) * TableRow + page * TableCol, live, 0)
    sentinel: tl.constexpr = 2147483647
    selected_page = tl.min(tl.where(live, physical, sentinel), 0)
    q = tl.load(Q.to(tl.pointer_type(tl.uint8))
                + (qrow // 2)[None, :] * QBatch + (qrow % 2)[None, :] * QNext
                + (head_col % 4)[None, :] * QHead + dim[:, None],
                qrow[None, :] < Batches * 2, 0).to(tl.float8e4nv, bitcast=True)
    w = tl.load(W + qrow * WRow + head_col % 4 * WHead, qrow < Batches * 2, 0.0)
    result = tl.full((32, ROWS), -float("inf"), tl.float32)
    # A tile crossing a request boundary can have multiple physical pages.
    while selected_page != sentinel:
        address = KV + selected_page.to(tl.int64) * KVPage
        k = tl.load(address + r[:, None] * 256 + dim[None, :]).to(tl.float8e4nv, bitcast=True)
        dot = tl.dot(k, q, out_dtype=tl.float32, max_num_imprecise_acc=0)
        weighted = tl.fma(tl.maximum(dot, 0.0), w[None, :], 0.0)
        lane = tl.arange(0, ROWS) * 4
        a = tl.gather(weighted, tl.broadcast_to(lane[None, :], (32, ROWS)), 1)
        b = tl.gather(weighted, tl.broadcast_to((lane + 1)[None, :], (32, ROWS)), 1)
        c = tl.gather(weighted, tl.broadcast_to((lane + 2)[None, :], (32, ROWS)), 1)
        d = tl.gather(weighted, tl.broadcast_to((lane + 3)[None, :], (32, ROWS)), 1)
        scales = tl.load((address + 32 * 256 + r * 4).to(tl.pointer_type(tl.float32)))
        scores = (((a + b) + c) + d) * scales[:, None]
        result = tl.where((physical[None, :] == selected_page) &
                          (region[:, None] < lengths[None, :]), scores, result)
        selected_page = tl.min(tl.where(live & (physical > selected_page), physical, sentinel), 0)
    tl.store(Out + row[None, :] * Regions + region[:, None], result,
             (row[None, :] < Batches * 2) & (region[:, None] < Regions))


def grouped_scores(q, kv_fused, weights, context_lens, block_table, max_context_len, rows=8):
    assert q.dtype == torch.float8_e4m3fn and q.shape[1:] == (2, 4, 256) and q.stride(-1) == 1
    assert kv_fused.dtype == torch.uint8 and kv_fused.is_contiguous() and kv_fused.shape[1:] == (32, 1, 260)
    assert weights.shape == (q.shape[0] * 2, 4) and weights.dtype == torch.float32
    assert rows in (4, 8, 16)
    out = torch.empty((q.shape[0] * 2, max_context_len), device=q.device, dtype=torch.float32)
    if q.shape[0] and max_context_len:
        _grouped_scores[(triton.cdiv(max_context_len, 32), triton.cdiv(out.shape[0], rows))](
            q, kv_fused, weights, context_lens, block_table, out, q.shape[0], max_context_len,
            *q.stride()[:3], *weights.stride(), kv_fused.stride(0), *block_table.stride(),
            context_lens.stride(0), ROWS=rows, num_warps=4, enable_fp_fusion=False)
    return out
