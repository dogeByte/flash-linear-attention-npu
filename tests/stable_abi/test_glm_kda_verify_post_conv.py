"""Arch22 Verify regression for the paged checkpoint and graph metadata."""
import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")


@pytest.mark.parametrize(
    ("checkpoint_dtype", "batch", "heads"),
    [
        (torch.float32, 2, 8),  # key 0, padded compact beta
        (torch.bfloat16, 2, 8),  # key 1, padded compact beta
        (torch.bfloat16, 8, 8),  # key 2, padded compact beta
        (torch.bfloat16, 2, 64),  # key 2, aligned compact beta
    ],
)
@torch.inference_mode()
def test_hybrid_checkpoint_and_graph_replay(checkpoint_dtype, batch, heads):
    if not torch.npu.is_available():
        pytest.skip("Requires Ascend device")
    if not torch.npu.get_device_name().startswith(("Ascend910B", "Ascend910_93", "Ascend910C")):
        pytest.skip("Requires Atlas A2/A3")

    from fla_npu.ops.ascendc import _stable, npu_glm_kda_verify_post_conv

    torch.manual_seed(19)
    d, capacity, tokens, slots = 128, 6, 7, 4
    bf = torch.bfloat16
    device = torch.device("npu", torch.npu.current_device())

    def randn(shape, dtype=bf):
        return torch.randn(shape, device=device).to(dtype)

    def records():
        return tuple(
            torch.full((batch, heads, capacity, width), 3, device=device, dtype=dtype)
            for width, dtype in ((d, torch.float32), (2 * d, bf), (d, bf), (d, bf))
        )

    qkv = randn((tokens, 3 * heads * d))
    raw_gate = randn((tokens, heads, d))
    output_gate = randn((tokens, heads, d))
    beta_logits = randn((tokens, heads + 1))[:, :heads]
    a_log = torch.zeros(heads, device=device)
    bias = torch.zeros(heads * d, device=device)
    norm = torch.ones(d, device=device)
    lower_bound, norm_eps = -5.0, 1e-6

    dense = randn((slots, heads, d, d), checkpoint_dtype)
    packed = heads * d * d
    offset, stride = 32, packed + 64
    storage = torch.zeros(offset + (slots - 1)*stride + packed, device=device, dtype=checkpoint_dtype)
    hybrid = storage.as_strided(dense.shape, (stride, d*d, d, 1), offset)
    hybrid.copy_(dense)
    initial_storage = storage.cpu()

    starts_storage = torch.empty((batch + 1, 2), device=device, dtype=torch.int32)
    pages_storage = torch.empty((batch, 2), device=device, dtype=torch.int32)
    starts, pages = starts_storage[:, 0], pages_storage[:, 0]

    def run(checkpoint, replay):
        return npu_glm_kda_verify_post_conv(
            qkv, raw_gate, output_gate, beta_logits, a_log, bias, norm, checkpoint,
            starts, pages, *replay, lower_bound=lower_bound, norm_eps=norm_eps,
        )

    def update_metadata(first_end, second_end, first_page, second_page):
        starts.copy_(torch.tensor([0, first_end] + [second_end] * (batch - 1), dtype=torch.int32, device=device))
        pages.copy_(torch.tensor([first_page, second_page] + [2] * (batch - 2), dtype=torch.int32, device=device))

    def snapshot(output, replay):
        return tuple(tensor.cpu() for tensor in (output, *replay))

    def assert_equal(actual, expected):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    update_metadata(2, 2, 1, 2)
    replay = records()
    dense_replay = records()
    expected = snapshot(run(dense, dense_replay), dense_replay)
    assert_equal(snapshot(run(hybrid, replay), replay), expected)

    # The original merged-projection shape and dispatcher arguments also work.
    merged = qkv.new_zeros((tokens, 3 * heads * d + heads + 2 * d))
    merged[:, 3 * heads * d:3 * heads * d + heads].copy_(beta_logits)
    legacy_replay = records()
    legacy_output = _stable._op("glm_kda_verify_fused")(
        qkv.view(tokens, 3, heads, d), raw_gate, output_gate, merged, a_log, bias, norm,
        dense, starts.contiguous(), pages.contiguous(), *legacy_replay, lower_bound, norm_eps,
        _stable._current_stream_ptr(),
    )
    assert_equal(snapshot(legacy_output, legacy_replay), expected)

    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured_output = run(hybrid, replay)

    for first_end, second_end, first_page, second_page in ((2, 2, 1, 2), (1, 3, slots - 1, 0)):
        update_metadata(first_end, second_end, first_page, second_page)
        for tensor in replay:
            tensor.fill_(3)
        graph.replay()
        torch.npu.synchronize()
        expected_replay = records()
        captured = snapshot(captured_output, replay)
        assert_equal(captured, snapshot(run(dense, expected_replay), expected_replay))
        output, *captured_records = captured
        assert_equal(output[first_end:], torch.zeros_like(output[first_end:]))
        for record in captured_records:
            assert_equal(record[1:], torch.full_like(record[1:], 3))
        raw_key_tail = captured_records[1][..., d:]
        assert_equal(raw_key_tail, torch.full_like(raw_key_tail, 3))
    assert_equal(storage.cpu(), initial_storage)
