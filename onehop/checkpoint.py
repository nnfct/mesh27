"""Compile the frozen CPU recall readers for their finite input alphabet.

The per-reader tables are derived only from weights. They contain no routing,
episode or label information. Recompile after changing the model. The output
contract is class decisions, not bitwise equality of floating-point logits.
"""
import torch
from torch.nn import functional as F


def _alphabet():
    # Least significant five bits encode the key. Bit 5 encodes the sign.
    bits = ((torch.arange(64)[:, None] >> torch.arange(6)) & 1).float() * 2 - 1
    records = F.pad(bits, (0, 2))
    records[:, 6] = 1
    queries = F.pad(bits[:32, :5], (0, 3))
    queries[:, 7] = 1
    return queries, records


def _reader(site, queries, messages):
    block = site.transformer
    mha = block.self_attn
    heads, d = mha.num_heads, mha.head_dim
    if block.norm_first or not mha.batch_first:
        raise ValueError("Expected the post-norm recall encoder")
    # One token for each potential query and each (sender, record) combination.
    # Self-attention at token zero depends only on its query and all K/V rows.
    tokens = torch.cat((site.embed(queries), site.receive(messages)))
    q, k, v = (F.linear(tokens, mha.in_proj_weight) + mha.in_proj_bias).chunk(3, -1)
    q = (q[:32] * (d ** -0.5)).reshape(32, heads, 1, d)
    kv = torch.stack((k, v), dim=1).view(-1, 2, heads, d)
    return site, tokens[:32].clone(), q, kv


@torch.inference_mode()
def compile_model(net):
    """Return predict(q, records, ids) for CPU baseline.Readers in eval mode.

    q and records use baseline.encode, shaped (26,B,8) and (26,B,26,8).
    ids is (26,B,4), ordered by compact sender index with a trailing 26
    denoting a missing fourth neighbor. Output is (26,B) integer classes.
    """
    if net.training or len(net.sites) != 26:
        raise ValueError("Expected 26 frozen readers in eval mode")
    queries, alphabet = _alphabet()
    messages = torch.cat([site.send(site.embed(alphabet)) for site in net.sites])
    readers = [_reader(site, queries, messages) for site in net.sites]
    weights = 2.0 ** torch.arange(6)
    rows = torch.arange(26)[:, None, None]

    @torch.inference_mode()
    def predict(q, records, ids):
        batch = q.shape[1]
        query = ((q[..., :5] @ weights[:5] + 31) * 0.5).long()
        missing = ids == 26
        # Repeat a permitted neighbor at the sentinel, then mask its extra slot.
        sender = torch.where(missing, ids[..., :1], ids)
        local = records[rows, torch.arange(batch)[None, :, None], sender, :6]
        code = ((local @ weights + 63) * 0.5).long()
        index = torch.cat((query.unsqueeze(-1), 32 + 64 * sender + code), dim=-1)
        allowed = ~F.pad(missing, (1, 0))[:, :, None, None, :]
        result = []
        for i, (site, residual, projected, table) in enumerate(readers):
            block = site.transformer
            kv = table.index_select(0, index[i].flatten()).view(batch, 5, *table.shape[1:])
            key, value = kv.permute(2, 0, 3, 1, 4).unbind()
            # The Q table already includes the head scale.
            context = F.scaled_dot_product_attention(
                projected.index_select(0, query[i]), key, value, allowed[i], scale=1.0
            ).reshape(batch, -1)
            state = block.norm1(residual.index_select(0, query[i]) + block.self_attn.out_proj(context))
            update = block.linear2(block.activation(block.linear1(state)))
            result.append(site.report(block.norm2(state + update)).argmax(-1))
        return torch.stack(result)

    return predict
