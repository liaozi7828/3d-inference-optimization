from collections import OrderedDict

import numpy as np
import torch


class ReusableGridDecoder:
    def __init__(self, cache_kv=False):
        self.grids = OrderedDict()
        self.cache_kv = cache_kv

    def __call__(self, latents, geo_decoder, bounds, num_chunks, octree_resolution, **_):
        from hy3dgen.shapegen.models.autoencoders.volume_decoders import generate_dense_grid_points

        key = (float(bounds), octree_resolution, latents.device, latents.dtype)
        if key not in self.grids:
            minimum = np.full(3, -bounds)
            maximum = np.full(3, bounds)
            coordinates, shape, _ = generate_dense_grid_points(minimum, maximum, octree_resolution, indexing="ij")
            points = torch.as_tensor(coordinates, dtype=latents.dtype, device=latents.device).contiguous().view(-1, 3)
            if len(self.grids) == 2:
                self.grids.popitem(last=False)
            self.grids[key] = (points, shape)
        points, shape = self.grids[key]
        self.grids.move_to_end(key)
        batch = len(latents)
        result = torch.empty((batch, len(points)), dtype=torch.float32, device=latents.device)
        decode = geo_decoder if not self.cache_kv else self.cached_decoder(geo_decoder, latents)
        for start in range(0, len(points), num_chunks):
            end = min(start + num_chunks, len(points))
            queries = points[start:end].unsqueeze(0).expand(batch, -1, -1)
            result[:, start:end] = decode(queries=queries, latents=latents).squeeze(-1)
        return result.view(batch, *shape)

    @staticmethod
    def cached_decoder(decoder, latents):
        block = decoder.cross_attn_decoder
        attn = block.attn
        if decoder.downsample_ratio != 1:
            latents = decoder.latents_proj(latents)
        kv = attn.c_kv(block.ln_2(latents))

        def decode(*, queries, latents):
            embedded = decoder.query_proj(decoder.fourier_embedder(queries).to(latents.dtype))
            q = attn.c_q(block.ln_1(embedded))
            x = embedded + attn.c_proj(attn.attention(q, kv))
            x = x + block.mlp(block.ln_3(x))
            if decoder.enable_ln_post:
                x = decoder.ln_post(x)
            return decoder.output_proj(x)

        return decode
