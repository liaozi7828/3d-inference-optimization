import pytest
import torch

from benchmarks.kernel_benchmark import cases
from kernels.sparse_ops.aggregate import gather_mean, torch_gather_mean


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("name", ["attention", "adaln", "sparse"])
def test_triton_against_pytorch(name, dtype):
    variants = cases(name, 191, dtype)
    reference = variants.get("production_sdpa", variants["eager"])()
    torch.testing.assert_close(variants["triton"](), reference, atol=.065 if dtype == torch.bfloat16 else .012, rtol=.02)


def test_empty_sparse_neighborhood():
    x = torch.rand((4, 11), device="cuda", dtype=torch.float16)
    indices = torch.tensor([[-1, 5], [0, 3]], device="cuda")
    torch.testing.assert_close(gather_mean(x, indices), torch_gather_mean(x, indices))
