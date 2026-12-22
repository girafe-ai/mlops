"""Use SGLang's PyTorch implementations for Qwen2 operations on SM75."""

import runpy
from importlib.metadata import version

from sglang.srt.custom_op import CustomOp

if version("sglang") != "0.5.5":
    raise RuntimeError("This Turing workaround targets SGLang 0.5.5 only")

# Apply the dispatch choice in the server and its spawned model workers.
# The stock sgl-kernel wheel lacks SM75 kernels. Keep Triton attention.
original_dispatch = CustomOp.dispatch_forward


def dispatch(self):
    if type(self).__name__ in {"RMSNorm", "RotaryEmbedding", "SiluAndMul"}:
        return self.forward_native
    return original_dispatch(self)


CustomOp.dispatch_forward = dispatch

if __name__ == "__main__":
    runpy.run_module("sglang.launch_server", run_name="__main__")
