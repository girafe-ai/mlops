import io

import numpy as np
import triton_python_backend_utils as pb_utils
from PIL import Image

HEIGHT = 256
WIDTH = 512


class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            image_bytes = pb_utils.get_input_tensor_by_name(
                request, "IMAGE_BYTES"
            ).as_numpy()
            try:
                with Image.open(io.BytesIO(image_bytes.tobytes())) as source:
                    if source.format not in ("PNG", "JPEG"):
                        raise ValueError("Unsupported image format")
                    rgb = source.convert("RGB")
                    image = rgb.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
            except (OSError, ValueError, Image.DecompressionBombError):
                responses.append(
                    pb_utils.InferenceResponse(
                        error=pb_utils.TritonError(
                            "Expected an encoded PNG or JPEG image."
                        )
                    )
                )
                continue

            array = np.asarray(image, dtype=np.float32) / 255.0
            nchw = np.ascontiguousarray(array.transpose(2, 0, 1)[None, ...])
            output = pb_utils.Tensor("IMAGE_TENSOR", nchw)
            responses.append(pb_utils.InferenceResponse(output_tensors=[output]))
        return responses
