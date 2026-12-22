import numpy as np
import triton_python_backend_utils as pb_utils

CLASS_COLORS = np.asarray([[41, 56, 79], [224, 87, 56], [51, 194, 161]], dtype=np.uint8)


class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            logits = pb_utils.get_input_tensor_by_name(request, "LOGITS").as_numpy()
            pred = logits.argmax(axis=1).astype(np.uint8)
            color = CLASS_COLORS[pred]
            hist = np.bincount(pred.reshape(-1), minlength=len(CLASS_COLORS)).astype(
                np.uint64
            )

            shifted = logits - logits.max(axis=1, keepdims=True)
            exp = np.exp(shifted).astype(np.float32)
            probs = exp / exp.sum(axis=1, keepdims=True)
            mean_confidence = probs.max(axis=1).mean(dtype=np.float32)
            mean_confidence = np.asarray([mean_confidence], dtype=np.float32)

            responses.append(
                pb_utils.InferenceResponse(
                    output_tensors=[
                        pb_utils.Tensor("PRED_MASK", pred),
                        pb_utils.Tensor("COLOR_MASK", color),
                        pb_utils.Tensor("CLASS_HISTOGRAM", hist),
                        pb_utils.Tensor("MEAN_CONFIDENCE", mean_confidence),
                    ]
                )
            )
        return responses
