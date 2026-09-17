"""Non-decoupled front for the vLLM model, via BLS (Business Logic Scripting).

Triton's vLLM backend is always "decoupled" (it streams responses), and
Triton's SageMaker /invocations handler refuses decoupled models. This
Python-backend model takes a plain request, calls `finsight` (the vLLM
model) in-process with stream=false, drains its response stream, and
returns a single text_output tensor. SAGEMAKER_TRITON_DEFAULT_MODEL_NAME
points at this model, so clients never see the decoupled one.
"""

import json

import numpy as np
import triton_python_backend_utils as pb_utils

VLLM_MODEL = "finsight"


class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            inputs = [
                pb_utils.get_input_tensor_by_name(request, "text_input"),
                pb_utils.Tensor("stream", np.array([False], dtype=bool)),
                pb_utils.Tensor("exclude_input_in_output", np.array([True], dtype=bool)),
            ]
            sampling = pb_utils.get_input_tensor_by_name(request, "sampling_parameters")
            if sampling is not None:
                inputs.append(sampling)

            infer = pb_utils.InferenceRequest(
                model_name=VLLM_MODEL,
                requested_output_names=["text_output"],
                inputs=inputs,
            )
            parts = []
            for resp in infer.exec(decoupled=True):
                if resp.has_error():
                    raise pb_utils.TritonModelException(resp.error().message())
                out = pb_utils.get_output_tensor_by_name(resp, "text_output")
                if out is None:
                    continue
                for item in out.as_numpy().flatten():
                    parts.append(item.decode("utf-8") if isinstance(item, bytes) else str(item))

            responses.append(pb_utils.InferenceResponse(output_tensors=[
                pb_utils.Tensor("text_output", np.array(["".join(parts)], dtype=object)),
            ]))
        return responses
