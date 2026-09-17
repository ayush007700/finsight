# Triton Inference Server + vLLM backend, packaged for SageMaker (BYOC).
#
# NVIDIA publishes Triton with the vLLM backend; AWS's sagemaker-tritonserver
# image does not include it. SageMaker's container contract is small:
#   * it runs the image as `docker run <image> serve`
#   * model data is unpacked under /opt/ml/model
#   * health check GET :8080/ping, requests POST :8080/invocations
# Triton implements that contract natively (--allow-sagemaker), so the whole
# adaptation is one `serve` script.
#
# Any CUDA 12.8+ image needs NVIDIA driver >= 575 on the host. SageMaker's
# default GPU AMI ships driver 470 (the "unsupported display driver / cuda
# driver combination" crash); endpoint.py pins the driver-580 AMI
# (InferenceAmiVersion) so this image, and 25.09/CUDA 13, both run.
FROM nvcr.io/nvidia/tritonserver:25.04-vllm-python-py3

COPY serve /usr/local/bin/serve
COPY warmup.json /usr/local/share/finsight/warmup.json
RUN chmod +x /usr/local/bin/serve

# SageMaker passes no arguments other than `serve`; the NGC entrypoint
# execs whatever command it is given.
ENV SAGEMAKER_BIND_TO_PORT=8080
