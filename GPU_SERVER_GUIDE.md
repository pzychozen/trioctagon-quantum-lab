# Optional GPU and computing servers

The CPU source package needs NumPy only. Install GPU packages in a **new** environment, never the owner's existing torment environment. Windows proof used Python 3.11.15, NumPy 2.4.4, CuPy 14.2.0 with CUDA 12.9 component wheels and one RTX 4090. Complex128 gates, measurement and reductions execute on GPU. Small density outputs and explicit checkpoint chunks transfer to host; context/JIT cost is separate from warm timings.

## Windows setup

```bat
py -3.11 -m venv .gpu-venv
.gpu-venv\Scripts\python.exe -m pip install --upgrade pip "setuptools>=84.1.0"
.gpu-venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.gpu-venv\Scripts\python.exe -B computing_cli.py devices
set QKLAB_PYTHON=%CD%\.gpu-venv\Scripts\python.exe
call "Launch Scalable Lab.cmd"
```

The CuPy `[ctk]` extra installs CUDA components per environment; a compatible NVIDIA driver remains necessary. Install only one CuPy wheel variant. Follow [official CuPy installation guidance](https://docs.cupy.dev/en/stable/install.html) for other supported driver/platform combinations. Only CUDA 12 was tested here. This host emitted a CUDA_PATH detection warning, but actual compiled kernels passed; run the adapter tests rather than treating detection alone as execution evidence. Unsupported GPU selections reject without CPU fallback.

## Linux headless setup — prepared, not remotely tested

```sh
python3.11 -m venv .gpu-venv
.gpu-venv/bin/python -m pip install --upgrade pip 'setuptools>=84.1.0'
.gpu-venv/bin/python -m pip install -r requirements-gpu.txt
.gpu-venv/bin/python -B computing_cli.py devices
.gpu-venv/bin/python -B tests/computing_adapters.py --gpu --output adapter-proof
.gpu-venv/bin/python -B computing_cli.py execute jobs/training.json --output jobs/trained
```

No Tk/display is required for headless jobs. Create environments on the destination; do not copy Windows venvs. Keep relative CSV paths beside the job JSON. Set `configuration.device="GPU"` and `gpu_id=0`. Independent campaigns may set `workers=2,gpu_ids=[0,1]` only when both GPUs exist. IDs follow CuPy's visible-device numbering if CUDA_VISIBLE_DEVICES is set externally. Review aggregate RAM/VRAM/disk budgets before starting workers.

Two independent processes sharing **one** RTX 4090 were tested. Multiple physical GPUs, Linux servers and distributed joint states were not. Every worker owns a complete joint state. Small readout QR fits remain on CPU; vector operations run on GPU. Preserve raw results/progress/source identities/checkpoint lineage when moving jobs back to a workstation. Ctrl+C and resume use the rules in COMPUTING_GUIDE.md. No cloud account, credentials, provisioner, paid allocation or automatic upload is included.

## Distributed states remain an extension

NVIDIA provides [cuStateVec APIs](https://docs.nvidia.com/cuda/cuquantum/latest/custatevec/index.html) and [distributed state-vector facilities](https://docs.nvidia.com/cuda/cuquantum/latest/custatevec/overview/ex-statevector-distribution.html). They need a distinct adapter, communication/topology setup and complete entangled-state validation across devices. This one-GPU host cannot verify that extension. It is not selectable and independent workers do not claim to implement it.

Benchmarks synchronize actual GPU work and separate warm-up, gate batches, reductions and transfers, following [CuPy performance guidance](https://docs.cupy.dev/en/stable/user_guide/performance.html). Small workloads can be slower on GPU. Results describe conventional simulation efficiency, not physical quantum or geometric superiority. CuPy/CUDA packages retain their own notices and are separately installed; the source ZIP contains no GPU binaries.
