# Third-party and retained notices

This source distribution bundles no Python interpreter, dependency wheels,
CUDA libraries or other third-party binaries. Dependency installation is separate.
Retain the licenses/notices supplied with the versions you install or redistribute.

| Separately installed component | Project licensing / notice source |
|---|---|
| Python and Tcl/Tk | Python PSF license and bundled third-party notices; Tcl/Tk notices in the interpreter installation |
| NumPy | BSD-3-Clause project license plus the selected wheel's bundled-library notices |
| SymPy / mpmath (verification) | BSD-style project notices |
| CuPy (optional GPU) | MIT project license; CUDA/NVIDIA components have their own terms |
| Qiskit / Qiskit Aer (optional interoperability/MPS) | Apache-2.0 project licenses and their dependency notices |
| Ruff, Bandit, pip-audit (optional verification tools) | Their separately installed package license and notice files |

No rights in these projects are granted by the owner's application license. A
future bundled executable or wheelhouse needs its own complete dependency notice
inventory. The native TriOctagon geometry module and both original license/scope
files are unchanged in `legacy/authorities/native/`; no native NOTICE file was
present in the accepted distribution. All inline source attributions are preserved.

The official license texts were obtained from
[Apache](https://www.apache.org/licenses/LICENSE-2.0.txt) and
[Creative Commons](https://creativecommons.org/licenses/by/4.0/legalcode.txt).
The root Apache text is byte-identical to the retained native license text.

## Experimental beta dependencies

Pillow (HPND and its bundled-library notices), psutil (BSD-3-Clause), Matplotlib
(project license and dependency notices), SymPy/mpmath and NumPy are installed
separately. CuPy and the optional NVIDIA CUDA toolkit components retain their
own MIT/NVIDIA terms; no toolkit binaries are bundled. Consult the actual
installed distributions' license files. Nornweave's MIT source notice and the
native scientific kernel's Apache-2.0 scope are included verbatim in
`native_lab/vendor/notices/`.
