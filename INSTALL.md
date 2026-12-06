# Install and launch

QK26-D opens through **Launch Scalable Lab.cmd** or the existing portable launcher. CPU runtime remains NumPy-only. GPU and Qiskit use separate optional environments; see [GPU/server setup](GPU_SERVER_GUIDE.md) and [interoperability](INTEROPERABILITY.md). No owner's existing environment needs changing.

Use Python 3.11 or newer with Tkinter. Windows proof testing used Python 3.11.15 and NumPy 2.4.4. The accepted QK26-D release campaign was not repeated on Linux/macOS; the preceding QK25 was independently reviewed on Linux/Python 3.13. A standard python.org Windows installation includes Tkinter. A graphical desktop is required for the UI checks, but not for the Python API.

Extract the whole archive to a writable folder. From Command Prompt in `QuantumLab`:

```bat
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip "setuptools>=84.1.0"
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -I -B quantum_lab.py
```

Then double-click **Launch Quantum Lab.cmd**. The launcher uses `.venv\Scripts\python.exe` next to itself; it does not activate or depend on a named conda environment or a fixed owner directory. To use another existing isolated interpreter, set `QKLAB_PYTHON` to its executable before launching. Arguments such as `--observer`, `--legacy` and `--network architecture.json` pass through.

NumPy is the only non-standard runtime dependency. SymPy/mpmath are needed for the exact native geometry verification, not ordinary application execution:

```bat
.venv\Scripts\python.exe -m pip install -r requirements-verification.txt
```

Optional independent interoperability/audit setup:

```bat
py -3.11 -m venv .verification-venv
.verification-venv\Scripts\python.exe -m pip install --upgrade pip "setuptools>=84.1.0"
.verification-venv\Scripts\python.exe -m pip install -r requirements-interop.txt -r requirements-audit.txt -r requirements-verification.txt
```

QK26-D dependency auditing identified installer vulnerabilities in setuptools 79.0.1. The isolated tested environments use 84.1.0; no owner environment was upgraded. The source distribution includes no installer or optional-library binaries. Follow normal verified TLS installation; do not disable certificate checking to work around a proxy.

Installation needs access to package distributions unless you provide an offline wheelhouse. Runtime has no network requirement. In a managed network with a private TLS issuer, configure your organization's trusted CA bundle using pip's documented certificate option; do not disable certificate verification. The owner-machine test used the Windows trusted CA roots after the default pip bundle rejected the issuer. No package was installed into the existing owner environment.

Do not copy a virtual environment between machines. Create it locally. Python, NumPy, Tcl/Tk and optional verification packages are installed separately and retain their own notices. They are not bundled in this source distribution.

On other platforms, the equivalent commands are `python3 -m venv .venv`, `.venv/bin/python -m pip install -r requirements.txt` and `.venv/bin/python -B quantum_lab.py`; native interaction there remains unverified. On Linux, Tkinter may require the platform's Python Tk package.

The workspace retains its established layout. Horizontal/vertical outer scrollbars support smaller windows down to 1000×650 logical pixels, with a separate scroll area for Program's advanced controls. Around 1480×950 is more comfortable. Font/display scaling can change how much fits.

Save experiments outside the application directory so the release manifest remains verifiable. The preserved Qutrit Lab enforces this explicitly. User saves do not require administrator rights or any network service.

If startup fails: run the last command from Command Prompt to see the error; check that NumPy imports and `python -m tkinter` opens a test window. A missing `.venv` produces setup instructions instead of silently falling back to a different system interpreter. Never change scientific source files to resolve an integrity error; re-extract a verified release.

## Experimental v0.2-beta.1 additions

The stable instructions above remain valid. CPU Native Lab adds SymPy, Pillow,
psutil and plotting dependencies through `requirements-native.txt`. The optional
GPU scanner uses `requirements-native-gpu.txt`. Follow the separate
[three-environment quick start](docs/beta/START_HERE.md); the beta does not replace
the stable launchers. Current platform checks are in
[beta verification](docs/beta/VERIFICATION.md).
