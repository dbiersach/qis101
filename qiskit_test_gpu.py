#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#     "qiskit==2.5.2",
#     "qiskit-aer-gpu==0.18.4 ; sys_platform == 'linux' and platform_machine == 'x86_64'",
#     "qiskit-aer==0.18.4 ; sys_platform != 'linux' or platform_machine != 'x86_64'",
# ]
# ///
"""qiskit_test_gpu.py

Time quantum circuit simulations on the CPU and on an NVIDIA GPU.

Run this script from a terminal with:

    uv run qiskit_test_gpu.py

The block at the top of this file gives the script its own copy of the
Qiskit Aer simulator. Aer supports the GPU only on Linux, which includes
Ubuntu in WSL. On any other computer the script times the CPU alone.
"""

import time

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import quantum_volume
from qiskit_aer import AerSimulator

QUBIT_COUNTS = [4, 8, 12, 16, 20, 24]
DEPTH = 10
SHOTS = 1000
REPEATS = 3


def time_circuit(circuit: QuantumCircuit, device: str) -> float:
    """Return the fastest of several simulation times, in seconds."""
    backend = AerSimulator(method="statevector", device=device)
    isa_circuit = transpile(circuit, backend, optimization_level=0)
    times: list[float] = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        result = backend.run(isa_circuit, shots=SHOTS).result()
        times.append(time.perf_counter() - start)
        if not result.success:
            raise RuntimeError(f"{device} simulation failed: {result.status}")
    return min(times)


def main() -> None:
    """Compare simulation times as the number of qubits grows."""
    # Aer declares that this list can be None, so "or []" supplies an empty list
    available = AerSimulator().available_devices() or []
    devices = [d for d in ("CPU", "GPU") if d in available]
    print(f"Devices Qiskit Aer can use: {', '.join(devices)}")
    if "GPU" not in devices:
        print("No usable GPU was found, so only the CPU is timed")
        print("Qiskit's GPU simulator runs only on Linux, including Ubuntu in WSL")
        print("There, with an NVIDIA GPU, run: uv run qiskit_test_gpu.py")

    # The statevector holds one complex amplitude for each of the 2^n basis
    # states, so each added qubit doubles the memory and the work
    print(f"\n{'Qubits':>6} {'Amplitudes':>12}", *(f"{d + ' (s)':>9}" for d in devices))
    for num_qubits in QUBIT_COUNTS:
        # A quantum volume circuit applies random two-qubit gates in layers
        circuit = quantum_volume(num_qubits, DEPTH, seed=1)
        circuit.measure_all()
        times = [time_circuit(circuit, device) for device in devices]
        print(f"{num_qubits:>6} {2**num_qubits:>12,}", *(f"{t:>9.3f}" for t in times))


if __name__ == "__main__":
    main()
