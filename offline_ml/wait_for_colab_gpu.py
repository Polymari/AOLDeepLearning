"""Standalone retry-loop script for acquiring an A100 or G4 GPU session on Google Colab."""

import argparse
import time
from collections.abc import Sequence
from datetime import datetime

from offline_ml.colab_runner import _find_existing_session, _run_local_stream


def wait_for_gpu_session(
    session: str = "derm-track-a",
    gpu_order: Sequence[str] = ("A100", "G4"),
    per_try_timeout_sec: int = 60,
    cooldown_sec: int = 15,
    max_rounds: int = 0,
) -> str:
    """Retry `colab new` across `gpu_order` until a GPU session is READY, then keep it alive.

    Args:
        session: Named Colab session to create/reuse.
        gpu_order: Ordered GPU accelerator list (`A100`, `G4`, etc.).
        per_try_timeout_sec: Max seconds to wait per `colab new` attempt before next GPU/retry.
        cooldown_sec: Seconds to wait between full rounds when all candidates fail.
        max_rounds: Maximum rounds (`0` means retry indefinitely until Ctrl+C).

    Returns:
        The GPU type assigned (or `"EXISTING"` if already active).
    """
    if _find_existing_session(session):
        print(f"[ALLOC] Session '{session}' is already active!", flush=True)
        _run_local_stream(["colab", "status", "-s", session], print_prefix="  ")
        return "EXISTING"

    round_num = 0
    while max_rounds <= 0 or round_num < max_rounds:
        round_num += 1
        for gpu in gpu_order:
            now = datetime.now().strftime("%H:%M:%S")
            print(
                f"[{now}][Round {round_num}] Trying '{session}' with GPU={gpu} "
                f"(timeout={per_try_timeout_sec}s)...",
                flush=True,
            )
            rc, _ = _run_local_stream(
                ["colab", "new", "-s", session, "--gpu", gpu],
                print_prefix="  ",
                timeout_sec=per_try_timeout_sec,
            )
            if rc == 0:
                print(
                    f"\n[SUCCESS] Session '{session}' is READY on GPU={gpu}!",
                    flush=True,
                )
                _run_local_stream(["colab", "status", "-s", session], print_prefix="  ")
                _run_local_stream(["colab", "usage"], print_prefix="  ")
                print(
                    f"\nSession '{session}' is kept alive. Tell the agent to run Track A now, "
                    f"or run:\n  python -u -m offline_ml.colab_runner --session {session}",
                    flush=True,
                )
                return gpu
            print(f"  GPU={gpu} unavailable (exit={rc}).", flush=True)

        if max_rounds <= 0 or round_num < max_rounds:
            print(f"  Waiting {cooldown_sec}s before next round (Ctrl+C to stop)...", flush=True)
            time.sleep(cooldown_sec)

    raise RuntimeError(f"Could not acquire {list(gpu_order)} after {round_num} round(s).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Keep retrying Colab A100/G4 GPU allocation.")
    parser.add_argument("--session", default="derm-track-a")
    parser.add_argument("--gpu-order", nargs="+", default=["A100", "G4"])
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--cooldown", type=int, default=15)
    parser.add_argument("--max-rounds", type=int, default=0, help="0 = retry until acquired")
    args = parser.parse_args()
    wait_for_gpu_session(
        session=args.session,
        gpu_order=args.gpu_order,
        per_try_timeout_sec=args.timeout,
        cooldown_sec=args.cooldown,
        max_rounds=args.max_rounds,
    )


if __name__ == "__main__":
    main()
