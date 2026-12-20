"""Child 3 LoRA generation in its own process (keeps PyTorch's libomp away from FAISS in the demo).

Protocol: one JSON request per stdin line {"base_model", "adapter_path", "messages"};
one reply per stdout line, prefixed with REPLY_PREFIX: {"raw": str} or {"error": str}.
"""

from __future__ import annotations

import json
import sys

REPLY_PREFIX = "@@LORA@@"


def main() -> None:  # pragma: no cover
    from child3_action.reasoner import mlx_lora_generate

    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            reply = {
                "raw": mlx_lora_generate(req["base_model"], req["adapter_path"], req["messages"])
            }
        except Exception as exc:  # reported back so the reasoner escalates instead of hanging
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(REPLY_PREFIX + json.dumps(reply) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":  # pragma: no cover
    main()
