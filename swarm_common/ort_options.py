"""Shared ONNX Runtime session options for the child services."""

from __future__ import annotations

import os

import onnxruntime as ort


def session_options() -> ort.SessionOptions:
    """Session options driven by SWARM_ORT_THREADS.

    By default ONNX Runtime sizes its intra-op pool to every core and keeps those threads spinning
    between requests. That is fastest for one model alone on a machine, but Child 1 and Child 2 run
    side by side (and next to the orchestrator, broker and DB) on one edge box: in the Compose stack
    on a 6-core VM both children spinning on all cores made each inference 10-30x slower than
    natively and caused 2 s timeouts. Setting SWARM_ORT_THREADS caps the pool and disables spinning.
    Unset (the default for tests and the offline eval) keeps ONNX Runtime's own defaults.
    """
    opts = ort.SessionOptions()
    raw = os.environ.get("SWARM_ORT_THREADS")
    if raw:
        opts.intra_op_num_threads = max(1, int(raw))
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return opts
