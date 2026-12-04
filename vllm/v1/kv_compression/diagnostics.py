# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 Maurya Panchal
"""Opt-in worker diagnostics for offline benchmark clients."""


class SnapshotStatsWorkerExtension:
    """Opt-in named worker RPC for inspecting snapshots in offline measurements."""

    def drain_page_trace(self):
        """Drain allocations as (logical end, full bytes, recurrent bytes)."""
        adapter = self.model_runner.kv_compression
        points = getattr(adapter, "page_trace", [])
        adapter.page_trace = []
        return points

    def actkv_snapshot_stats(self):
        parked = self.model_runner.kv_compression.parked
        return [
            {
                "evicted": state.evicted,
                "peak_resident": state.peak_resident,
                "peak_full_bytes": state.peak_full_bytes,
                "peak_recurrent_bytes": state.peak_recurrent_bytes,
                "released_pages": state.released_pages,
                "protected_tokens": state.protected,
                "policy": state.policy.stats(),
            }
            for state in parked.values()
        ]
