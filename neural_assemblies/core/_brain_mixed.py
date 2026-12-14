"""A Brain whose areas live on different engines: connectomes kept across engines, neuron ids
of a source, sparse sources driving an explicit target, connectomes synchronized.

A mixin of Brain (brain.py), which owns the state these methods read."""

from typing import List

import numpy as np

from .backend import get_xp, to_cpu
from .index_spaces import CompactIdx, to_neuron_ids, validated_indices
from .connectome import Connectome, dense_connectome_or_new, is_dense_connectome
from ._brain_state import BrainState


class BrainMixedEngines(BrainState):
    """Cross-engine connectomes and drive (mixed into Brain)."""

    def _preserve_mixed_connectomes(self) -> None:
        """Install dense cross-connectomes for explicit↔sparse mixed edges."""
        sparse_eng = self._engine
        if sparse_eng is not None and hasattr(sparse_eng, "_area_conns"):
            for src_name, src_area in self.areas.items():
                if not src_area.explicit:
                    continue
                for tgt_name, tgt_area in self.areas.items():
                    if src_name == tgt_name or tgt_area.explicit:
                        continue
                    existing = self.connectomes.get(src_name, {}).get(tgt_name)
                    dense = dense_connectome_or_new(
                        existing,
                        source_size=src_area.n,
                        target_size=tgt_area.n,
                        p=self.p,
                        rng=self._conn_rng,
                    )
                    if not is_dense_connectome(existing):
                        self.connectomes.setdefault(src_name, {})[tgt_name] = dense
                    if hasattr(sparse_eng, "set_dense_area_conn"):
                        sparse_eng.set_dense_area_conn(src_name, tgt_name, dense)
                    else:
                        sparse_eng._area_conns[src_name][tgt_name] = dense

        # Sparse → explicit: dense connectomes live on brain.connectomes for drive merge
        for src_name, src_area in self.areas.items():
            if src_area.explicit:
                continue
            for tgt_name, tgt_area in self.areas.items():
                if src_name == tgt_name or not tgt_area.explicit:
                    continue
                existing = self.connectomes.get(src_name, {}).get(tgt_name)
                if not is_dense_connectome(existing):
                    dense = Connectome(
                        src_area.n, tgt_area.n, self.p, sparse=False,
                        rng=self._conn_rng,
                    )
                    self.connectomes.setdefault(src_name, {})[tgt_name] = dense
                if self._explicit_engine is not None and hasattr(
                    self._explicit_engine, "_area_conns"
                ):
                    dense = self.connectomes[src_name][tgt_name]
                    if src_name not in self._explicit_engine._area_conns:
                        self._explicit_engine._area_conns[src_name] = {}
                    self._explicit_engine._area_conns[src_name][tgt_name] = dense

    def _source_neuron_ids(self, source_name):
        """Specification: neural_assemblies/ir/VERIFICATION.md#contract-supervised-reinforcement

        Resolve active source positions to stable IDs for full-population fibers.
        """
        source = self.areas[source_name]
        compact = validated_indices(to_cpu(source.winners), upper=source.n,
                                    label=f"{source_name} winners", unique=True)
        mapping = self._engine_for(source).get_neuron_id_mapping(source_name)
        if mapping is not None:
            compact = validated_indices(compact, upper=len(mapping),
                                        label=f"{source_name} compact winners")
            ids = to_neuron_ids(CompactIdx(compact), mapping)
        else:
            ids = compact
        return validated_indices(ids, upper=source.n, label=f"{source_name} neuron IDs",
                                 unique=True)

    def _sparse_sources_drive_to_explicit(
        self, target_name: str, sparse_source_names: List[str],
    ) -> np.ndarray:
        """Specification: docs/reviews/whole-codebase/SEMANTIC_CARDS.md#contract-mixed-drive-indices

        Sum stable-neuron rows, rejecting invalid compact indices and mappings.
        """
        xp = get_xp()
        tgt = self.areas[target_name]
        drive = xp.zeros(tgt.n, dtype=xp.float32)

        for src_name in sparse_source_names:
            real_ids = self._source_neuron_ids(src_name)
            if real_ids.size == 0:
                continue
            conn = self.connectomes.get(src_name, {}).get(target_name)
            if not isinstance(conn, Connectome) or conn.sparse:
                continue
            rows = validated_indices(real_ids, upper=conn.weights.shape[0],
                                     label=f"{src_name}->{target_name} neuron rows")
            drive += conn.weights[rows].sum(axis=0).astype(xp.float32, copy=False)
        return np.array(to_cpu(drive), dtype=np.float32)

    def _sync_engine_connectomes(self):
        """Replace Brain's connectome dicts with references to the engine's objects.

        After this call, ``self.connectomes[src][tgt]`` and
        ``self.connectomes_by_stimulus[stim][area]`` point to the same
        Connectome instances the engine uses for projection and plasticity.
        """
        for engine in (self._engine, self._explicit_engine):
            if engine is None:
                continue
            if hasattr(engine, '_area_conns'):
                for src in engine._area_conns:
                    if src not in self.connectomes:
                        self.connectomes[src] = {}
                    for tgt in engine._area_conns[src]:
                        self.connectomes[src][tgt] = engine._area_conns[src][tgt]
            if hasattr(engine, '_stim_conns'):
                for stim in engine._stim_conns:
                    if stim not in self.connectomes_by_stimulus:
                        self.connectomes_by_stimulus[stim] = {}
                    for area in engine._stim_conns[stim]:
                        self.connectomes_by_stimulus[stim][area] = engine._stim_conns[stim][area]
        self._preserve_mixed_connectomes()
