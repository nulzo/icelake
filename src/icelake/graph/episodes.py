"""Count recent, attributable contributions without inferring a preference."""

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from itertools import pairwise

from icelake.graph.topics import TopicIntent
from icelake.models.facts import AttributionType, FactRecord, SourceRole
from icelake.models.graph import RelationEdge

_WINDOW = timedelta(days=90)
_IDLE = timedelta(minutes=30)


def recurring(turns: set[datetime]) -> bool:
    """Require three separate episodes on two or more UTC dates."""
    if len(turns) < 3 or len({t.date() for t in turns}) < 2:
        return False
    ordered = sorted(turns)
    return sum(b - a >= _IDLE for a, b in pairwise(ordered)) >= 2


@dataclass(slots=True)
class Firsthand:
    """Request-local projection of already verified evidence. Never count a parent."""

    now: datetime
    _turns: dict[tuple[str, str], set[datetime]] = field(default_factory=dict, init=False)

    def observe(self, record: FactRecord) -> None:
        uid = record.subject_id
        if not uid or record.attribution.type not in (AttributionType.SELF, AttributionType.MANUAL):
            return
        if record.attribution.actor_id not in (None, uid) or record.attribution.speaker_id not in (
            None,
            uid,
        ):
            return
        for ref in record.citations:
            when = ref.created_at
            if (
                ref.role is not SourceRole.PRIMARY
                or ref.author_id != uid
                or not when
                or not when.tzinfo
            ):
                continue
            if when <= self.now:
                self._turns.setdefault((uid, record.id), set()).add(when.astimezone(UTC))

    def select(self, edges: list[RelationEdge], intent: TopicIntent) -> list[RelationEdge]:
        """Combine aliases for one speaker and topic, retaining only contributing proofs."""
        grouped: dict[tuple[str, str], set[datetime]] = defaultdict(set)
        selected = []
        for edge in edges:
            ids = []
            for fid in edge.evidence_fact_ids:
                times = self._turns.get((edge.src_id, fid))
                if not times:
                    continue
                if intent is TopicIntent.RECURRING:
                    times = {t for t in times if self.now - t <= _WINDOW}
                    if not times:
                        continue
                    grouped[edge.src_id, edge.dst_id].update(times)
                ids.append(fid)
            if ids:
                selected.append(
                    edge.model_copy(
                        update={
                            "evidence_fact_ids": tuple(ids),
                            "evidence_versions": tuple(
                                v for v in edge.evidence_versions if v[0] in ids
                            ),
                        }
                    )
                )
        if intent is TopicIntent.EXPERIENCE:
            return selected
        matches = {key for key, turns in grouped.items() if recurring(turns)}
        return [e for e in selected if (e.src_id, e.dst_id) in matches]
