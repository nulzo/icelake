"""Bind facts and directed relations to the selected turns before reconciliation."""

from __future__ import annotations

import logging
import re
from itertools import batched

from icelake.ingest.dialogue import Dialogue
from icelake.ingest.gates import SNOWFLAKE
from icelake.ingest.reconcile import Collision
from icelake.ingest.roster import Roster
from icelake.models.facts import FactCategory
from icelake.models.graph import EntityKind
from icelake.models.operations import (
    ProposedEntity,
    ProposedFact,
    ProposedRelation,
    ReconcileDecision,
    ReconcileKind,
)
from icelake.ports.citations import CitationCandidate, CitationVerifier

type Candidate = tuple[ProposedFact, str | None, str | None]
logger = logging.getLogger(__name__)
_TOKEN = re.compile(r"\bp\d+\b")
_REPORT = re.compile(r"\b(?:reports?|reported|claims?|claimed|says|said)\s+that\b", re.I)
_TENTATIVE = re.compile(r"\b(?:considering|thinking (?:of|about)|might|maybe|possibly)\b", re.I)


def _ground_relation(
    edge: ProposedRelation, speaker: str, subject: str, cited: str
) -> ProposedRelation | None:
    # Membership of the batch alone cannot authorize a person endpoint. A report
    # about another member never proves that member's stance or actions.
    if edge.from_token != speaker or edge.from_entity or edge.to_token == "server":
        return None
    if bool(edge.to_entity) == bool(edge.to_token) or edge.to_token == speaker:
        return None
    if subject not in (speaker, "server") and edge.to_token != subject:
        return None
    verb = edge.verb.strip().lower().replace(" ", "_")
    if verb in {"report", "reports", "reported", "says", "claims"}:
        return None
    if edge.to_entity and (
        _TOKEN.search(edge.to_entity) or "<@" in edge.to_entity or SNOWFLAKE.search(edge.to_entity)
    ):
        return None
    if _TENTATIVE.search(cited) and verb in {"owns", "bought", "plans_to_buy", "will_buy"}:
        if verb != "plans_to_buy":
            return None
        return edge.model_copy(update={"verb": "is_considering"})
    return edge


def _valid_report(
    candidate: ProposedFact, roster: Roster, speaker: str, subject: str, mentions: tuple[str, ...]
) -> bool:
    if report := _REPORT.search(candidate.text):
        # A different reporter cannot be asserted on the strength of this speaker's words.
        author = roster.name_for(speaker)
        prefix = candidate.text[: report.start()].strip().casefold()
        if not author or prefix not in {author.casefold(), speaker}:
            return False
        # Never turn "A says that <@B> ..." into community lore about C.
        mentioned = set(mentions)
        if mentioned and roster.user_id_for(subject) not in mentioned:
            return False
        about = candidate.text[report.end() :].strip().casefold()
        if mentioned and not any(
            re.match(re.escape(label.casefold()) + r"(?!\w)", about)
            for label in (subject, roster.name_for(subject))
            if label
        ):
            return False
    return True


def _endpoints(
    candidate: ProposedFact, speaker: str, subject: str, cited: str
) -> tuple[tuple[ProposedEntity, ...], tuple[ProposedRelation, ...]] | None:
    # A name invented in place of a Discord mention is not a named entity.
    def literal(name: str) -> bool:
        return bool(re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", cited, re.I))

    entities = tuple(
        item
        for item in candidate.entities
        if not _TOKEN.search(item.name)
        and "<@" not in item.name
        and not SNOWFLAKE.search(item.name)
        and (item.kind is not EntityKind.PERSON or literal(item.name))
    )
    invalid_names = {item.name.casefold() for item in candidate.entities if item not in entities}
    if any(name in candidate.text.casefold() for name in invalid_names):
        return None
    relations = tuple(
        valid
        for edge in candidate.relations
        if (edge.to_entity or "").casefold() not in invalid_names
        if not edge.to_entity
        or candidate.category is not FactCategory.RELATIONSHIPS
        or literal(edge.to_entity)
        if (valid := _ground_relation(edge, speaker, subject, cited)) is not None
    )
    return entities, relations


def bind_candidate(candidate: ProposedFact, dialogue: Dialogue, roster: Roster) -> Candidate | None:
    """Check identity against the cited turns and select the actual primary speaker."""
    if not candidate.source_message_indexes or not dialogue.grounded(candidate, roster):
        return None
    indexes = tuple(dict.fromkeys(candidate.source_message_indexes))
    speakers = {i: roster.token_for(dialogue.messages[i - 1].author_id) for i in indexes}
    speaker = candidate.speaker_token or speakers[indexes[-1]]
    if not speaker or speaker not in speakers.values():
        return None
    primary = next(i for i in reversed(indexes) if speakers[i] == speaker)
    subject = candidate.subject_token.strip()
    cited = " ".join(dialogue.messages[i - 1].content for i in indexes)
    text = roster.bind_names(candidate.text)
    if _TOKEN.search(text):
        return None
    if not _valid_report(candidate, roster, speaker, subject, dialogue.mentions(candidate)):
        return None

    grounded = _endpoints(candidate, speaker, subject, cited)
    if grounded is None:
        return None
    entities, relations = grounded
    bound = candidate.model_copy(
        update={
            "text": text,
            "relations": relations,
            "entities": entities,
            "speaker_token": speaker,
            "source_message_indexes": (*(i for i in indexes if i != primary), primary),
        }
    )
    return bound, roster.user_id_for(subject), roster.user_id_for(speaker)


def _checks(
    candidate: ProposedFact, roster: Roster, messages: tuple[tuple[str, str], ...]
) -> tuple[CitationCandidate, ...]:
    def label(token: str) -> str:
        return f"{token} ({roster.name_for(token) or 'community'})"

    turns = [messages[i - 1] for i in candidate.source_message_indexes]
    evidence = "\n".join(
        f"{label(author)}: {_TOKEN.sub(lambda m: label(m[0]), text)}" for author, text in turns
    )
    if len(evidence) > 4000:
        return ()
    speaker = label(candidate.speaker_token or "")
    subject = label(candidate.subject_token)
    entities = ", ".join(item.name for item in candidate.entities)
    claims = [f"Speaker {speaker}. Subject {subject}. Fact: {candidate.text}"]
    if entities:
        claims[0] += f" Referenced entities: {entities}"
    for edge in candidate.relations[:2]:
        target = label(edge.to_token) if edge.to_token else edge.to_entity
        claims.append(f"Directed action: {speaker} → {edge.verb} → {target}")
    return tuple(
        CitationCandidate(id=i, claim=claim, evidence=evidence)
        for i, claim in enumerate(claims)
        if len(claim) <= 4000
    )


async def verify_candidates(
    candidates: list[Candidate],
    roster: Roster,
    messages: tuple[tuple[str, str], ...],
    verifier: CitationVerifier,
) -> list[Candidate]:
    """Require independent support for each fact and each of its graph statements."""
    accepted: list[Candidate] = []
    for group in batched(candidates, 12):
        checks = tuple(
            check.model_copy(update={"id": 3 * i + check.id})
            for i, (proposal, _, _) in enumerate(group)
            for check in _checks(proposal, roster, messages)
        )
        if not checks:
            continue
        decision = await verifier.verify(checks)
        supported = {check.id for check in checks}.intersection(decision.supported_ids)
        for i, (proposal, subject, speaker) in enumerate(group):
            if 3 * i not in supported:
                continue
            relations = tuple(
                edge for j, edge in enumerate(proposal.relations[:2], 1) if 3 * i + j in supported
            )
            accepted.append(
                (proposal.model_copy(update={"relations": relations}), subject, speaker)
            )
        logger.info("Grounding checked=%d supported=%d", len(checks), len(supported))
    return accepted


async def verify_reinforcements(
    collisions: list[Collision],
    decisions: dict[int, tuple[ReconcileDecision, ...]],
    roster: Roster,
    dialogue: Dialogue,
    verifier: CitationVerifier,
) -> set[tuple[int, str]]:
    """Check the old wording against new evidence before adding alternative proof."""
    targets = []
    messages = dialogue.render(roster)
    for index, collision in enumerate(collisions):
        ids = {d.target_id for d in decisions.get(index, ()) if d.kind is ReconcileKind.NOOP}
        for old in collision.neighbors:
            if old.id not in ids:
                continue
            proposal = collision.candidate.model_copy(
                update={"text": old.text, "relations": (), "entities": ()}
            )
            checks = _checks(proposal, roster, messages)
            if checks:
                targets.append(((index, old.id), checks[0]))
    supported: set[tuple[int, str]] = set()
    for group in batched(targets, 36):
        checks = tuple(check.model_copy(update={"id": i}) for i, (_, check) in enumerate(group))
        decision = await verifier.verify(checks)
        supported.update(key for i, (key, _) in enumerate(group) if i in decision.supported_ids)
    return supported
