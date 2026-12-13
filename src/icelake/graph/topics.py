"""Reversible topic equivalences and precise discovery questions.

These names are curated by the host, never inferred from one person's message.
A read expands equivalent spellings without modifying a single stored edge.
"""

from __future__ import annotations

from enum import StrEnum
from functools import cached_property

from pydantic import Field, field_validator

from icelake.identity.aliases import alias_slug
from icelake.models.common import FrozenModel


class TopicCatalog(FrozenModel):
    """Each group starts with its preferred spelling. Empty disables expansion."""

    groups: tuple[tuple[str, ...], ...] = Field(default=(), max_length=512)

    @field_validator("groups")
    @classmethod
    def distinct_groups(cls, groups: tuple[tuple[str, ...], ...]) -> tuple[tuple[str, ...], ...]:
        seen: set[str] = set()
        for group in groups:
            keys = {alias_slug(term) for term in group}
            if (
                not 2 <= len(group) <= 12
                or len(keys) != len(group)
                or "unknown" in keys
                or keys & seen
            ):
                raise ValueError("Supply disjoint topic groups with 2-12 distinct spellings")
            if any(len(term) > 64 for term in group):
                raise ValueError("Topic exceeds 64 characters")
            seen.update(keys)
        return groups

    @cached_property
    def index(self) -> dict[str, tuple[str, ...]]:
        result = {}
        for group in self.groups:
            slugs = tuple(dict.fromkeys(alias_slug(term) for term in group))
            for slug in slugs:
                result[slug] = slugs
        return result

    def variants(self, slug: str) -> tuple[str, ...]:
        return self.index.get(slug, (slug,))

    def canonical(self, slug: str) -> str:
        return self.variants(slug)[0]


class TopicIntent(StrEnum):
    """Only explicit verbs can answer a specific question about a member."""

    ANY = "any"
    INTERESTED = "interested"
    WORKS_ON = "works_on"
    MAKES = "makes"
    PLAYS = "plays"
    USES = "uses"
    OWNS = "owns"
    ENJOYS = "enjoys"
    DISLIKES = "dislikes"
    PLANS = "plans"
    DISCUSSES = "discusses"
    FORMER = "former"
    RECURRING = "recurring"
    EXPERIENCE = "experience"

    def accepts(self, verb: str) -> bool:
        if self is TopicIntent.RECURRING:
            return TopicIntent.DISCUSSES.accepts(verb)
        return self is TopicIntent.ANY or verb in _VERBS[self]


_VERBS = {
    TopicIntent.INTERESTED: {"interested_in", "is_interested_in", "has_interest_in"},
    TopicIntent.WORKS_ON: {"works_on", "is_working_on", "contributes_to", "maintains"},
    TopicIntent.MAKES: {"makes", "is_making", "builds", "creates", "produces", "crafts"},
    TopicIntent.PLAYS: {"plays", "regularly_plays"},
    TopicIntent.USES: {"uses", "works_with"},
    TopicIntent.OWNS: {"owns"},
    TopicIntent.ENJOYS: {"likes", "loves", "enjoys", "is_fan_of", "fan_of"},
    TopicIntent.DISLIKES: {"dislikes", "hates", "does_not_like", "does_not_enjoy"},
    TopicIntent.PLANS: {
        "plans_to_use",
        "plans_to_buy",
        "wants_to_play",
        "intends_to",
        "is_considering",
    },
    TopicIntent.DISCUSSES: {"discusses", "talks_about", "frequently_discusses"},
    TopicIntent.EXPERIENCE: {
        "has_used",
        "has_made",
        "has_built",
        "has_repaired",
        "has_played",
        "has_worked_with",
        "makes",
        "uses",
        "builds",
        "repairs",
        "works_with",
        "plays",
    },
    TopicIntent.FORMER: {
        "formerly_used",
        "used_to_play",
        "used_to_make",
        "stopped",
        "stopped_using",
    },
}


# These additional verbs describe a topic without satisfying a narrower question
# about current ownership, practice or enjoyment.
_OVERVIEW_VERBS = frozenset().union(*_VERBS.values(), {"does_not_own", "prefers", "used"})


def overview_verb(verb: str) -> bool:
    """Keep the original action when showing overlaps, including negative statements."""
    return verb in _OVERVIEW_VERBS
