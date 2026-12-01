"""Copy-detection gold cases run through direct edge writes.

Every write states the same fact in the same words, so the fact's support count
shows how many of the source texts count as independent sources.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.policy import SourceClass


_NDC_01_TEXTS = (
    (
        "alice",
        (
            "Priya moved to the Berlin office on the first of March and now leads"
            " the data platform team, which has grown from four engineers to nine"
            " since last autumn."
        ),
    ),
    (
        "bob",
        (
            "FYI - forwarded message below.\n\nPriya moved to the Berlin office on "
            "the first of March and now leads the data platform team, which has "
            "grown from four engineers to nine since last autumn."
        ),
    ),
    (
        "carol",
        (
            "Priya moved to the Berlin office on the first of March and now leads"
            " the data platform tema, which has grown form four engineers to nine"
            " since last atuumn."
        ),
    ),
)
_NDC_02_TEXTS = (
    (
        "alice",
        (
            "Priya moved to the Berlin office on the first of March and now leads"
            " the data platform team, which has grown from four engineers to nine"
            " since last autumn."
        ),
    ),
    (
        "bob",
        (
            "FYI - forwarded message below.\n\nPriya moved to the Berlin office on "
            "the first of March and now leads the dtaa platform team, whcih has "
            "grown from four engineers to nine snice last autumn."
        ),
    ),
    (
        "carol",
        (
            "FYI - forwarded message below. Priya moved to the Berlin office on "
            "the first of March and now leads the dtaa platform team, whcih has "
            "grown from four engineers to"
        ),
    ),
    (
        "dave",
        (
            "FYI - forwarded message below.\n\nFYI - forwarded message below. Priya"
            " moved to the Berlin ofifce on the first of March and now ledas the "
            "dtaa platform team, whcih has grown form four engineers to"
        ),
    ),
    (
        "erin",
        (
            "FYI - forwarded message below.\n\nFYI - forwarded message below.\n\nFYI "
            "- forwarded message below. Priya moved to the Berlin ofifce on the "
            "first of March and now ledas the dtaa platform team, whcih has grown"
            " form four engineers to"
        ),
    ),
)
_NDC_03_TEXTS = (
    (
        "alice",
        (
            "The quarterly invoice from Northwind was paid late because the "
            "purchase order referenced the old billing address, so finance had to"
            " reissue it and the vendor added a two percent fee."
        ),
    ),
    (
        "bob",
        (
            "Passing this along because I think it affects the plan we discussed "
            "last week. Please read it carefully before the meeting, since a "
            "couple of the details change what we can promise to the customer, "
            "and I would rather we agree on the wording now than correct "
            "ourselves later. Let me know if anything here looks wrong to you, "
            "and if it does, reply to me directly instead of the whole list so we"
            " can sort it out quickly.\n\n> The quarterly invoice from Northwind "
            "was paid late because the purchase order referenced the old billing "
            "address, so finance had to reissue it and the vendor added a two "
            "percent fee.\n\nPassing this along because I think it affects the plan"
            " we discussed last week."
        ),
    ),
)
_NDC_04_TEXTS = (
    (
        "alice",
        (
            "Priya moved to the Berlin office on the first of March and now leads"
            " the data platform team, which has grown from four engineers to nine"
            " since last autumn. The quarterly invoice from Northwind was paid "
            "late because the purchase order referenced the old billing address, "
            "so finance had to reissue it and the vendor added a two percent fee."
            " Our largest customer in Spain asked whether the export feature can "
            "include the audit trail, and support told them it ships in the June "
            "release but only for enterprise plans. Marcus said the flaky "
            "integration test is caused by a race between the cache warmup job "
            "and the migration runner, and he plans to serialize them before the "
            "next freeze."
        ),
    ),
    (
        "bob",
        (
            "Marcus said the flaky integration test is caused by a race between "
            "the cache warmup job and the migration runner, and he plans to "
            "serialize them before the next freeze."
        ),
    ),
)
_NDC_05_TEXTS = (
    (
        "alice",
        (
            "Our largest customer in Spain asked whether the export feature can "
            "include the audit trail, and support told them it ships in the June "
            "release but only for enterprise plans."
        ),
    ),
    (
        "bob",
        (
            "and support told them it ships in the June release but only for "
            "enterprise plans. Our largest customer in Spain asked whether the "
            "export feature can include the audit trail,"
        ),
    ),
)
_NDC_06_TEXTS = (
    (
        "alice",
        (
            "Priya moved to the Berlin office on the first of March and now leads"
            " the data platform team, which has grown from four engineers to nine"
            " since last autumn."
        ),
    ),
    (
        "bob",
        (
            "Since the first of March Priya has been working out of Berlin, where"
            " she runs the data platform group, a team that went from four to "
            "nine people over the past year."
        ),
    ),
    (
        "carol",
        (
            "Priya relocated to our Berlin site at the start of March; as head of"
            " the data platform team she now manages nine engineers, up from four"
            " last fall."
        ),
    ),
)
_NDC_07_TEXTS = (
    (
        "alice",
        (
            "Priya moved to the Berlin office on the first of March and now leads"
            " the data platform team, which has grown from four engineers to nine"
            " since last autumn."
        ),
    ),
    (
        "alice",
        (
            "Priya moved to the Berlin office on the first of March and now leads"
            " the data platform tema, which has grown form four engineers to nine"
            " since last atuumn."
        ),
    ),
)
_NDC_08_TEXTS = (
    ("alice", ("The meeting moved to 3pm")),
    ("bob", ("The meeting moved to 4pm")),
    ("carol", ("the  MEETING moved to 3PM")),
)
_NDC_09_TEXTS = (
    (
        "alice",
        (
            "Priya moved to the Berlin office on the first of March and now leads"
            " the data platform team, which has grown from four engineers to nine"
            " since last autumn."
        ),
    ),
    (
        "bob",
        (
            "charlie papa to the golf alpha on tango first oscar hotel and kilo "
            "alpha the mike platform team, which has grown from four hotel to "
            "nine since last autumn."
        ),
    ),
)
_NDC_10_TEXTS = (
    (
        "s1",
        (
            "Omar will walk the team through the refunds update on Thursday in "
            "the boardroom, and Rosa will take notes about the training items for"
            " the follow up with the security group."
        ),
    ),
    (
        "s2",
        (
            "Fatima will walk the team through the refunds update on Friday in "
            "the library, and Quin will take notes about the roadmap items for "
            "the follow up with the refunds group."
        ),
    ),
    (
        "s3",
        (
            "Jun will walk the team through the roadmap update on Friday in the "
            "annex, and Eli will take notes about the budget items for the follow"
            " up with the training group."
        ),
    ),
    (
        "s4",
        (
            "Milo will walk the team through the training update on Tuesday in "
            "the boardroom, and Omar will take notes about the budget items for "
            "the follow up with the compliance group."
        ),
    ),
    (
        "s5",
        (
            "Chen will walk the team through the budget update on Tuesday in the "
            "library, and Bela will take notes about the training items for the "
            "follow up with the budget group."
        ),
    ),
)
_NDC_11_TEXTS = (
    (
        "carol",
        (
            "Marcus said the flaky integration test is caused by a race between "
            "the cache warmup job and the migration runner, and he plans to "
            "serialize them before the next freeze."
        ),
    ),
    (
        "dave",
        (
            "Marcus said the flaky integration test is caused by a race between "
            "the cache warmup job and the migration runner, and he plans to "
            "serialize them before the next freeze."
        ),
    ),
    (
        "erin",
        (
            "FYI - forwarded message below.\n\nMarcus said the flaky integration "
            "test is caused by a race between the cache warmup job and the "
            "migration runner, and he plans to serialize them before the next "
            "freeze."
        ),
    ),
)


class CopySteps:
    """Build the steps and checks of one copy case."""

    @staticmethod
    def build(writes: Sequence[tuple[str, str]], *, support: int) -> dict[str, Any]:
        """State one fact once for each source text and check its support count."""
        steps: list[dict[str, Any]] = [
            {"call": "graph.create", "args": {}, "save": "graph"}
        ]
        steps.extend(
            {
                "call": "graph.edge.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "source_node": EdgeNodeRef(name="Alice"),
                    "target_node": EdgeNodeRef(name="Berlin"),
                    "fact_name": "LIVES_IN",
                    "fact": text,
                    "source_id": source,
                    "source_class": SourceClass.RECORD,
                },
            }
            for source, text in writes
        )
        steps.append(
            {
                "call": "graph.edge.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "edges",
            }
        )
        return {
            "steps": steps,
            "checks": [
                {"path": "edges.items", "length": 1},
                {
                    "path": "edges.items",
                    "contains_match": {"support_count": support},
                },
            ],
        }


COPY_CASES: list[dict[str, Any]] = [
    {
        "id": "copies-NDC-01",
        "category": "copies",
        "title": (
            "A forward with a header and a typo version of one message are copies"
            " of it, so three reports are one source"
        ),
        "expect": {
            "steps": [
                {
                    "source": "alice",
                    "message": 0,
                },
                {
                    "source": "bob",
                    "of": 1,
                    "edit": "forward",
                    "expect": {
                        "origin": "alice",
                        "is_copy": True,
                        "kind": "resemblance",
                    },
                },
                {
                    "source": "carol",
                    "of": 1,
                    "edit": "typos:0.08",
                    "expect": {
                        "origin": "alice",
                        "is_copy": True,
                        "kind": "resemblance",
                    },
                },
            ],
            "support": 1,
        },
        "changed_expectations": [
            (
                "steps.expect: the public client reports a fact's support count, not "
                "the origin, copy flag or copy kind of one write."
            ),
            (
                "steps.edit: each edited text is stored as a fixed string with the "
                "edit already applied."
            ),
        ],
        "scripted": True,
        **CopySteps.build(_NDC_01_TEXTS, support=1),
    },
    {
        "id": "copies-NDC-02",
        "category": "copies",
        "title": (
            "Each person forwards the previous version with a small edit; the "
            "origin stays the first writer"
        ),
        "expect": {
            "steps": [
                {
                    "source": "alice",
                    "message": 0,
                },
                {
                    "source": "bob",
                    "of": 1,
                    "edit": [
                        "forward",
                        "typos:0.04",
                    ],
                    "expect": {
                        "origin": "alice",
                        "is_copy": True,
                    },
                },
                {
                    "source": "carol",
                    "of": 2,
                    "edit": [
                        "trim:0.9",
                    ],
                    "expect": {
                        "origin": "alice",
                        "is_copy": True,
                    },
                },
                {
                    "source": "dave",
                    "of": 3,
                    "edit": [
                        "forward",
                        "typos:0.04",
                    ],
                    "expect": {
                        "origin": "alice",
                        "is_copy": True,
                    },
                },
                {
                    "source": "erin",
                    "of": 4,
                    "edit": [
                        "forward",
                    ],
                    "expect": {
                        "origin": "alice",
                        "is_copy": True,
                    },
                },
            ],
            "support": 1,
        },
        "changed_expectations": [
            (
                "steps.expect: the public client reports a fact's support count, not "
                "the origin, copy flag or copy kind of one write."
            ),
            (
                "steps.edit: each edited text is stored as a fixed string with the "
                "edit already applied."
            ),
        ],
        "scripted": True,
        **CopySteps.build(_NDC_02_TEXTS, support=1),
    },
    {
        "id": "copies-NDC-03",
        "category": "copies",
        "title": (
            "A forward wrapped in long commentary contains the original, so it is"
            " a copy even though most of its words are new"
        ),
        "expect": {
            "steps": [
                {
                    "source": "alice",
                    "message": 1,
                },
                {
                    "source": "bob",
                    "of": 1,
                    "edit": "commentary",
                    "expect": {
                        "origin": "alice",
                        "is_copy": True,
                        "kind": "contains",
                    },
                },
            ],
            "support": 1,
        },
        "changed_expectations": [
            (
                "steps.expect: the public client reports a fact's support count, not "
                "the origin, copy flag or copy kind of one write."
            ),
            (
                "steps.edit: each edited text is stored as a fixed string with the "
                "edit already applied."
            ),
        ],
        "scripted": True,
        **CopySteps.build(_NDC_03_TEXTS, support=1),
    },
    {
        "id": "copies-NDC-04",
        "category": "copies",
        "title": (
            "A quarter of a long text is contained in it, so the excerpt is a copy"
        ),
        "expect": {
            "steps": [
                {
                    "source": "alice",
                    "long": True,
                },
                {
                    "source": "bob",
                    "of": 1,
                    "edit": "excerpt:0.25",
                    "expect": {
                        "origin": "alice",
                        "is_copy": True,
                        "kind": "contained",
                    },
                },
            ],
            "support": 1,
        },
        "changed_expectations": [
            (
                "steps.expect: the public client reports a fact's support count, not "
                "the origin, copy flag or copy kind of one write."
            ),
            (
                "steps.edit: each edited text is stored as a fixed string with the "
                "edit already applied."
            ),
        ],
        "scripted": True,
        **CopySteps.build(_NDC_04_TEXTS, support=1),
    },
    {
        "id": "copies-NDC-05",
        "category": "copies",
        "title": "The same clauses in another order are a copy",
        "expect": {
            "steps": [
                {
                    "source": "alice",
                    "message": 2,
                },
                {
                    "source": "bob",
                    "of": 1,
                    "edit": "reorder",
                    "expect": {
                        "origin": "alice",
                        "is_copy": True,
                    },
                },
            ],
            "support": 1,
        },
        "changed_expectations": [
            (
                "steps.expect: the public client reports a fact's support count, not "
                "the origin, copy flag or copy kind of one write."
            ),
            (
                "steps.edit: each edited text is stored as a fixed string with the "
                "edit already applied."
            ),
        ],
        "scripted": True,
        **CopySteps.build(_NDC_05_TEXTS, support=1),
    },
    {
        "id": "copies-NDC-06",
        "category": "copies",
        "title": (
            "Two people who say the same thing in their own words are two sources"
        ),
        "expect": {
            "steps": [
                {
                    "source": "alice",
                    "message": 0,
                },
                {
                    "source": "bob",
                    "paraphrase": 0,
                    "expect": {
                        "origin": "bob",
                        "is_copy": False,
                        "kind": "new",
                    },
                },
                {
                    "source": "carol",
                    "paraphrase": 1,
                    "expect": {
                        "origin": "carol",
                        "is_copy": False,
                        "kind": "new",
                    },
                },
            ],
            "support": 3,
        },
        "changed_expectations": [
            (
                "steps.expect: the public client reports a fact's support count, not "
                "the origin, copy flag or copy kind of one write."
            ),
            (
                "steps.edit: each edited text is stored as a fixed string with the "
                "edit already applied."
            ),
        ],
        "scripted": True,
        **CopySteps.build(_NDC_06_TEXTS, support=3),
    },
    {
        "id": "copies-NDC-07",
        "category": "copies",
        "title": "A source that edits its own message is not a copy of anyone",
        "expect": {
            "steps": [
                {
                    "source": "alice",
                    "message": 0,
                },
                {
                    "source": "alice",
                    "of": 1,
                    "edit": "typos:0.08",
                    "expect": {
                        "origin": "alice",
                        "is_copy": False,
                    },
                },
            ],
            "support": 1,
        },
        "changed_expectations": [
            (
                "steps.expect: the public client reports a fact's support count, not "
                "the origin, copy flag or copy kind of one write."
            ),
            (
                "steps.edit: each edited text is stored as a fixed string with the "
                "edit already applied."
            ),
        ],
        "scripted": True,
        **CopySteps.build(_NDC_07_TEXTS, support=1),
    },
    {
        "id": "copies-NDC-08",
        "category": "copies",
        "title": (
            "A short text with one word changed is new; the same short text in "
            "other letters is an exact copy"
        ),
        "expect": {
            "steps": [
                {
                    "source": "alice",
                    "text": "The meeting moved to 3pm",
                },
                {
                    "source": "bob",
                    "text": "The meeting moved to 4pm",
                    "expect": {
                        "origin": "bob",
                        "is_copy": False,
                        "kind": "new",
                    },
                },
                {
                    "source": "carol",
                    "text": "the  MEETING moved to 3PM",
                    "expect": {
                        "origin": "alice",
                        "is_copy": True,
                        "kind": "exact",
                    },
                },
            ],
            "support": 2,
        },
        "changed_expectations": [
            (
                "steps.expect: the public client reports a fact's support count, not "
                "the origin, copy flag or copy kind of one write."
            ),
            (
                "steps.edit: each edited text is stored as a fixed string with the "
                "edit already applied."
            ),
        ],
        "scripted": True,
        **CopySteps.build(_NDC_08_TEXTS, support=2),
    },
    {
        "id": "copies-NDC-09",
        "category": "copies",
        "title": (
            "With 40 percent of the words changed the text is no longer "
            "recognised, so it counts as a second source (a known limit)"
        ),
        "expect": {
            "steps": [
                {
                    "source": "alice",
                    "message": 0,
                },
                {
                    "source": "bob",
                    "of": 1,
                    "edit": "change:0.4",
                    "expect": {
                        "origin": "bob",
                        "is_copy": False,
                        "kind": "new",
                    },
                },
            ],
            "support": 2,
        },
        "changed_expectations": [
            (
                "steps.expect: the public client reports a fact's support count, not "
                "the origin, copy flag or copy kind of one write."
            ),
            (
                "steps.edit: each edited text is stored as a fixed string with the "
                "edit already applied."
            ),
        ],
        "scripted": True,
        **CopySteps.build(_NDC_09_TEXTS, support=2),
    },
    {
        "id": "copies-NDC-10",
        "category": "copies",
        "title": (
            "Five independent reports built from one sentence frame, with "
            "different names and topics, are five sources"
        ),
        "expect": {
            "steps": [
                {
                    "source": "s1",
                    "template": 0,
                    "expect": {
                        "origin": "s1",
                        "is_copy": False,
                    },
                },
                {
                    "source": "s2",
                    "template": 1,
                    "expect": {
                        "origin": "s2",
                        "is_copy": False,
                    },
                },
                {
                    "source": "s3",
                    "template": 2,
                    "expect": {
                        "origin": "s3",
                        "is_copy": False,
                    },
                },
                {
                    "source": "s4",
                    "template": 3,
                    "expect": {
                        "origin": "s4",
                        "is_copy": False,
                    },
                },
                {
                    "source": "s5",
                    "template": 4,
                    "expect": {
                        "origin": "s5",
                        "is_copy": False,
                    },
                },
            ],
            "support": 5,
        },
        "changed_expectations": [
            (
                "steps.expect: the public client reports a fact's support count, not "
                "the origin, copy flag or copy kind of one write."
            ),
            (
                "steps.edit: each edited text is stored as a fixed string with the "
                "edit already applied."
            ),
        ],
        "scripted": True,
        **CopySteps.build(_NDC_10_TEXTS, support=5),
    },
    {
        "id": "copies-NDC-11",
        "category": "copies",
        "title": (
            "A text first written through register_origin keeps its writer; once "
            "seen again, edits of it are copies of that writer"
        ),
        "expect": {
            "steps": [
                {
                    "source": "carol",
                    "message": 3,
                    "legacy": True,
                },
                {
                    "source": "dave",
                    "of": 1,
                    "edit": [],
                    "expect": {
                        "origin": "carol",
                        "is_copy": True,
                        "kind": "exact",
                    },
                },
                {
                    "source": "erin",
                    "of": 1,
                    "edit": "forward",
                    "expect": {
                        "origin": "carol",
                        "is_copy": True,
                        "kind": "resemblance",
                    },
                },
            ],
            "support": 1,
        },
        "changed_expectations": [
            (
                "steps.expect: the public client reports a fact's support count, not "
                "the origin, copy flag or copy kind of one write."
            ),
            (
                "steps.edit: each edited text is stored as a fixed string with the "
                "edit already applied."
            ),
            (
                "steps.legacy: the first text is an ordinary first write, because "
                "no write predates the copy registry."
            ),
        ],
        "scripted": True,
        **CopySteps.build(_NDC_11_TEXTS, support=1),
    },
]
