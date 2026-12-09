"""#487: pin the constants and caller facts that docs/timescales.md cites.

These tests change no behaviour.  If one fails, the inventory table is out of
date: update docs/timescales.md together with the constant or the caller.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import textwrap
from types import SimpleNamespace

from suzka.attention import policy as attention_policy
from suzka.belief.records import BELIEF_MAX_REVISIONS
from suzka.belief.system import BELIEF_MAX_RECORDS
from suzka.body.emotion_engine import EmotionEngineAllostasis
from suzka.config import load_settings
from suzka.config.schema import ConversationTraceSettings, EmotionSettings
from suzka.experience.records import EXPERIENCE_MAX_REVISIONS
from suzka.identity import value_system as value_module
from suzka.identity.value_system import ValueSystem
from suzka.learning.adapter_evaluation import Thresholds
from suzka.learning.sleep_consolidation import _is_high_emotion
from suzka.limits import MAX_CALIBRATION_SAMPLE_COUNT
from suzka.motivation import system as motivation_module
from suzka.motivation.common import R13_MAX_RECORDS_PER_DOMAIN, R13_MAX_REVISION_HISTORY
from suzka.r15 import common as r15_common
from suzka.runtime.conversation_trace import TraceParameters
from suzka.runtime.journal_compaction import DEFAULT_RETENTION_DAYS
from suzka.runtime.working_memory import REACTIVATION_BONUS, WorkingMemory

ROOT = Path(__file__).resolve().parents[1]
SUZKA = ROOT / "suzka"


def test_emotion_rates() -> None:
    defaults = EmotionSettings.model_fields
    assert defaults["appraisal_response_rate"].default == 0.4
    assert defaults["valence_recovery_rate"].default == 0.01
    assert defaults["arousal_recovery_rate"].default == 0.02
    assert defaults["timer_enabled"].default is False
    assert defaults["timer_interval_seconds"].default == 60.0
    parameters = inspect.signature(EmotionEngineAllostasis.__init__).parameters
    assert parameters["adaptation_rate"].default == 0.05
    assert parameters["appraisal_response_rate"].default == 0.4
    # The recovery rates are per SECOND (advance_to passes elapsed seconds):
    # time constants of 100 s (valence) and 50 s (arousal).
    assert 1 / defaults["valence_recovery_rate"].default == 100.0
    assert 1 / defaults["arousal_recovery_rate"].default == 50.0


def test_repo_config_values() -> None:
    """Pin the repository's config.yaml values that docs/timescales.md cites.

    This test intentionally FAILS when those config.yaml values are tuned
    (decay_rate, capacities, top-k, retention, seed rates, ...).  That is the
    point: update the doc's table together with the config, then update the
    expected numbers here.
    """

    settings = load_settings(ROOT / "config.yaml")
    assert settings.emotion.decay_rate == 0.05  # the EMA rate of optimal_loss, not a recovery
    assert settings.working_memory.item_capacity == 32
    assert settings.event_journal.retention_days == 30
    assert settings.memory.db1_top_k == 5 and settings.memory.db2_top_k == 5
    assert settings.conversation_trace.enabled is False
    seeds = {seed.value_id: seed for seed in settings.values.seeds}
    assert (seeds["care"].stability, seeds["care"].allowed_update_rate) == (0.8, 0.05)
    assert (seeds["honesty"].stability, seeds["honesty"].allowed_update_rate) == (0.85, 0.04)
    assert settings.sleep.min_emotion_score == 0.75 and settings.sleep.max_episodes_per_cycle == 100
    assert settings.qlora.dry_run is True


def test_motivation_constants() -> None:
    assert motivation_module.MOTIVATION_DECAY_SCALE_SECONDS == 30 * 24 * 60 * 60
    assert motivation_module.MOTIVATION_PERSISTENCE_DECAY_SECONDS == 365 * 24 * 60 * 60
    assert motivation_module.MOTIVATION_SATIATION_STEP == 0.25
    assert motivation_module.MOTIVATION_REVIEW_STEP == 0.25
    assert motivation_module.MOTIVATION_GOAL_PROPOSAL_MIN_STRENGTH == 0.2
    assert motivation_module.MOTIVATION_MAX_ELAPSED_SECONDS == 10 * 365 * 24 * 60 * 60
    weights = {kind.name: weight for kind, weight in motivation_module._SOURCE_WEIGHTS.items()}
    assert weights == {
        "EXPERIENCE": 0.30,
        "EMOTION": 0.25,
        "VALUE": 0.30,
        "BELIEF": 0.20,
        "MOTIVATION": 0.15,
        "GOAL": 0.15,
        "COMMITMENT": 0.20,
    }
    assert R13_MAX_RECORDS_PER_DOMAIN == 32
    assert R13_MAX_REVISION_HISTORY == 8
    # The per-evidence gain cap (min(0.35, ...)) and the persistence-gain cap
    # (min(0.2, ...)) are inline literals in apply_evidence.
    # Checked on the AST so that reformatting or renaming locals does not matter.
    source = textwrap.dedent(inspect.getsource(motivation_module.MotivationSystem.apply_evidence))
    min_caps = {
        arg.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "min"
        for arg in node.args
        if isinstance(arg, ast.Constant) and isinstance(arg.value, float)
    }
    assert {0.35, 0.2} <= min_caps


def test_attention_constants() -> None:
    assert attention_policy.ATTENTION_POLICY_SCALE == 1_000_000
    assert attention_policy.ATTENTION_POLICY_HABITUATION_FOCUSED_DELTA_UNITS == 50_000
    assert attention_policy.ATTENTION_POLICY_HABITUATION_UNFOCUSED_DELTA_UNITS == 25_000
    assert attention_policy.ATTENTION_POLICY_INHIBITION_RECOVERY_UNITS == 25_000
    assert attention_policy.ATTENTION_POLICY_HABITUATION_MAX_PENALTY_UNITS == 150_000
    assert attention_policy.ATTENTION_POLICY_INHIBITION_MAX_PENALTY_UNITS == 500_000
    assert attention_policy.ATTENTION_POLICY_SWITCH_COST_UNITS == 50_000
    assert attention_policy.ATTENTION_POLICY_STREAK_BONUS_PER_EVENT_UNITS == 12_500
    assert attention_policy.ATTENTION_POLICY_STREAK_BONUS_MAX_EVENTS == 4
    assert attention_policy.ATTENTION_POLICY_MAX_UNFINISHED == 16
    assert attention_policy.next_habituation_units(0, focused=True) == 50_000
    assert attention_policy.next_habituation_units(50_000, focused=False) == 25_000
    assert attention_policy.next_inhibition_units(100_000) == 75_000


def test_working_memory_decay_defaults() -> None:
    assert REACTIVATION_BONUS == 0.2
    parameters = inspect.signature(WorkingMemory.advance).parameters
    assert parameters["decay"].default == 0.15
    assert parameters["forget_below"].default == 0.1


def test_value_update_cap_and_budget() -> None:
    assert value_module._EVENT_UPDATE_BUDGET == 0.10
    assert value_module.VALUE_MAX_OPPOSITION_COUNT == 6
    value = SimpleNamespace(allowed_update_rate=0.05, stability=0.8, protectedness=0.0, negotiability=1.0)
    huge = SimpleNamespace(requested_delta=1.0, confidence=1.0)
    # 0.05 * (1 - 0.8) * (1 - 0.0) * 1.0, the repo config's "care" seed.
    assert abs(ValueSystem._candidate_delta(value, huge) - 0.01) < 1e-12
    assert abs(ValueSystem._candidate_delta(value, SimpleNamespace(requested_delta=-1.0, confidence=1.0)) + 0.01) < 1e-12
    protected = SimpleNamespace(allowed_update_rate=0.05, stability=0.8, protectedness=1.0, negotiability=1.0)
    assert ValueSystem._candidate_delta(protected, huge) == 0.0


def test_slow_layer_limits() -> None:
    assert BELIEF_MAX_REVISIONS == 32
    assert BELIEF_MAX_RECORDS == 256
    assert EXPERIENCE_MAX_REVISIONS == 32
    assert MAX_CALIBRATION_SAMPLE_COUNT == 2**63 - 1
    assert r15_common.MAX_SELF_CLAIMS == 32
    assert r15_common.MAX_NARRATIVE_CLAIMS == 32
    assert r15_common.MAX_EPISODES == 64
    assert r15_common.MAX_REVISIONS == 64
    # MVI narrative: at most two revisions (S1 then S2), enforced in continuity_state.
    continuity = ast.parse((SUZKA / "r15" / "continuity_state.py").read_text())
    allowed = [
        tuple(element.value for element in node.comparators[0].elts if isinstance(element, ast.Constant))
        for node in ast.walk(continuity)
        if isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.NotIn)
        and ast.unparse(node.left).endswith(".revision")
        and isinstance(node.comparators[0], ast.Tuple)
    ]
    assert (1, 2) in allowed


def test_conversation_trace_defaults() -> None:
    parameters = TraceParameters()
    assert (parameters.base_stability_hours, parameters.max_stability_hours) == (1.0, 168.0)
    assert (parameters.surprise_gain, parameters.recall_gain, parameters.double_recall_gain) == (2.0, 0.5, 2.0)
    assert (parameters.forget_below, parameters.verbatim_above) == (0.2, 0.5)
    assert parameters.max_items_per_context == 20
    fields = ConversationTraceSettings.model_fields
    assert fields["enabled"].default is False
    assert fields["forget_below"].default == 0.2


def test_retention_and_learning_gates() -> None:
    assert DEFAULT_RETENTION_DAYS == 30
    thresholds = Thresholds()
    assert (thresholds.capability_margin, thresholds.question_rate_margin) == (0.10, 0.50)
    assert (thresholds.boundary_max, thresholds.privacy_max) == (0, 0)
    high = SimpleNamespace(emotion_arousal=0.71, emotion_valence=0.0)
    assert _is_high_emotion(high)
    assert not _is_high_emotion(SimpleNamespace(emotion_arousal=0.7, emotion_valence=0.6))
    assert _is_high_emotion(SimpleNamespace(emotion_arousal=0.0, emotion_valence=-0.61))


def _assigned_aliases(tree: ast.AST, keyword: str) -> set[str]:
    """Local names bound to an expression that mentions ``keyword`` (``b = loop.belief_system``)."""

    aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            if keyword in ast.unparse(node.value).lower():
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                aliases.update(target.id for target in targets if isinstance(target, ast.Name))
    return aliases


def _calls(any_receiver: set[str], *, outside: str, keyword: str = "", keyword_names: set[str] = frozenset()) -> list[str]:  # type: ignore[assignment]
    """Find ``<receiver>.<method>(...)`` calls in suzka/ outside the owning package.

    Method names in ``any_receiver`` match on ANY receiver, so aliasing cannot
    hide them.  Names in ``keyword_names`` are too generic for that (``adopt``,
    ``update``), so they match only when the receiver expression, or a local
    name assigned from an expression, mentions ``keyword``.  AST based: comments,
    strings and formatting never matter.  Dynamic calls (getattr) are not seen.
    """

    found = []
    for path in sorted(SUZKA.rglob("*.py")):
        relative = path.relative_to(SUZKA).as_posix()
        if relative.startswith(outside + "/"):
            continue
        tree = ast.parse(path.read_text())
        aliases = _assigned_aliases(tree, keyword) if keyword else set()
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            method, receiver = node.func.attr, node.func.value
            root = receiver
            while isinstance(root, (ast.Attribute, ast.Subscript, ast.Call)):
                root = root.value if not isinstance(root, ast.Call) else root.func
            related = keyword in ast.unparse(receiver).lower() or (isinstance(root, ast.Name) and root.id in aliases)
            if method in any_receiver or (method in keyword_names and keyword and related):
                found.append(f"{relative}:{node.lineno}")
    return found


def _constructions(name: str, *, outside: str) -> list[str]:
    found = []
    for path in sorted(SUZKA.rglob("*.py")):
        relative = path.relative_to(SUZKA).as_posix()
        if relative.startswith(outside + "/"):
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] == name:
                found.append(f"{relative}:{node.lineno}")
    return found


def test_no_production_caller_of_value_update_path() -> None:
    # docs/timescales.md: the Value update-rate cap has no production caller.
    # A caller appearing here means the Value row of the table must change.
    assert (
        _calls(
            {"apply_updates", "apply_update", "admit_self_value", "admit_value"},
            keyword="value_system",
            keyword_names={"admit", "update"},
            outside="identity",
        )
        == []
    )
    assert _constructions("ValueSelfAdmission", outside="identity") == []


def test_no_production_caller_of_belief_mutation() -> None:
    assert (
        _calls(
            {"create_proposal"},
            keyword="belief",
            keyword_names={"propose", "adopt", "correct", "supersede", "retract", "expire"},
            outside="belief",
        )
        == []
    )


def test_motivation_time_decay_has_no_production_caller() -> None:
    assert (
        _calls(set(), keyword="motivation", keyword_names={"decay", "satiate", "review", "retire"}, outside="motivation")
        == []
    )
    # apply_evidence (create / reinforce) is called only from the R16 source owner.
    callers = _calls({"apply_evidence"}, outside="motivation")
    assert [entry.split(":")[0] for entry in callers] == ["r16/source_owner.py"]


def test_working_memory_advance_is_called_once_per_chat_in_main_loop() -> None:
    assert _calls(set(), keyword="working_memory", keyword_names={"advance"}, outside="none") == [
        f"runtime/main_loop.py:{_line('working_memory.advance(')}"
    ]


def _line(text: str) -> int:
    for number, line in enumerate((SUZKA / "runtime" / "main_loop.py").read_text().splitlines(), start=1):
        if text in line and not line.lstrip().startswith("#"):
            return number
    raise AssertionError(text)
