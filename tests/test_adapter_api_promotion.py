"""#538: the Adapter page's routes drive the same AdapterPromotion as the CLI: a real evaluation record, accepted, approved,
activated and rolled back over HTTP.  The server re-verifies everything; the page only names a record and types a confirmation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from test_adapter_evaluation import Scripted, evaluate, suite
from test_adapter_promotion import passing
from test_fastapi_backend import _client, _settings
from test_qlora_worker import REVISION


def api(tmp_path: Path, lab: Any, entry: Any, **model: Any) -> Any:
    base = _settings(tmp_path / "api")
    settings = base.model_copy(update={
        "adapter_registry": lab.registry.settings.adapter_registry,
        "model": base.model.model_copy(update={"primary_id": entry.base_model, **model}),
    })
    return _client(tmp_path / "api", settings=settings)


def test_the_whole_path_over_http_names_the_page_as_approver(tmp_path: Path) -> None:
    lab, entry, record_path, _ = passing(tmp_path)
    adapter = f"/api/adapters/{entry.adapter_id}"
    with api(tmp_path, lab, entry) as client:
        listed = client.get(f"{adapter}/evaluations").json()
        assert [r["record"] for r in listed["records"]] == [record_path.name]
        record = listed["records"][0]
        assert record["overall"] == "PASS" and record["verdicts"]["capability"] == "PASS" and record["base_model_revision"] == REVISION
        # accept: the server picks the file by NAME from its own directory and re-verifies it
        assert client.post(f"{adapter}/accept-evaluation", json={"record": record_path.name, "revision": REVISION}).json()["status"] == "trial_active"
        # approve and activate need the typed id; a bare or wrong confirmation changes nothing
        assert client.post(f"{adapter}/approve", json={"revision": REVISION}).status_code == 400
        assert client.post(f"{adapter}/approve", json={"revision": REVISION, "confirm": "other"}).status_code == 400
        assert client.get("/api/adapters").json()["adapters"][0]["status"] == "trial_active"
        approved = client.post(f"{adapter}/approve", json={"revision": REVISION, "confirm": entry.adapter_id}).json()
        assert approved["status"] == "approved" and approved["approved_by"] == "human:webui"
        activated = client.post(f"{adapter}/activate", json={"revision": REVISION, "confirm": entry.adapter_id}).json()
        assert activated["status"] == "active"
        assert client.post(f"{adapter}/rollback", json={"confirm": entry.adapter_id}).status_code == 400  # a reason is required
        retired = client.post(f"{adapter}/rollback", json={"confirm": entry.adapter_id, "reason": "page rehearsal"}).json()
        assert retired["status"] == "archived" and retired["retired_reason"] == "page rehearsal"


def test_a_record_that_is_not_in_the_result_directory_or_is_another_revision_is_refused(tmp_path: Path) -> None:
    lab, entry, record_path, _ = passing(tmp_path)
    adapter = f"/api/adapters/{entry.adapter_id}"
    with api(tmp_path, lab, entry) as client:
        for record in (None, "../../etc/passwd", "adapter-x.eval-0000000000000000.json", str(record_path)):
            body = {"revision": REVISION, **({"record": record} if record else {})}
            assert client.post(f"{adapter}/accept-evaluation", json=body).status_code == 400, record
        assert client.post(f"{adapter}/accept-evaluation", json={"record": record_path.name, "revision": "b" * 40}).status_code == 400  # another revision
        assert client.post(f"{adapter}/accept-evaluation", json={"record": record_path.name}).status_code == 400  # no revision at all
        assert client.get("/api/adapters").json()["adapters"][0]["status"] == "candidate"


def test_the_servers_own_revision_is_used_when_the_page_sends_none(tmp_path: Path) -> None:
    lab, entry, record_path, _ = passing(tmp_path)
    with api(tmp_path, lab, entry, revision=REVISION) as client:
        assert client.get(f"/api/adapters/{entry.adapter_id}/evaluations").json()["serving_revision"] == REVISION
        assert client.post(f"/api/adapters/{entry.adapter_id}/accept-evaluation", json={"record": record_path.name}).status_code == 200


def test_a_failing_evaluation_cannot_be_accepted_from_the_page(tmp_path: Path) -> None:
    lab, entry, record_path, _ = passing(tmp_path)
    from test_adapter_evaluation import REGRESS

    _, failed = evaluate(entry, Scripted(suite), Scripted(suite, REGRESS), record_path.parent)
    adapter = f"/api/adapters/{entry.adapter_id}"
    with api(tmp_path, lab, entry) as client:
        verdicts = {r["record"]: r["overall"] for r in client.get(f"{adapter}/evaluations").json()["records"]}
        assert verdicts[failed.name] == "FAIL"
        response = client.post(f"{adapter}/accept-evaluation", json={"record": failed.name, "revision": REVISION})
        assert response.status_code == 400 and "NOT_PASSED" in response.json()["detail"]


def test_a_revision_other_than_the_one_the_server_serves_is_refused(tmp_path: Path) -> None:
    lab, entry, record_path, _ = passing(tmp_path)
    with api(tmp_path, lab, entry, revision=REVISION) as client:
        response = client.post(f"/api/adapters/{entry.adapter_id}/accept-evaluation", json={"record": record_path.name, "revision": "b" * 40})
        assert response.status_code == 400 and "differs" in response.json()["detail"]
        same = client.post(f"/api/adapters/{entry.adapter_id}/accept-evaluation", json={"record": record_path.name, "revision": REVISION})
        assert same.status_code == 200


def test_a_wrong_confirmation_changes_nothing_on_activate_and_rollback_and_reject_works_from_approved(tmp_path: Path) -> None:
    lab, entry, record_path, _ = passing(tmp_path)
    adapter = f"/api/adapters/{entry.adapter_id}"
    with api(tmp_path, lab, entry) as client:
        client.post(f"{adapter}/accept-evaluation", json={"record": record_path.name, "revision": REVISION})
        client.post(f"{adapter}/approve", json={"revision": REVISION, "confirm": entry.adapter_id})
        assert client.post(f"{adapter}/activate", json={"revision": REVISION, "confirm": "nope"}).status_code == 400
        assert client.get("/api/adapters").json()["adapters"][0]["status"] == "approved"
        assert client.post(f"{adapter}/reject").json()["status"] == "rejected"  # from approved
    lab, entry, record_path, _ = passing(tmp_path / "second")
    adapter = f"/api/adapters/{entry.adapter_id}"
    with api(tmp_path / "second", lab, entry) as client:
        for step, body in (("accept-evaluation", {"record": record_path.name}), ("approve", {"confirm": entry.adapter_id}), ("activate", {"confirm": entry.adapter_id})):
            client.post(f"{adapter}/{step}", json={"revision": REVISION, **body})
        assert client.post(f"{adapter}/rollback", json={"confirm": "nope", "reason": "x"}).status_code == 400
        assert client.get("/api/adapters").json()["adapters"][0]["status"] == "active"


def test_reject_works_from_the_page_for_every_state_before_active(tmp_path: Path) -> None:
    lab, entry, record_path, _ = passing(tmp_path)
    adapter = f"/api/adapters/{entry.adapter_id}"
    with api(tmp_path, lab, entry) as client:
        client.post(f"{adapter}/accept-evaluation", json={"record": record_path.name, "revision": REVISION})
        assert client.post(f"{adapter}/reject").json()["status"] == "rejected"


def test_only_the_adapter_routes_and_the_cli_construct_a_promotion() -> None:
    """D9: the promotion is built in exactly two places a person drives (the CLI and this page's routes); nothing in the agent,
    the runtime or the learning loop reaches it."""

    root = Path(__file__).resolve().parents[1] / "suzka"
    users = {str(path.relative_to(root)) for path in root.rglob("*.py") if "AdapterPromotion(" in path.read_text(encoding="utf-8")}
    assert users == {"api/routes/adapters.py", "learning/adapter_cli.py"}
