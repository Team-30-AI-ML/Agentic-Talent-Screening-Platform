from agentic_talent_screener.workflow import requirements
from agentic_talent_screener.workflow.storage import Store
from agentic_talent_screener.workflow.worker import available_task_count, claim


def test_available_task_count_is_advisory_and_drops_after_claim(tmp_path):
    store = Store(tmp_path / "workflow.sqlite3")
    store.initialize()
    with store.transaction(write=True) as db:
        db.execute("INSERT INTO actors VALUES ('test', 'local', 'test', NULL)")
        requirements.create_job(db, "test", b"Python developer", "text/plain")

    assert available_task_count(store) == 1
    assert claim(store) is not None
    assert available_task_count(store) == 0
