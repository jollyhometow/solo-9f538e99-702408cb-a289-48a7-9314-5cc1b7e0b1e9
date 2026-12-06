"""场景四：结果分片被截断（含截在中文 UTF-8 字符中间）时的恢复路径。

覆盖：
- 子进程退出后，即使分片末尾有半条记录，轮次也必须结算为可查询的状态；
- status / report 正常返回，并指出留下半条记录的分片；
- 已定案的通过 / 失败结果继续可查，续跑只补跑无定案结果的用例；
- 原分片保留、字节不变，供排查；
- 已换行却无法解析成有效用例结果的记录：报告指出分片，续跑 409 拒绝；
- 用原数据卷重启（同一目录新建 Runner）后仍按同一套规则处理。
"""
from __future__ import annotations

import io
import json
import time
from typing import Any

from fastapi.testclient import TestClient

from app import config
from app.main import app, runner as app_runner
from app.runner import ProcessHandle, Runner
from app.store import RoundStore

OK_ONE = "tests/test_a_passing.py::test_ok_one"
OK_TWO = "tests/test_a_passing.py::test_ok_two"
SKIP = "tests/test_e_misc.py::test_skipped_case"


def _poll(client: TestClient, rid: str, predicate, timeout: float = 90.0) -> dict:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        last = client.get(f"/api/rounds/{rid}/status").json()
        if predicate(last):
            return last
        time.sleep(0.2)
    raise AssertionError(f"等待条件超时，最后状态：{last}")


def _result_line(node_id: str, outcome: str, seq: int = 1) -> bytes:
    item = {
        "node_id": node_id,
        "outcome": outcome,
        "failure_phase": "call" if outcome == "failed" else None,
        "duration_seconds": 0.4,
        "process_seq": seq,
        "longrepr": "",
    }
    return json.dumps(item, ensure_ascii=False).encode("utf-8")


def _truncated_mid_chinese_bytes() -> bytes:
    """构造一条截在中文 UTF-8 字符中间、且没有换行收尾的半条记录。"""
    item = {
        "node_id": "tests/test_c_teardown_wait.py::test_waits_during_teardown",
        "outcome": "failed",
        "failure_phase": "teardown",
        "duration_seconds": 1.2,
        "process_seq": 1,
        "longrepr": "模拟清理阶段失败：资源释放出错，这里还有更长的中文说明",
    }
    raw = json.dumps(item, ensure_ascii=False).encode("utf-8")
    # 回退到最后一个多字节字符的中间位置，确保出现半个汉字被截断
    cut = len(raw) - 1
    while cut > 0 and (raw[cut] & 0xC0) == 0x80:
        cut -= 1
    cut += 1  # 落在该字符的首字节之后，形成不完整的 UTF-8 序列
    return raw[:cut]


def _make_round(
    store: RoundStore,
    rid: str,
    *,
    node_ids: list[str],
    shard_bytes: bytes,
    state: str = "running",
    seq: int = 1,
) -> None:
    store.create_round(rid)
    store.save_collection(rid, node_ids)
    meta = store.load_round(rid)
    meta["state"] = state
    meta["total"] = len(node_ids)
    meta["process_count"] = seq
    meta["last_process"] = {"seq": seq, "kind": "start", "pid": 424242}
    store.save_round(rid, meta)
    store.shard_file(rid, seq).write_bytes(shard_bytes)


def _fake_exited_handle(rid: str, node_ids: list[str], seq: int = 1) -> ProcessHandle:
    class _FakeProc:
        pid = 424242

        def wait(self, timeout: float | None = None) -> int:
            return 0

    return ProcessHandle(rid, seq, _FakeProc(), node_ids, "start")


def test_watch_settles_round_when_shard_ends_with_truncated_record() -> None:
    store = RoundStore(config.DATA_DIR)
    rid = "round-partial-settle"
    shard_bytes = (
        _result_line(OK_ONE, "passed")
        + b"\n"
        + _result_line(OK_TWO, "failed")
        + b"\n"
        + _truncated_mid_chinese_bytes()  # 末尾半条，且截在汉字中间
    )
    _make_round(store, rid, node_ids=[OK_ONE, OK_TWO, SKIP], shard_bytes=shard_bytes)

    # 模拟子进程已经退出：watchdog 必须结算，绝不能停在 running
    fresh = Runner(store)
    handle = _fake_exited_handle(rid, [OK_ONE, OK_TWO, SKIP])
    fresh._watch(handle, io.StringIO())  # 直接驱动回收路径

    meta = store.load_round(rid)
    assert meta["state"] == "aborted"
    assert meta["last_process"]["exit_code"] == 0
    scan = store.scan_shards(rid)
    assert set(scan["results"]) == {OK_ONE, OK_TWO}  # 半条记录未定案
    assert [p["shard"] for p in scan["partial_records"]] == ["results-1.jsonl"]

    with TestClient(app) as client:
        status = client.get(f"/api/rounds/{rid}/status")
        assert status.status_code == 200
        snap = status.json()
        assert snap["state"] == "aborted"
        assert snap["finalized"] == 2
        assert snap["pending_node_ids"] == [SKIP]
        assert snap["shard_anomalies"]["partial_shards"] == ["results-1.jsonl"]
        assert snap["shard_anomalies"]["invalid_shards"] == []
        assert snap["shard_anomalies"]["resume_blocked"] is False

        report = client.get(f"/api/rounds/{rid}/report")
        assert report.status_code == 200
        body = report.json()
        assert body["partial_shards"] == ["results-1.jsonl"]
        assert body["summary"]["passed"] == 1
        assert body["summary"]["failed"] == 1
        assert body["summary"]["pending"] == 1
        assert {r["node_id"] for r in body["passed"]} == {OK_ONE}
        assert {r["node_id"] for r in body["failed"]} == {OK_TWO}


def test_complete_json_without_newline_is_not_finalized() -> None:
    """内容完整但没有换行收尾的记录仍算半条：不定案、不参与报告。"""
    store = RoundStore(config.DATA_DIR)
    rid = "round-no-newline"
    _make_round(
        store,
        rid,
        node_ids=[OK_ONE, OK_TWO],
        shard_bytes=_result_line(OK_ONE, "passed")
        + b"\n"
        + _result_line(OK_TWO, "passed"),  # 缺结尾换行
    )
    scan = store.scan_shards(rid)
    assert set(scan["results"]) == {OK_ONE}
    assert [p["shard"] for p in scan["partial_records"]] == ["results-1.jsonl"]

    with TestClient(app) as client:
        body = client.get(f"/api/rounds/{rid}/report").json()
        assert body["summary"]["passed"] == 1
        assert body["summary"]["pending"] == 1
        assert body["pending_node_ids"] == [OK_TWO]
        assert body["partial_shards"] == ["results-1.jsonl"]


def test_completed_round_still_settles_with_trailing_partial() -> None:
    """全部用例已定案、但分片末尾还有半条记录时，轮次应结算为 completed。"""
    store = RoundStore(config.DATA_DIR)
    rid = "round-partial-completed"
    _make_round(
        store,
        rid,
        node_ids=[OK_ONE],
        shard_bytes=_result_line(OK_ONE, "passed")
        + b"\n"
        + _truncated_mid_chinese_bytes(),
    )
    fresh = Runner(store)
    fresh._watch(_fake_exited_handle(rid, [OK_ONE]), io.StringIO())
    meta = store.load_round(rid)
    assert meta["state"] == "completed"

    with TestClient(app) as client:
        report = client.get(f"/api/rounds/{rid}/report").json()
        assert report["summary"]["pending"] == 0
        assert report["partial_shards"] == ["results-1.jsonl"]


def test_resume_after_partial_record_runs_only_pending_and_keeps_shard() -> None:
    store = RoundStore(config.DATA_DIR)
    rid = "round-partial-resume"
    original = (
        _result_line(OK_ONE, "passed")
        + b"\n"
        + _truncated_mid_chinese_bytes()
    )
    _make_round(store, rid, node_ids=[OK_ONE, OK_TWO], shard_bytes=original)

    # 与“用原数据卷重启”等价：全新的 Runner 使用同一份目录恢复
    fresh = Runner(store)
    fresh.recover_on_startup()
    assert store.load_round(rid)["state"] == "aborted"

    with TestClient(app) as client:
        resumed = client.post(f"/api/rounds/{rid}/resume")
        assert resumed.status_code == 200, resumed.text
        body = resumed.json()
        assert body["state"] == "running"
        assert body["process_count"] == 2
        # 原轮次只补跑未定案的用例；已定案的通过结果不重跑
        assert body["rerun_node_ids"] == [OK_TWO]

        final = _poll(client, rid, lambda s: s["state"] == "completed")
        assert final["pending_count"] == 0
        assert final["process_count"] == 2
        assert final["counts"]["passed"] >= 2

        report = client.get(f"/api/rounds/{rid}/report").json()
        seq_by_node = {r["node_id"]: r["process_seq"] for r in final["results"]}
        assert seq_by_node[OK_ONE] == 1          # 原定案结果保留
        assert seq_by_node[OK_TWO] == 2          # 补跑项
        assert report["rerun_node_ids"] == [OK_TWO]
        assert report["cumulative_process_count"] == 2

        # 原分片被保留，供排查，且字节未被改写
        shard_path = config.DATA_DIR / "rounds" / rid / "results-1.jsonl"
        assert shard_path.read_bytes() == original
        # 报告仍指出留下半条记录的分片
        assert report["partial_shards"] == ["results-1.jsonl"]
        # 新增的补跑分片
        assert (config.DATA_DIR / "rounds" / rid / "results-2.jsonl").exists()


def test_invalid_newline_terminated_record_blocks_resume() -> None:
    store = RoundStore(config.DATA_DIR)
    rid = "round-invalid-line"
    bad_line = b'{"node_id": "' + OK_TWO.encode() + b'", "outcome": "pa' + b"\n"
    _make_round(
        store,
        rid,
        node_ids=[OK_ONE, OK_TWO],
        shard_bytes=_result_line(OK_ONE, "passed") + b"\n" + bad_line,
    )

    with TestClient(app) as client:
        status = client.get(f"/api/rounds/{rid}/status")
        assert status.status_code == 200
        snap = status.json()
        assert snap["shard_anomalies"]["invalid_shards"] == ["results-1.jsonl"]
        assert snap["shard_anomalies"]["resume_blocked"] is True
        # 已定案的有效结果仍可查询
        assert [r["node_id"] for r in snap["results"]] == [OK_ONE]

        report = client.get(f"/api/rounds/{rid}/report").json()
        assert report["invalid_shards"] == ["results-1.jsonl"]
        assert report["partial_shards"] == []
        assert report["resume_blocked"] is True
        assert report["summary"]["passed"] == 1

        before = store.load_round(rid)["process_count"]
        resp = client.post(f"/api/rounds/{rid}/resume")
        assert resp.status_code == 409
        assert "results-1.jsonl" in resp.json()["detail"]
        # 拒绝续跑：没有启动新进程，状态仍可查
        assert store.load_round(rid)["process_count"] == before
        assert client.get(f"/api/rounds/{rid}/status").json()["state"] != "running"

        # 原分片保留，字节未变
        shard_path = config.DATA_DIR / "rounds" / rid / "results-1.jsonl"
        assert shard_path.read_bytes().endswith(bad_line)
