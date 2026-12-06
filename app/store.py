"""轮次状态的持久化层。

目录布局（每个轮次一个目录）::

    DATA_DIR/rounds/<round_id>/
        round.json              # 轮次元数据（原子写）
        all_node_ids.json       # 首轮 collect-only 得到的全部 node id
        events.log              # 追加事件（JSON Lines）
        results-<seq>.jsonl     # 第 seq 个 pytest 子进程实时写入的最终结果
        teardown_wait.flag      # 存在表示有用例正停在清理阶段（内容为 node id）
        teardown_release.flag   # API 端创建，放行正在清理阶段等待的用例

所有写操作都通过临时文件 + os.replace 原子落盘（事件/分片为追加写，
单进程内串行 append，跨进程各写各的分片，互不冲突）。

结果分片可能因子进程被强杀 / 容器中断而在任意字节处截断。读取时一律
按字节切分：只有**以换行结尾且能解析成有效用例结果**的行才定案；
末尾不带换行的半条记录保留在原分片，供排查，但不参与合并；已换行却
无法解析的行视为分片损坏，阻止该轮续跑。
"""
from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os_replace(tmp, path)


def os_replace(src: Path, dst: Path) -> None:
    import os

    os.replace(src, dst)


def _guess_partial_node_id(raw: bytes) -> str | None:
    """从半条（无换行）记录里尽力提取 node id；只用于报告排查。"""
    text = raw.decode("utf-8", "replace")
    match = re.search(r'"node_id"\s*:\s*"([^"]+)"', text)
    return match.group(1) if match else None


class RoundStore:
    """管理轮次目录与状态文件；进程内用一把锁串行化 API 侧的写操作。"""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or config.DATA_DIR
        self.rounds_dir = self.data_dir / "rounds"
        self.rounds_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._latest_file = self.data_dir / "latest_round"

    # ---------- 路径 ----------
    def round_dir(self, round_id: str) -> Path:
        return self.rounds_dir / round_id

    def round_file(self, round_id: str) -> Path:
        return self.round_dir(round_id) / config.ROUND_FILE

    def events_file(self, round_id: str) -> Path:
        return self.round_dir(round_id) / config.EVENTS_FILE

    def collection_file(self, round_id: str) -> Path:
        return self.round_dir(round_id) / config.COLLECTION_FILE

    def shard_file(self, round_id: str, seq: int) -> Path:
        return self.round_dir(round_id) / f"results-{seq}.jsonl"

    def shard_files(self, round_id: str) -> list[Path]:
        """按进程序号数值排序；后写的进程分片排在后面，覆盖语义才正确。"""
        shard_dir = self.round_dir(round_id)
        if not shard_dir.exists():
            return []
        shards = list(shard_dir.glob(config.RESULT_SHARD_GLOB))

        def seq_of(path: Path) -> int:
            try:
                return int(path.stem.split("-", 1)[1])
            except (IndexError, ValueError):
                return -1

        return sorted(shards, key=seq_of)

    def wait_flag(self, round_id: str) -> Path:
        return self.round_dir(round_id) / config.TEARDOWN_WAIT_FLAG

    def release_flag(self, round_id: str) -> Path:
        return self.round_dir(round_id) / config.TEARDOWN_RELEASE_FLAG

    # ---------- 轮次元数据 ----------
    def create_round(self, round_id: str) -> dict[str, Any]:
        with self._lock:
            rdir = self.round_dir(round_id)
            rdir.mkdir(parents=True, exist_ok=True)
            meta = {
                "round_id": round_id,
                "state": "created",
                "created_at": utc_now(),
                "updated_at": utc_now(),
                "total": 0,
                "process_count": 0,
                "last_process": None,
                "rerun_node_ids": [],
                "abort_requested": False,
            }
            atomic_write_json(self.round_file(round_id), meta)
            self._latest_file.write_text(round_id, encoding="utf-8")
            self.append_event(round_id, {"event": "round_created"})
            return meta

    def load_round(self, round_id: str) -> dict[str, Any]:
        return json.loads(self.round_file(round_id).read_text(encoding="utf-8"))

    def save_round(self, round_id: str, meta: dict[str, Any]) -> None:
        with self._lock:
            meta["updated_at"] = utc_now()
            atomic_write_json(self.round_file(round_id), meta)

    def latest_round_id(self) -> str | None:
        if not self._latest_file.exists():
            return None
        return self._latest_file.read_text(encoding="utf-8").strip() or None

    def list_rounds(self) -> list[str]:
        if not self.rounds_dir.exists():
            return []
        return sorted(p.name for p in self.rounds_dir.iterdir() if p.is_dir())

    # ---------- collect-only 结果 ----------
    def save_collection(self, round_id: str, node_ids: list[str]) -> None:
        with self._lock:
            atomic_write_json(
                self.collection_file(round_id), sorted(set(node_ids))
            )

    def load_collection(self, round_id: str) -> list[str]:
        path = self.collection_file(round_id)
        if not path.exists():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return []
        if not isinstance(data, list):
            return []
        return [n for n in data if isinstance(n, str)]

    # ---------- 事件 ----------
    def append_event(self, round_id: str, event: dict[str, Any]) -> None:
        event = {"ts": utc_now(), **event}
        with self._lock:
            with self.events_file(round_id).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")

    def read_events(self, round_id: str) -> list[dict[str, Any]]:
        """读取事件；子进程被强杀时也可能留下半条事件，跳过不可解析的行。"""
        path = self.events_file(round_id)
        if not path.exists():
            return []
        events: list[dict[str, Any]] = []
        for raw in path.read_bytes().split(b"\n"):
            if not raw.strip():
                continue
            try:
                item = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(item, dict):
                events.append(item)
        return events

    # ---------- 结果分片 ----------
    def append_result(self, round_id: str, seq: int, result: dict[str, Any]) -> None:
        """原子追加一条结果：整行（含换行）一次性写出并 fsync。

        单次 ``write`` 在常规文件上即使进程随后被 KILL 也不会只落半行；
        换行是“该记录已完整落盘”的提交标记。
        """
        import os

        line = json.dumps(result, ensure_ascii=False) + "\n"
        with self.shard_file(round_id, seq).open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())

    @staticmethod
    def _shard_lines(path: Path) -> tuple[list[tuple[int, bytes]], bytes, int]:
        """按字节读取分片，返回（[(行起始偏移, 完整换行行)], 末尾半条字节, 总字节数）。

        用二进制读取，避免 UTF-8 字符被截断时 ``read_text`` 整体解码失败；
        末尾没有换行的字节即“半条记录”，原样返回供调用方上报。
        """
        data = path.read_bytes()
        if not data:
            return [], b"", 0
        raw_lines = data.split(b"\n")
        # split 的最后一段是末尾“没有换行收尾”的部分；恰好以换行结尾时为空
        trailing = raw_lines.pop()
        complete: list[tuple[int, bytes]] = []
        offset = 0
        for raw in raw_lines:
            complete.append((offset, raw))
            offset += len(raw) + 1
        return complete, trailing, len(data)

    @staticmethod
    def _parse_result_line(raw: bytes, allowed_ids: set[str]) -> dict[str, Any] | None:
        """把一条完整行解析为结果；不是有效用例结果时返回 None。

        有效性要求：JSON 对象、node_id 非空且属于本轮收集到的用例、
        outcome ∈ {passed, failed, skipped}、failure_phase 合法、
        duration_seconds 为数值、process_seq 为整数。
        """
        try:
            item = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(item, dict):
            return None
        node_id = item.get("node_id")
        outcome = item.get("outcome")
        if not isinstance(node_id, str) or not node_id:
            return None
        if allowed_ids and node_id not in allowed_ids:
            return None
        if outcome not in {"passed", "failed", "skipped"}:
            return None
        if item.get("failure_phase") not in {None, "setup", "call", "teardown"}:
            return None
        duration = item.get("duration_seconds")
        if isinstance(duration, bool) or not isinstance(duration, (int, float)):
            return None
        seq = item.get("process_seq")
        if isinstance(seq, bool) or not isinstance(seq, int):
            return None
        return item

    def scan_shards(self, round_id: str) -> dict[str, Any]:
        """扫描全部结果分片，区分“已定案 / 半条 / 损坏行”。

        返回::

            {
              "results": {node_id: result},        # 仅已定案的有效结果
              "partial_records": [...],             # 末尾无换行的半条记录
              "invalid_records": [...],             # 已换行但无法解析的损坏行
            }

        ``partial_records`` / ``invalid_records`` 各含 shard、byte_offset、
        byte_length、node_id（若可判断）与原因，供报告与续跑拒绝使用。
        """
        results: dict[str, dict[str, Any]] = {}
        partials: list[dict[str, Any]] = []
        invalid: list[dict[str, Any]] = []
        # 收集清单为空（如轮次目录被外部篡改）时不强制 node id 归属
        allowed_ids = set(self.load_collection(round_id))
        shard_dir = self.round_dir(round_id)
        if not shard_dir.exists():
            return {
                "results": results,
                "partial_records": partials,
                "invalid_records": invalid,
            }

        for shard in self.shard_files(round_id):
            complete, trailing, total = self._shard_lines(shard)
            for offset, raw in complete:
                if not raw.strip():
                    continue
                item = self._parse_result_line(raw, allowed_ids)
                if item is None:
                    invalid.append(
                        {
                            "shard": shard.name,
                            "byte_offset": offset,
                            "byte_length": len(raw) + 1,
                            "preview": raw[:200].decode("utf-8", "replace"),
                            "reason": "已换行但无法解析为有效用例结果",
                        }
                    )
                else:
                    results[item["node_id"]] = item
            if trailing and trailing.strip():
                partials.append(
                    {
                        "shard": shard.name,
                        "byte_offset": total - len(trailing),
                        "byte_length": len(trailing),
                        "has_newline": False,
                        "node_id": _guess_partial_node_id(trailing),
                        "preview": trailing[:200].decode("utf-8", "replace"),
                        "reason": "记录未以换行收尾（被中断的半条记录）",
                    }
                )
        return {
            "results": results,
            "partial_records": partials,
            "invalid_records": invalid,
        }

    def merged_results(self, round_id: str) -> dict[str, dict[str, Any]]:
        """合并所有分片中**已定案**的结果，node id 相同时后写的进程覆盖旧值。

        末尾半条记录不参与合并；已换行但解析失败的行也不会静默跳过，
        而是在 ``scan_shards`` 中作为损坏记录上报并由续跑拒绝。
        """
        return self.scan_shards(round_id)["results"]

    def shard_anomalies(self, round_id: str) -> dict[str, Any]:
        """返回分片异常摘要，供 status / report / resume 使用。"""
        scan = self.scan_shards(round_id)
        partials = scan["partial_records"]
        invalid = scan["invalid_records"]
        return {
            "partial_records": partials,
            "invalid_records": invalid,
            "partial_shards": sorted({p["shard"] for p in partials}),
            "invalid_shards": sorted({i["shard"] for i in invalid}),
            "has_anomalies": bool(partials or invalid),
        }

    # ---------- 清理阶段等待标记 ----------
    def read_wait_flag(self, round_id: str) -> str | None:
        path = self.wait_flag(round_id)
        if not path.exists():
            return None
        return path.read_text(encoding="utf-8").strip() or None

    def clear_release_flag(self, round_id: str) -> None:
        path = self.release_flag(round_id)
        if path.exists():
            path.unlink()
