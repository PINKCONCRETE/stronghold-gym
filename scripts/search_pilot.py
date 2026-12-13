"""Paired one-wave tactical search pilot. Run from the Gym root."""

import argparse
import base64
import hashlib
import json
import random
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, variance
from typing import Any

import numpy as np
import torch

from ash_core import tactical_schema as tac
from ash_core.shard_metadata import CONTENT_IDS, TACTICAL_ENCODING
from ash_rl.tactical_model import load_tactical_policy

TASKS = ("facing", "position", "equip")
SEARCH_WORLDS = (31001, 31002, 31003, 31004)
TEST_WORLDS = range(71001, 71017)


class Worker:
    def __init__(self) -> None:
        self.process = subprocess.Popen(
            ["node", str(Path(__file__).with_name("search_field.mjs"))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        try:
            metadata = self._request(dict(metadata=True))
            if metadata.get("content") != CONTENT_IDS["act3autochess@V3_1_1"] or (
                metadata.get("version") != "act3autochess@V3_1_1"
            ):
                raise ValueError(f"Unexpected search worker rules: {metadata}")
        except BaseException:
            self.close()
            raise

    def query(self, task: str, sample: int, **kw: Any) -> dict[str, Any]:
        return self._request(dict(task=task, sample=sample, **kw))

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.process.stdin and self.process.stdout
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()
        row = json.loads(self.process.stdout.readline())
        if not isinstance(row, dict):
            raise TypeError("Expected a JSON object from field worker")
        if "error" in row:
            raise RuntimeError(row["error"])
        return row

    def close(self) -> None:
        assert self.process.stdin
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise RuntimeError("Field worker failed")


def search(
    worker: Worker, task: str, budget: int, board: dict[str, Any] | None = None
) -> dict[str, Any]:
    # The caller supplies a public fixture or formation. Sample IDs are independent of it.
    started = time.perf_counter()
    if not 1 <= budget <= len(SEARCH_WORLDS):
        raise ValueError("Unsupported future sample budget")
    public = {"board": board} if board is not None else {}
    worlds = SEARCH_WORLDS[:budget]
    actions = worker.query(task, worlds[0], legalOnly=True, **public)["actions"]
    rows = []
    for action in actions:
        outcomes = [worker.query(task, s, action=action, **public) for s in worlds]
        rows.append(
            dict(
                action=action,
                samples=outcomes,
                mean_lp_loss=mean(r["lp_loss"] for r in outcomes),
                mean_leaks=mean(r["leaks"] for r in outcomes),
                mean_kills=mean(r["kills"] for r in outcomes),
                lp_variance=variance(r["lp_loss"] for r in outcomes) if budget > 1 else None,
            )
        )
    best = min(rows, key=lambda r: (r["mean_lp_loss"], r["mean_leaks"], -r["mean_kills"]))
    return dict(
        action=best["action"],
        candidates=rows,
        calls=len(actions) * budget,
        seconds=time.perf_counter() - started,
        seeds=worlds,
    )


@torch.inference_mode()
def policy_choice(model: Any, frame: str, choices: list[list[int]]) -> list[int]:
    raw = np.frombuffer(base64.b64decode(frame), dtype=np.uint8).copy()
    assert raw.shape == (tac.TACTICAL_BIN_BYTES,)
    fields = tac.unpack_tactical_binary_batch(raw[None], torch.device("cpu"))
    # Score complete legal tuples under the original conditional logits. This
    # measures the policy restricted to the puzzle's one tactical decision.
    scores = []
    for start in range(0, len(choices), 16):
        chunk = torch.tensor(choices[start : start + 16])
        batch = {key: value.expand(len(chunk), *value.shape[1:]) for key, value in fields.items()}
        scores.extend(model(batch, actions=chunk)[1].tolist())
    return choices[int(np.argmax(scores))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cpu")
    model = load_tactical_policy(args.checkpoint, device).eval()
    version = "act3autochess@V3_1_1"
    report: dict[str, Any] = dict(
        version=version,
        content=CONTENT_IDS[version],
        encoding=TACTICAL_ENCODING,
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        parameters=model.param_count(),
        test_seeds=list(TEST_WORLDS),
        random_seed=8021,
        training_allowed=False,
        tasks={},
    )
    worker = Worker()
    try:
        for task in TASKS:
            rng = random.Random(8021)
            teachers = {f"search_{n}": search(worker, task, n) for n in (1, 4)}
            cases: list[dict[str, Any]] = []
            for seed in TEST_WORLDS:
                desc = worker.query(task, seed)
                legal = desc["actions"]
                assert legal == [r["action"] for r in teachers["search_4"]["candidates"]]
                actions = {k: v["action"] for k, v in teachers.items()}
                actions.update(
                    bot=desc["bot"],
                    random=rng.choice(legal),
                    ppo=policy_choice(model, desc["observation"], legal),
                )
                if "incumbent" in desc:
                    actions["incumbent"] = desc["incumbent"]
                evaluated = {
                    a: worker.query(task, seed, action=a)
                    for a in dict.fromkeys(tuple(action) for action in actions.values())
                }
                cases.append(
                    dict(
                        seed=seed,
                        observation_sha256=hashlib.sha256(
                            base64.b64decode(desc["observation"])
                        ).hexdigest(),
                        actions=actions,
                        outcomes={k: evaluated[tuple(a)] for k, a in actions.items()},
                    )
                )
            scores: dict[str, list[int]] = defaultdict(list)
            for row in cases:
                for k, res in row["outcomes"].items():
                    scores[k].append(res["lp_loss"])
            report["tasks"][task] = dict(
                teachers=teachers, cases=cases, mean_lp_loss={k: mean(v) for k, v in scores.items()}
            )
            print(task, report["tasks"][task]["mean_lp_loss"], flush=True)
    finally:
        worker.close()
    args.out.write_text(
        json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
