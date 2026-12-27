# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Boundary replays for DSv4.1's cross-step state, with negative controls.

One query position, its prefix and its target token stay fixed; only the place where the
rollout cut the sequence into steps moves. Each replay is compared bit for bit with the actor's
recompute (one packed prefill, next to another request) at that query:

- the Engram table indices, and the top-k ids and their FP32 scores at every index source;
- the candidate blocks layer 20 publishes;
- every layer's output streams, the final hidden state and the target's FP32 log-prob.

``--history H`` is the number of causal positions the query sees, itself included, so the query
is at position ``H - 1`` and layer 20 (ratio 1) has ``H`` entries:

- 127 / 128 / 129: the 128-token window is not full, exactly full, and has dropped a position;
- 16383 / 16384 / 16385: up to 2048 candidate blocks of 8, then one more than can be kept.

Negative controls (``--controls``) break the state on purpose and must change the query:

- ``window_short``: the window starts one position late (its twin ``window_exact`` must not
  change anything);
- ``bounded_replay``: every layer restarts at the query's own window start, so the rows before
  the query have truncated windows;
- ``engram_drop``: the n-gram look-back does not cross the last step boundary.

    # toy checkpoint, one GPU
    PYTHONPATH=. python scripts/check_dsv41_boundary_replay.py --controls
    # the release, routed experts over 4 GPUs
    PYTHONPATH=. torchrun --nproc-per-node 4 scripts/check_dsv41_boundary_replay.py \\
        --ckpt DIR --engram-tables mmap --history 127,128,129 --controls --out e1a.json

This drives ``Dsv41Model`` directly: the kernels are the ones the vLLM plugin runs, the scheduler
and vLLM's cache layout are not covered. Exit code 0 when every replay is bitwise equal and every
control differs.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import pathlib
import time
from unittest import mock

import torch

OFFSETS = "0,1,2,3,64,126,127"


def bits(x: torch.Tensor) -> torch.Tensor:
    ints = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    return x.contiguous().view(ints[x.element_size()])


@contextlib.contextmanager
def probe(row: int, out: dict):
    """Records what the step computes for its token ``row`` into ``out``."""
    from rl_engine.models.deepseek_v41 import attention as att
    from rl_engine.models.deepseek_v41 import engram, model

    now = {}
    index, topk, blocks = (
        att.Dsv41Attention._index,
        att.stable_topk_per_row_cuda,
        att.select_candidate_blocks,
    )
    layer, hasher = model.Dsv41DecoderLayer.forward_batch, engram.NgramHasher.__call__

    def _index(self, *a, **k):
        now["layer"] = self.c.layer_id
        return index(self, *a, **k)

    def _topk(scores, *a, **k):
        ids = topk(scores, *a, **k)
        picked = ids[row].long()
        s = scores[row][picked.clamp(min=0)]
        out[f"topk_ids/{now['layer']}"] = ids[row].cpu()
        out[f"topk_scores/{now['layer']}"] = torch.where(picked >= 0, s, 0.0).cpu()
        return ids

    def _blocks(*a, **k):
        got = blocks(*a, **k)
        out["candidate_blocks"] = got[row].cpu()
        return got

    def _layer(self, *a, **k):
        streams, pre = layer(self, *a, **k)
        out[f"layer/{self.index}"] = streams[row].cpu()
        return streams, pre

    def _hash(self, window):
        ids = hasher(self, window)
        out["engram_ids"] = ids[row].cpu()
        return ids

    with (
        mock.patch.object(att.Dsv41Attention, "_index", _index),
        mock.patch.object(att, "stable_topk_per_row_cuda", _topk),
        mock.patch.object(att, "select_candidate_blocks", _blocks),
        mock.patch.object(model.Dsv41DecoderLayer, "forward_batch", _layer),
        mock.patch.object(engram.NgramHasher, "__call__", _hash),
    ):
        yield


@contextlib.contextmanager
def window_from(start: int | None):
    """Window lists that never reach below position ``start`` (a replay that began there)."""
    from rl_engine.kernels.ops.cuda.attention import dsv4_attention as core

    if start is None:
        yield
        return

    def build(layout, req, token_pos, gather_starts, window, ratio, top_k, topk=None, **kw):
        pos, req = token_pos.long(), req.long()
        slab = req * layout.rows
        ids, topk_len = core.canonical_ids(pos, ratio, top_k, topk, kw.get("compressed"))
        n = torch.minimum(torch.clamp(pos + 1, max=window), pos - start + 1)
        first = slab + layout.compressed_rows + pos - n + 1 - gather_starts.long()[req]
        return core._index_lists(ids + slab[:, None], topk_len, first, n, ids.shape[1], window)

    with mock.patch.object(core, "build_indices", build):
        yield


def step(
    model, seqs, caches, parts, *, row=None, prefill_path=False, start=None, lookback_from=0
) -> dict:
    """One model step on ``parts`` (``(lo, hi)`` per request); the probe of token ``row``."""
    from rl_engine.models.deepseek_v41.attention import Dsv41Batch
    from rl_engine.models.deepseek_v41.engram import ngram_windows

    cfg, dev = model.config, model.embed.device
    batch = Dsv41Batch.from_lens(
        [hi for _, hi in parts], [hi - lo for lo, hi in parts], cfg.sliding_window, device=dev
    )
    if prefill_path:
        batch.decode = False
    windows = None
    if model.hasher is not None:
        pos = [torch.arange(lo, hi, device=dev) for lo, hi in parts]
        windows = ngram_windows(list(seqs), pos, cfg.engram_max_ngram_size)
        back = torch.cat(pos)[:, None] - torch.arange(windows.shape[1], device=dev)[None]
        windows = torch.where(back >= lookback_from, windows, -1)
    ids = torch.cat([s[lo:hi] for s, (lo, hi) in zip(seqs, parts)])
    out: dict = {}
    with window_from(start), probe(row, out) if row is not None else contextlib.nullcontext():
        hidden = model.forward_batch(ids, batch, caches, engram_windows=windows)
    if row is not None:
        out["hidden"] = hidden[row].cpu()
        out["_hidden_row"] = hidden[row : row + 1]
    return out


def finish(model, out: dict, target: torch.Tensor) -> dict:
    row = out.pop("_hidden_row")
    if model.head is not None:
        out["logprob"] = model.selected_logprob(row, target.view(1))[0].cpu()
    return out


def cuts(prefix: int, chunk: int) -> list[tuple[int, int]]:
    """``[0, prefix)`` in prefill chunks of at most ``chunk`` tokens."""
    return [(lo, min(lo + chunk, prefix)) for lo in range(0, prefix, chunk)]


def compare(want: dict, got: dict) -> dict:
    """Differing elements per recorded quantity, and the first layer whose output differs."""
    assert want.keys() == got.keys(), sorted(want.keys() ^ got.keys())
    n = {k: int((bits(want[k]) != bits(got[k])).sum()) for k in want}
    bad = sorted(int(k.split("/")[1]) for k, v in n.items() if k.startswith("layer/") and v)

    def total(prefix):
        return sum(v for k, v in n.items() if k.startswith(prefix))

    return {
        "engram_ids": total("engram_ids"),
        "topk_ids": total("topk_ids/"),
        "topk_scores": total("topk_scores/"),
        "candidate_blocks": total("candidate_blocks"),
        "layers": len(bad),
        "first_layer": bad[0] if bad else None,
        "hidden": n["hidden"],
        "logprob": total("logprob"),
        "differs": sum(n.values()),
    }


class Study:
    def __init__(self, model, seq: torch.Tensor, other: torch.Tensor, chunk: int, max_len: int):
        self.model, self.seq, self.other = model, seq, other
        self.chunk, self.max_len, self.seed = chunk, max_len, 100

    def caches(self, requests: int = 1):
        self.seed += 97  # other physical blocks in every replay
        return self.model.new_caches(requests, self.max_len, seed=self.seed)

    def actor(self, h: int) -> dict:
        """The packed prefill of another request and the query's sequence."""
        n = len(self.other)
        out = step(
            self.model, [self.other, self.seq], self.caches(2), [(0, n), (0, h)], row=n + h - 1
        )
        return finish(self.model, out, self.seq[h])

    def rollout(self, h: int, parts: list[tuple[int, int]], again=(), **last) -> dict:
        """The steps ``parts`` of the query's sequence; ``last`` changes only the final one."""
        caches = self.caches()
        *head, tail = [*parts, *again]
        for p in head:
            step(self.model, [self.seq], caches, [p])
        out = step(self.model, [self.seq], caches, [tail], row=tail[1] - tail[0] - 1, **last)
        return finish(self.model, out, self.seq[h])

    def replays(self, h: int, offsets: list[int], tail: int) -> tuple[int | None, dict]:
        """The candidate blocks the query kept, and each replay's comparison."""
        want, got = self.actor(h), {}
        blocks = want.get("candidate_blocks")
        kept = None if blocks is None else len(set(blocks[blocks >= 0].tolist()))
        for k in offsets:
            b = h - 1 - k  # the last step starts k positions before the query
            if b > 0:
                parts = [*cuts(b, self.chunk), (b, h)]
                got[f"last step {b}..{h - 1}"] = compare(want, self.rollout(h, parts))
        if 0 < tail < h:
            b = h - tail
            parts = [*cuts(b, self.chunk), *((p, p + 1) for p in range(b, h))]
            got[f"{tail} decode steps"] = compare(want, self.rollout(h, parts))
        return kept, got

    def controls(self, h: int) -> dict[str, dict]:
        q, w = h - 1, self.model.config.sliding_window
        want, before = self.actor(h), cuts(h - 1, self.chunk)
        s = q - w + 1  # the window's first position
        one = [*before, (q, h)]
        out = {}
        if s >= 0:
            exact = self.rollout(h, one, prefill_path=True, start=s)
            short = self.rollout(h, one, prefill_path=True, start=s + 1)
            out["window_exact"] = compare(want, exact)
            out["window_short"] = compare(want, short)
        if s > 0:
            again = self.rollout(h, before, again=[(s, h)], start=s)
            out["bounded_replay"] = compare(want, again)
        if self.model.hasher is not None:
            b = q - 1
            parts = [*cuts(b, self.chunk), (b, h)]
            out["engram_drop"] = compare(want, self.rollout(h, parts, lookback_from=b))
        return out


def load(args, ep_group, max_len: int):
    from rl_engine.models.deepseek_v41 import Dsv41Config, toy_config
    from rl_engine.models.deepseek_v41.engram import build_compressed_token_map
    from rl_engine.models.deepseek_v41.loader import load_model, random_checkpoint

    if args.ckpt:
        cfg = Dsv41Config.from_pretrained(args.ckpt)
        src = args.ckpt
        token_map, _ = build_compressed_token_map(str(pathlib.Path(args.ckpt) / "tokenizer.json"))
        tables = args.engram_tables
    else:
        cfg = Dsv41Config.from_dict({**toy_config(vocab_size=2048), "moe_intermediate_size": 256})
        src = random_checkpoint(cfg, seed=args.seed)
        token_map, tables = list(range(cfg.vocab_size)), None
    model = load_model(
        src,
        cfg,
        max_model_len=max_len,
        num_layers=args.layers,
        token_map=token_map,
        engram_table_device=tables,
        ep_group=ep_group,
    )
    if args.lora_rank:
        from rl_engine.models.deepseek_v4.model import attach_lora

        torch.manual_seed(args.seed)  # the same adapters on every rank
        attach_lora(model, rank=args.lora_rank, alpha=2.0 * args.lora_rank, zero_b=False)
    return model


def token_ids(args, vocab: int, n: int) -> torch.Tensor:
    """``n`` ids: the start of ``--text-file`` (repeated if short), or seeded random ids."""
    if args.text_file:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(pathlib.Path(args.ckpt) / "tokenizer.json"))
        ids = torch.tensor(tok.encode(pathlib.Path(args.text_file).read_text()).ids)
        return ids.repeat(-(-n // len(ids)))[:n].cuda()
    g = torch.Generator().manual_seed(args.seed + 1)
    return torch.randint(vocab, (n,), generator=g).cuda()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", help="checkpoint directory (default: a random toy checkpoint)")
    ap.add_argument("--layers", type=int, default=None, help="keep only the first layers")
    ap.add_argument("--history", default="127,128,129", help="causal positions of the query")
    ap.add_argument("--offsets", default=OFFSETS, help="last step's start, before the query")
    ap.add_argument("--decode-tail", type=int, default=8, help="also decode the last N one by one")
    ap.add_argument("--controls", action="store_true", help="run the negative controls")
    ap.add_argument("--control-history", type=int, default=300)
    ap.add_argument("--chunk", type=int, default=4096, help="prefill chunk before the last step")
    ap.add_argument("--other-len", type=int, default=200, help="the actor batch's other request")
    ap.add_argument("--lora-rank", type=int, default=16, help="0 = no adapters")
    ap.add_argument("--engram-tables", default="cpu", help="device of the Engram tables")
    ap.add_argument("--text-file", help="tokenize this text instead of random ids (needs --ckpt)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="write the JSON report here")
    args = ap.parse_args()
    if args.text_file and not args.ckpt:
        ap.error("--text-file needs the tokenizer of --ckpt")

    ep_group, rank = None, 0
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        import torch.distributed as dist

        rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
        ep_group = dist.group.WORLD
    say = print if rank == 0 else (lambda *a, **k: None)

    histories = [int(v) for v in args.history.split(",") if v]
    longest = max([*histories, args.control_history if args.controls else 0, args.other_len])
    max_len = -(-(longest + 1) // 1024) * 1024
    t0 = time.time()
    model = load(args, ep_group, max_len)
    cfg = model.config
    say(f"loaded {len(model.layers)} layers in {time.time() - t0:.0f} s", flush=True)
    seq = token_ids(args, cfg.vocab_size, longest + 1)
    g = torch.Generator().manual_seed(args.seed + 2)
    other = torch.randint(cfg.vocab_size, (args.other_len,), generator=g).cuda()
    study = Study(model, seq, other, args.chunk, max_len)

    def show(name, r):
        first = "-" if r["first_layer"] is None else r["first_layer"]
        say(
            f"  {name:28s} engram {r['engram_ids']:3d}  top-k ids {r['topk_ids']:5d}  scores "
            f"{r['topk_scores']:5d}  blocks {r['candidate_blocks']:5d}  layers {r['layers']:2d} "
            f"(first {first})  hidden {r['hidden']:5d}  logprob {r['logprob']}",
            flush=True,
        )

    report: dict = {"histories": {}, "controls": {}}
    ok, offsets = True, [int(v) for v in args.offsets.split(",")]
    for h in histories:
        blocks = -(-h // cfg.candidate_block_size)
        t0 = time.time()
        kept, rows = study.replays(h, offsets, args.decode_tail)
        same = all(r["differs"] == 0 for r in rows.values())
        ok &= same and bool(rows)
        report["histories"][h] = {
            "query": h - 1,
            "candidate_blocks_available": blocks,
            "candidate_blocks_kept": kept,
            "replays": rows,
            "passed": same,
        }
        say(
            f"history {h}: {len(rows)} replays, candidate blocks {kept} of {blocks}, "
            f"{'PASS' if same else 'FAIL'} ({time.time() - t0:.0f} s)"
        )
        for name, r in rows.items():
            show(name, r)
    if args.controls:
        rows = study.controls(args.control_history)
        want = {name: name != "window_exact" for name in rows}
        good = {name: (r["differs"] > 0) == want[name] for name, r in rows.items()}
        ok &= all(good.values()) and len(rows) == 4
        report["controls"] = {"history": args.control_history, "runs": rows, "as_expected": good}
        say(f"controls at history {args.control_history}: {'PASS' if all(good.values()) else good}")
        for name, r in rows.items():
            show(name, r)
    report["passed"] = bool(ok)
    report["config"] = {
        **vars(args),
        "num_layers": len(model.layers),
        "max_len": max_len,
        "ep": 1 if ep_group is None else torch.distributed.get_world_size(),
        "device": torch.cuda.get_device_name(),
        "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
    }
    say("BOUNDARY REPLAY", "PASS" if ok else "FAIL", f"(peak {report['config']['peak_gib']} GiB)")
    if args.out and rank == 0:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
