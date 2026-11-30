# Exact replay — session excerpts

## User

我能给这个repo提什么issue或pr做贡献吗

## Assistant

我在主分支的离线回放工具里找到一个更适合首个 PR 的候选：同一个请求出现两份不同输出时，读取顺序可能改变实验结论。我正在用两条记录验证。

## CLI reproduction on main

```text
files a b exit 0 1 recorded steps (0 skipped)
chain 1.000, oracle 1.000 tokens per step
  best-first tree,   1 nodes: tau 1.000
files b a exit 0 1 recorded steps (0 skipped)
chain 2.000, oracle 2.000 tokens per step
  best-first tree,   1 nodes: tau 2.000
```

## Regression test on main

```text
E           Failed: DID NOT RAISE ValueError
FAILED tests/skills/test_optimize_speculative_decoding.py::test_exact_replay_refuses_conflicting_committed_tokens_for_one_request
1 failed, 55 deselected in 0.25s
```

## Test output after the change

```text
........................................................                 [100%]
56 passed in 1.79s

order a b rejected
order b a rejected
```
