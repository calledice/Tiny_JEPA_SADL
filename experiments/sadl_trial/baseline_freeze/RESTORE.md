# 接入基线冻结说明（2026-12-28，未提交）

本目录冻结了 `feature/sadl` 工作区在 SADL 试用条件审计与最小对照之前的未提交状态。

- `git_head`：`612b2afa28bc1e05c95ec078f7a4f30fb5fad303`
- `tracked.patch`：相对 `git_head` 的已跟踪文本文件 diff（README、tiny_jepa/*.py）
- `workspace_snapshot.tar.gz`：全部 95 个非 `__pycache__` 的已跟踪/未跟踪文件原始副本（含实验产物）
- `manifest.json`：每个文件的 sha256、字节数、git status 快照
- `git_status.txt`：冻结时的 `git status --short`

恢复方式：
1. 在 `git_head` 状态上执行 `git apply tracked.patch`；
2. 解压 `workspace_snapshot.tar.gz` 覆盖工作区；
3. 用 `manifest.json` 中的 sha256 逐文件复核。

关键历史产物冻结校验：
- `experiments/sadl_compare/results.json` sha256 = `342d6273d925f158e62d4b6cc4dfa786f00629c16bb27559535fcc043c34096d`
- `experiments/latent_planning/results.json` sha256 = `915c4b7d7abb5998fc7351bc8462f2067a4f7bafd21535b71409ac1eb74774e1`

本轮后续改动均放在新目录 `experiments/sadl_trial/` 下，不覆盖上述历史结果。
