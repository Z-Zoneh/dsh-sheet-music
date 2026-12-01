# Changelog / 更新日志

Notable changes to `dsh-sheet-music`. Versions follow the `package.json` version at each release.

本插件的版本变更记录。版本号与各次发布时 `package.json` 中的 `version` 一致。

## 1.1.0 — 2026-12-01

**Form analysis and music appreciation / 曲式分析与音乐鉴赏**

Two new reports are written next to the chord chart and numbered notation:

新增两份报告，与和弦谱、简谱一起输出：

- `<title>.form.txt` — **曲式分析**: section table, roman-numeral harmonic skeleton (with inversions), cadences, recurring progressions, melodic motifs, dynamics curve.
- `<title>.appreciation.txt` — **音乐鉴赏**: structure guide, harmonic colour, melodic traits, listening tips — every claim tagged 「测量」(measurement) or 「推断」(inference), closing with what the report cannot see.

Algorithm note / 算法说明 — segmentation uses a **Foote checkerboard-kernel novelty curve** whose significant peaks become section boundaries. This replaced a cohesion-maximising dynamic program: that objective cannot split material which shares chords, because the whole-track chroma average flattens the difference. On the ABA fixture the A section's genuine boundary was worth a total gain of `+0.069` against a per-cut cost of `0.9` — a 13× gap, so no penalty value ever returned the right answer. The kernel compares whole `L`-bar windows across a boundary instead of two instants, and ranks the true boundary 1st–2nd across every fixture.

切分改用**棋盘核（checkerboard kernel）新颖度曲线**的显著峰作为段落边界。原先的「段内凝聚度最大」动态规划被弃用：当相邻段落共用和弦时，全曲色度平均会把这个差异抹平，目标函数在结构上切不动。在 ABA 夹具上，A 段真实边界的总增益只有 `+0.069`，而每切一刀的代价是 `0.9`，相差 13 倍，任何惩罚系数都给不出正确答案。

Other changes / 其他:

- Section labels are **material-based**, so a repeated letter means a genuine return of the same musical material rather than an arbitrary cluster id — `A B A` is a real rounded ternary, `A B C B` ternary with return, `A B A B` verse-chorus.
  段落标签按**材料**判定，同一字母严格代表同一材料再现。
- New `maxSections` parameter (default `12`) bounds the number of form sections. 新增 `maxSections` 参数。
- `OUTPUT_SCHEMA`, `render()`, README, `docs/DETAIL.md` and both locale files updated. Schema、渲染、README、docs 与两个 locale 均已更新。
- If form analysis fails, the engine falls back to the previous section detection and the rest of the transcription still succeeds. 曲式分析失败时回退旧的段落检测，不影响其余转谱结果。
- Fixed: the engine emitted `formAnalysis` while the schema declared `form`, so the form summary line never rendered. 修复：引擎写 `formAnalysis` 而 schema 声明 `form`，导致曲式摘要行从未渲染。

Verified on four fixtures with known ground truth — single section (8 bars), `A B A`, `A B A C`, and a same-loop/varying-dynamics case — plus a 281 s real track, all end to end through the host tool.

在四个**已知真实曲式**的夹具（单段、`A B A`、`A B A C`、同 loop 靠力度区分）与一首 281 秒真实歌曲上端到端验证通过。

## 1.0.3 — 2026-11-29

- A link's chart is kept in the session instead of a throwaway download directory; a link's `outdir` now defaults to the caller's directory.
  链接的转谱结果保留在会话目录内，不再落进临时下载目录；链接来源的 `outdir` 默认取调用方目录。

## 1.0.2 — 2026-11-29

- A relative `outdir` is anchored to the session, and the output folder defaults to sitting beside the audio file.
  相对 `outdir` 以会话目录为基准；输出目录默认与音频文件同放在一起。

## 1.0.1 — 2026-11-29

- Fixed first-run install: package-index probe, PyAV (`av`) handling, stale venv detection, and the call timeout.
  修复首次运行安装：包索引探测、PyAV (`av`) 处理、失效 venv 检测、调用超时。
- Docs: PyAV documented as **required** (not optional), index probe described.
  文档：明确 PyAV 为**必需**依赖（非可选），说明索引探测机制。

## 1.0.0 — 2026-11-28

- First release: audio or video link → chord chart (和弦进行), numbered notation (简谱) and MIDI.
  首个版本：音频或视频链接 → 和弦谱、简谱与 MIDI。
- Package index is chosen by **measured speed** rather than assumed reachable — on some networks `pypi.org` needed ~117 s for one wheel where a mirror took 2 s.
  包索引按**实测速度**选择，而非假定 PyPI 可达。
