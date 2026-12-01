#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""曲式分析 + 音乐鉴赏 (form analysis & appreciation).

本模块**不重新解码音频**, 只消费扒谱引擎已经算出来的中间量:

  - `M`        逐拍色度 (12 x n_beats, 列已归一化)
  - `beats`    拍点(帧号, hop = HOP)
  - `chords`   逐拍和弦 (label / root / suffix / time)
  - `bars`     小节表 (bar / start / end / chords)
  - `notes`    主旋律音符
  - `y`/`harm` 波形与谐波分量, 只用于逐段能量与织体(谐波/打击)比例

它做三件事:

  1. **曲式**: 按小节聚合色度, 用 Foote 棋盘核新颖度找段落边界(取局部极大峰,
     按显著度 z 值门控), 再按段落色度相似度聚类贴标签 → A/B/A/C 这种带再现的
     曲式串. 之所以不用"段内凝聚度最大"的动态规划: 当相邻段落共用和弦时(流行曲
     极常见), 任何一段相对全曲的凝聚度增益都只有千分之几, 远小于切分代价, 结构
     上不可能切对; 棋盘核比较的是边界两侧各 L 小节的材料统计量, 实测在这种素材
     上能把真边界排到全曲第 1-2 名.
  2. **和声骨架**: 把逐拍和弦翻译成罗马数字(含转位数字低音)、功能标记(TS D),
     并识别终止式与反复出现的和弦套子.
  3. **鉴赏依据**: 动机(音程 n-gram 重复)、音域/级进跳进、逐段能量与织体曲线.

报告里刻意区分「测量」(引擎算出来的数)与「推断」(据此作的音乐性解读), 避免
把机器猜的东西说成乐理事实.
"""
from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict

import numpy as np

# 必须与 sheet_engine 一致: beats 是帧号, 帧 -> 样本要乘这个数.
HOP = 512

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# 置 1 时把切分决策打到 stderr (排查"整曲一段"之类的问题).
_DEBUG = False

# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def _norm(v, axis=None):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v, axis=axis, keepdims=(axis is not None))
    return v / np.maximum(n, 1e-9)


def _pc(name):
    """'F#' -> 6. 只接受扒谱引擎输出的升号音名."""
    name = str(name).strip()
    if name and name[0].islower():
        name = name[0].upper() + name[1:]
    try:
        return NOTE_NAMES.index(name)
    except ValueError:
        return None


def _split_label(label):
    """'E/G#' -> (root_pc=4, suffix='', bass_pc=8). 解析不了返回 (None, '', None)."""
    m = re.match(r"^([A-G]#?)(.*)$", str(label))
    if not m:
        return None, "", None
    root = _pc(m.group(1))
    rest = m.group(2)
    bass = None
    if "/" in rest:
        rest, b = rest.split("/", 1)
        bass = _pc(b)
    return root, rest, bass


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0


def _fmt_time(sec):
    if sec is None:
        return "-"
    sec = float(sec)
    m = int(sec // 60)
    return "%d:%04.1f" % (m, sec - m * 60)


def _bar_ranges(n_beats, beats_per_bar, downbeat):
    """与 sheet_engine.bar_table 完全一致的小节切分: 返回 [(起拍下标, 止拍下标)].

    downbeat > 0 表示开头有一段不足一小节的弱起, 它单独算一个小节.
    """
    out = []
    i = 0
    if downbeat and downbeat < n_beats:
        out.append((0, int(downbeat)))
        i = int(downbeat)
    while i < n_beats:
        out.append((i, min(i + beats_per_bar, n_beats)))
        i += beats_per_bar
    return out


# ---------------------------------------------------------------------------
# 和声: 罗马数字 / 功能 / 转位
# ---------------------------------------------------------------------------

# 相对主音的半音数 -> (级数, 变音记号). 显式列出比"就近取度数"可靠:
# 大调里 6 就是 #4 而不是 b5, 小调里 11 是导音 #7 而不是 b1.
_MAJOR_DEGREE = {0: (1, ""), 2: (2, ""), 4: (3, ""), 5: (4, ""), 7: (5, ""),
                 9: (6, ""), 11: (7, ""),
                 1: (2, "b"), 3: (3, "b"), 6: (4, "#"), 8: (6, "b"), 10: (7, "b")}
_MINOR_DEGREE = {0: (1, ""), 2: (2, ""), 3: (3, ""), 5: (4, ""), 7: (5, ""),
                 8: (6, ""), 10: (7, ""),
                 1: (2, "b"), 4: (3, "#"), 6: (4, "#"), 9: (6, "#"), 11: (7, "#")}

# 和弦音程 (与 sheet_engine.chord_templates 的 shapes 一致), 用于判断转位.
_CHORD_INTERVALS = {
    "": [0, 4, 7], "m": [0, 3, 7], "dim": [0, 3, 6], "aug": [0, 4, 8],
    "sus4": [0, 5, 7], "sus2": [0, 2, 7],
    "7": [0, 4, 7, 10], "maj7": [0, 4, 7, 11], "m7": [0, 3, 7, 10],
    "6": [0, 4, 7, 9], "m6": [0, 3, 7, 9], "m7b5": [0, 3, 6, 10],
    "add9": [0, 2, 4, 7],
}
_TRIAD_FIGURE = ["", "6", "6/4"]
_SEVENTH_FIGURE = ["7", "6/5", "4/3", "4/2"]
_SIXTH_FIGURE = ["6", "6/5", "4/3", "4/2"]


def _quality_of(suffix):
    s = str(suffix)
    if s in ("", "maj", "maj7", "6", "add9", "aug", "sus4", "sus2"):
        return "major"
    if s in ("m", "m7", "m6"):
        return "minor"
    if s in ("dim", "m7b5", "7"):
        # 属七按"大调性质 + 小七度"处理, 记谱大写
        return "major" if s == "7" else "dim"
    return "major"


_ROMAN_GLYPH = ["", "I", "II", "III", "IV", "V", "VI", "VII"]


def _roman_suffix(suffix, quality):
    s = str(suffix)
    if s == "dim":
        return "\u00b0"                      # °
    if s == "m7b5":
        return "\u00f8" + "7"                # ø7
    if s == "aug":
        return "+"
    if s == "m":
        return ""
    if s == "maj7":
        return "maj7"
    if s == "m7":
        return "7"
    if s in ("7", "sus4", "sus2", "add9"):
        return s
    # 六和弦不加后缀: 用数字低音表达更准, 加后缀会与 6 转位记号撞车.
    if s in ("6", "m6", "maj", ""):
        return ""
    return s


def _figure(suffix, bass_pc, root_pc):
    """转位数字低音: 三和弦 -> 6 / 6/4, 七和弦 -> 6/5 / 4/3 / 4/2.

    六和弦(suffix 6/m6)不标数字低音: 它与三和弦转位记号同形, 标了反而歧义.
    """
    s = str(suffix)
    if s in ("6", "m6"):
        return ""
    ivs = _CHORD_INTERVALS.get(s)
    if not ivs or bass_pc is None or root_pc is None:
        return ""
    rel = (bass_pc - root_pc) % 12
    if rel not in ivs:
        return ""
    idx = ivs.index(rel)
    if len(ivs) == 3:
        return _TRIAD_FIGURE[idx]
    return _SEVENTH_FIGURE[idx]


# 功能: 级数 -> T / S / D
_FUNCTION = {1: "T", 3: "T", 6: "T", 2: "S", 4: "S", 5: "D", 7: "D"}
_FUNCTION_CN = {"T": "主", "S": "下属", "D": "属"}


def roman_of(label, tonic_pc, mode):
    """和弦标签 -> 罗马数字分析 dict."""
    root, suffix, bass = _split_label(label)
    if root is None:
        return {"label": label, "roman": label, "degree": None, "accidental": "",
                "quality": "", "function": "-", "inversion": "", "borrowed": False,
                "bass": ""}
    rel = (root - tonic_pc) % 12
    table = _MAJOR_DEGREE if mode == "major" else _MINOR_DEGREE
    degree, acc = table.get(rel, (0, "?"))
    quality = _quality_of(suffix)
    accidental = {"b": "\u266d", "#": "\u266f"}.get(acc, "")
    glyph = _ROMAN_GLYPH[degree] if 0 < degree < len(_ROMAN_GLYPH) else "?"
    if quality in ("minor", "dim"):
        glyph = glyph.lower()
    roman = "%s%s%s" % (accidental, glyph, _roman_suffix(suffix, quality))
    fig = _figure(suffix, bass, root)
    if fig:
        roman += fig
    borrowed = (acc != "")
    # 小调里 V / vii° 来自和声小调, 不算"调外借用", 是常规写法.
    if mode == "minor" and degree == 7 and acc == "#":
        borrowed = False
    func = _FUNCTION.get(degree, "-")
    return {
        "label": label,
        "roman": roman,
        "degree": degree,
        "accidental": accidental,
        "quality": quality,
        "function": func,
        "inversion": fig,
        "borrowed": bool(borrowed),
        "bass": NOTE_NAMES[bass] if bass is not None else "",
    }


# ---------------------------------------------------------------------------
# 曲式: 小节级切分 + 带再现的段落标签
# ---------------------------------------------------------------------------


def _bar_chroma(M, ranges):
    """逐小节平均色度 (12 x n_bars), 未归一."""
    cols = []
    for i, j in ranges:
        seg = M[:, i:j]
        cols.append(seg.mean(axis=1) if seg.shape[1] else np.zeros(M.shape[0]))
    return np.stack(cols, axis=1)


def _bar_audio(y, harm, oenv, beats, sr, b0, b1, n_samples):
    """小节 [b0,b1) 的 (总能量, 谐波能量, 打击能量估计, onset 密度).

    注意 b0/b1 是**拍下标**, 不是小节下标.

    打击能量不真的做 y-harm(长曲子会多占一份内存), 而用
    rms(y)^2 - rms(harm)^2 的差估计非谐波成分.
    """
    a = int(beats[b0]) * HOP if b0 < len(beats) else n_samples
    b = int(beats[b1]) * HOP if b1 < len(beats) else n_samples
    a = max(0, min(a, n_samples))
    b = max(a, min(b, n_samples))
    ry = _rms(y[a:b])
    rh = _rms(harm[a:b])
    rp = float(np.sqrt(max(ry * ry - rh * rh, 0.0)))
    if oenv is not None and b0 < len(beats):
        fa, fb = int(beats[b0]), int(beats[b1]) if b1 < len(beats) else len(oenv)
        seg_o = oenv[fa:fb]
        onset = float(seg_o.mean()) if seg_o.size else 0.0
    else:
        onset = 0.0
    return ry, rh, rp, onset


def _checkerboard_novelty(chroma, rms, onset, we=0.6, wo=0.0, L=None):
    """Foote 棋盘核新颖度: 每个候选边界处"左右两侧是否不像"的曲线.

    对候选边界 j, 取相似度矩阵 S = FᵀF 上以 (j, j) 为中心、边长 2L 的方块, 乘以
    一个"高斯 × 符号"核(左上/右下为正, 右上/左下为负)再求和. 值越大说明左右两侧
    各自同类、而彼此不像 —— 这正是段落边界的定义.

    这比"相邻小节的距离"稳健得多: 它比较的是两侧各 L 小节的**材料统计量**, 而不是
    两个瞬间, 所以不会被某一小节的节奏/配器噪声带偏. 实测在"两段共享和弦"(A 段与
    B 段共用 F#m/D)的素材上, 相邻小节距离给出的边界只能排到全曲第 10 名, 棋盘核
    排第 1-2 名.

    特征 = 逐小节色度 + 力度(rms) + onset 密度; 三者各自标准化后加权拼接. 色度
    权重 wc 固定为 1, we 是力度权重, wo 是密度权重(实测 wo=0 更好: onset 在本
    引擎里噪声较大, 反而稀释了和声与力度这两条可靠线索).
    """
    nb = int(chroma.shape[1])
    out = np.zeros(nb)
    if nb < 4:
        return out
    if L is None:
        L = max(2, min(8, nb // 8))
    L = int(max(1, min(L, max(1, nb // 2))))
    parts = [chroma]
    nz = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    if we:
        parts.append(we * nz(rms)[None, :])
    if wo:
        parts.append(wo * nz(onset)[None, :])
    F = _norm(np.vstack(parts), axis=0)
    S = F.T @ F
    k = np.arange(-L, L)
    G = np.exp(-(k * k) / (2.0 * max(1.0, L / 2.0) ** 2))
    K = np.outer(G, G) * np.sign(np.outer(k, k))
    K = K / (np.abs(K).sum() + 1e-9)
    for j in range(L, nb - L + 1):
        out[j] = float((K * S[j - L:j + L, j - L:j + L]).sum())
    return out


def _peak_cuts(novelty, nb, min_bars, max_sections, min_z=0.0, min_strength=0.0):
    """在新颖度曲线上挑边界: 只取局部极大, 按高度贪心, 段长不小于 min_bars.

    取局部极大是关键 —— 段落边界在新颖度曲线上是"峰", 一个真实边界附近往往连着
    好几个高分点(峰顶左右各一小节分数相近), 直接取 top-k 会把同一个边界数成两刀,
    切出 1 小节宽的碎片段. 加上 min_bars 间距约束后, 峰的个数就是段数.
    """
    if nb < min_bars * 2:
        return []
    mean = float(novelty.mean())
    sd = float(novelty.std()) + 1e-9
    top = float(novelty.max())
    if top <= 1e-9:
        return []
    cand = []
    for j in range(min_bars, nb - min_bars + 1):
        v = float(novelty[j])
        if v <= 0:
            continue
        if v < novelty[j - 1] or v < novelty[j + 1]:
            continue                      # 非局部极大(平台允许, 取最左)
        if (v - mean) / sd < min_z:
            continue
        if v < min_strength * top:
            continue
        cand.append((v, j))
    cand.sort(key=lambda x: -x[0])
    picked = []
    for _v, j in cand:
        if len(picked) >= max(1, int(max_sections)) - 1:
            break
        if all(abs(j - p) >= min_bars for p in picked):
            picked.append(j)
    picked.sort()
    return picked


def _cohesion(prefix, i, j):
    """段 [i,j) 的色度凝聚度: 单位向量均值的模长. 1 = 完全同向, 越小越杂."""
    if j <= i:
        return 0.0
    total = prefix[:, j] - prefix[:, i]
    return float(np.linalg.norm(total) / (j - i))


def _merge_to_cap(chroma, prefix, cuts, cap):
    """段数超上限时, 反复合并"损失最小"的相邻段对."""
    while len(cuts) > cap and len(cuts) > 1:
        best_k, best_loss = 0, None
        for k in range(len(cuts) - 1):
            a, b = cuts[k]
            c, d = cuts[k + 1]
            old = ((b - a) * _cohesion(prefix, a, b) + (d - c) * _cohesion(prefix, c, d))
            new = (d - a) * _cohesion(prefix, a, d)
            loss = old - new
            if best_loss is None or loss < best_loss:
                best_loss, best_k = loss, k
        a, _b = cuts[best_k]
        _c, d = cuts[best_k + 1]
        cuts = cuts[:best_k] + [(a, d)] + cuts[best_k + 2:]
    return cuts


def _label_segments(chroma, rms, cuts, threshold):
    """按段落色度相似度聚类贴标签, 重复出现的材料拿到同一个字母.

    贪心比层次聚类更可控: 先出现的段落定义标签质心, 后面的段落与质心足够像
    就复用该字母, 否则开一个新字母. 这样标签天然按首次出现顺序 A/B/C...

    关键: 阈值必须相对**本曲实际的材料差异**自适应. 同调流行曲任意两段的色度
    余弦普遍在 0.85 以上, 用绝对阈值(0.72)会把全曲贴成一个字母, 曲式串就没
    信息了. 所以取"相邻段落相似度分位数"与传入阈值中的较大者, 保证本曲内部
    差异最小的那几对也会被分开.
    """
    feats = []
    for i, j in cuts:
        c = _norm(chroma[:, i:j].mean(axis=1))
        r = float(np.mean(rms[i:j])) if j > i else 0.0
        feats.append((c, r))
    ref = float(np.mean(rms)) + 1e-9

    # 相邻段落(材料上最可能相似的一对)的相似度 -> 自适应下界.
    thr = float(threshold)
    adj = []
    for k in range(1, len(feats)):
        c0, r0 = feats[k - 1]
        c1, r1 = feats[k]
        sc = float(np.dot(c0, c1))
        sr_ = 1.0 / (1.0 + abs(r0 - r1) / ref)
        adj.append(0.85 * sc + 0.15 * sr_)
    if adj:
        import statistics
        med = statistics.median(adj)
        # 相邻段中位相似度之上再留一点余量, 才算"同一材料".
        thr = max(thr, min(med + 0.04, 0.995))

    labels, centroids = [], []          # centroids: (chroma 累加, rms 累加, 计数)
    for c, r in feats:
        best_k, best_sim = -1, -1.0
        for k, (cc, rr, n) in enumerate(centroids):
            cmean = cc / n
            sim_c = float(np.dot(c, cmean) / (np.linalg.norm(cmean) + 1e-9))
            sim_r = 1.0 / (1.0 + abs(r - rr / n) / ref)
            sim = 0.85 * sim_c + 0.15 * sim_r
            if sim > best_sim:
                best_sim, best_k = sim, k
        if best_k >= 0 and best_sim >= thr:
            labels.append(best_k)
            cc, rr, n = centroids[best_k]
            centroids[best_k] = (cc + c, rr + r, n + 1)
        else:
            labels.append(len(centroids))
            centroids.append((c, r, 1))
    # 标签按首次出现顺序 -> A/B/C
    order, name_of = [], {}
    for lb in labels:
        if lb not in name_of:
            name_of[lb] = chr(ord("A") + len(order))
            order.append(lb)
    return [name_of[lb] for lb in labels], feats, centroids, thr


def segment_form(M, y, harm, oenv, beats, sr, bpm, beats_per_bar=4, downbeat=0,
                 max_sections=10, label_threshold=0.72,
                 we=0.6, wo=0.0, min_z=1.0, min_strength=0.0):
    """小节级曲式切分. 返回段落列表(含标签/时间/小节区间/能量/和声摘要)."""
    n_beats = M.shape[1]
    n_samples = len(y)
    ranges = _bar_ranges(n_beats, beats_per_bar, downbeat)
    nb = len(ranges)
    total = n_samples / float(sr) if sr else 0.0
    if nb == 0:
        return []
    if nb == 1 or n_beats < 4:
        return [{"label": "A", "start": 0.0, "end": round(total, 2), "bars": nb,
                 "barStart": 1, "barEnd": nb, "energy": 1.0, "rms": 1.0,
                 "onset": 1.0, "percRatio": 0.0}]

    chroma_raw = _bar_chroma(M, ranges)
    chroma = _norm(chroma_raw, axis=0)
    prefix = np.zeros((chroma.shape[0], nb + 1))
    np.cumsum(chroma, axis=1, out=prefix[:, 1:])

    stats = [_bar_audio(y, harm, oenv, beats, sr, i, j, n_samples) for i, j in ranges]
    rms = np.array([s[0] for s in stats])
    harm_rms = np.array([s[1] for s in stats])
    perc_rms = np.array([s[2] for s in stats])
    onset = np.array([s[3] for s in stats])

    min_bars = 4 if nb <= 24 else (6 if nb <= 64 else 8)

    # 用 Foote 棋盘核找边界. 候选边界必须离两端至少 min_bars(否则末小节那种
    # 只有一两拍的"尾巴"会被切出来, 形成一个长度为 0 的段).
    whole = 0.0
    if nb:
        total_vec = chroma.sum(axis=1)
        n = float(np.linalg.norm(total_vec))
        whole = float(n / nb) if n > 0 else 0.0
    if nb < max(16, min_bars * 2):
        # 曲子太短, 切出来的"段"不会超过一个乐句, 曲式分析没有意义.
        picked = []
    else:
        novelty = _checkerboard_novelty(chroma, rms, onset, we, wo)
        picked = _peak_cuts(novelty, nb, min_bars, max_sections, min_z, min_strength)
    bounds = [0] + picked + [nb]
    cuts = [(bounds[k], bounds[k + 1]) for k in range(len(bounds) - 1)]
    cuts = _merge_to_cap(chroma, prefix, cuts, max(1, int(max_sections)))
    mode = "peak" if picked else "none"
    labels, feats, _centroids, label_thr = _label_segments(chroma, rms, cuts, label_threshold)
    if _DEBUG:
        sys.stderr.write(
            "[form] nb=%d whole=%.4f mode=%s cuts=%s labels=%s\n"
            % (nb, whole, mode, cuts, labels))

    rms_mean = float(rms.mean()) + 1e-9
    onset_mean = float(onset.mean()) + 1e-9
    out = []
    for k, (i, j) in enumerate(cuts):
        # cuts 的下标单位是**小节**; 换算成时间要经 ranges 取回拍下标.
        b0 = ranges[i][0] if i < len(ranges) else n_beats
        b1 = ranges[j - 1][1] if 0 < j <= len(ranges) else n_beats
        st = float(beats[b0] * HOP) / sr if b0 < len(beats) else 0.0
        en = (float(beats[b1] * HOP) / sr) if b1 < len(beats) else total
        out.append({
            "label": labels[k],
            "start": round(st, 2),
            "end": round(en, 2),
            "bars": int(j - i),
            "barStart": int(i + 1),
            "barEnd": int(j),
            "energy": round(float(np.mean(rms[i:j])) / rms_mean, 3),
            "rms": round(float(np.mean(rms[i:j])) / rms_mean, 3),
            "onset": round(float(np.mean(onset[i:j])) / onset_mean, 3),
            "percRatio": round(float(np.mean(perc_rms[i:j]) /
                                     (np.mean(harm_rms[i:j]) + 1e-9)), 3),
            "harmonicRms": round(float(np.mean(harm_rms[i:j])) / rms_mean, 3),
        })
    # 段落之间的相似关系(把"带再现"这件事写实)
    for k, s in enumerate(out):
        sims = []
        for m, t in enumerate(out):
            if m == k:
                continue
            sim = float(np.dot(feats[k][0], feats[m][0]))
            if sim >= label_thr:
                sims.append("%s(%.2f)" % (t["label"], sim))
        s["similarTo"] = sims[:4]
    return out


# ---------------------------------------------------------------------------
# 终止式 / 和弦套子
# ---------------------------------------------------------------------------


def find_cadences(bar_seq, key_name):
    """在乐句边界(每 4 小节, 每 8 小节, 以及全曲末尾)上找终止式.

    只看相邻两个代表和弦是否构成终止公式, 并标注它落在哪种句读上.
    """
    found = []
    n = len(bar_seq)
    if n < 2:
        return found
    marks = set()
    for i in range(4, n, 4):
        marks.add(i)
    marks.add(n)
    for k in sorted(marks):
        if k < 2 or k > n:
            continue
        a, b = bar_seq[k - 2], bar_seq[k - 1]
        ra, rb = a.get("roman"), b.get("roman")
        if not ra or not rb or ra["degree"] is None or rb["degree"] is None:
            continue
        da, db = ra["degree"], rb["degree"]
        cad = None
        if da == 5 and db == 1:
            kind = "正格终止" if rb["quality"] in ("major", "minor") else "正格终止"
            figure = "完满" if not rb["inversion"] else "不完满"
            cad = ("%s (%s\u2192%s, %s)" % (kind, ra["roman"], rb["roman"], figure))
        elif da == 4 and db == 1:
            cad = "变格终止 (%s\u2192%s)" % (ra["roman"], rb["roman"])
        elif da == 5 and db == 6:
            cad = "阻碍终止 (%s\u2192%s)" % (ra["roman"], rb["roman"])
        elif db == 5 and da != 5:
            cad = "半终止 (停在 %s)" % rb["roman"]
        if cad:
            pos = "全曲末尾" if k == n else ("%d 小节处" % k)
            found.append({
                "atBar": int(b.get("bar") or k),
                "position": pos,
                "from": ra["label"], "to": rb["label"],
                "fromRoman": ra["roman"], "toRoman": rb["roman"],
                "type": cad,
                "key": key_name,
            })
    return found


def find_progression_loops(bar_seq, min_len=2, max_len=4, min_count=3, top=5):
    """找出反复出现的和弦套子(罗马数字层面的 n-gram)."""
    seq = [b["roman"]["roman"] if b.get("roman") else None for b in bar_seq]
    seq = [s for s in seq if s]
    if len(seq) < min_len * 2:
        return []
    cnt = Counter()
    where = defaultdict(list)
    for L in range(min_len, max_len + 1):
        for i in range(len(seq) - L + 1):
            key = tuple(seq[i:i + L])
            # 全是同一个和弦的(如 I I I I)不算"套子"
            if len(set(key)) == 1:
                continue
            cnt[key] += 1
            where[key].append(i + 1)
    ranked = sorted(cnt.items(), key=lambda kv: (-kv[1] * len(kv[0]), -len(kv[0])))
    out = []
    for key, c in ranked:
        if c < min_count:
            continue
        out.append({"progression": " \u2192 ".join(key), "count": c,
                    "bars": where[key][:6], "length": len(key)})
        if len(out) >= top:
            break
    return out


# ---------------------------------------------------------------------------
# 旋律: 音域 / 级进跳进 / 动机重复
# ---------------------------------------------------------------------------


def analyze_melody(notes, tonic_pc, mode, bpm):
    """主旋律的客观统计 + 重复动机."""
    notes = sorted(notes or [], key=lambda n: (n.get("start", 0.0), n.get("midi", 0)))
    if not notes:
        return {"count": 0, "motifs": [], "available": False}

    midis = [int(n["midi"]) for n in notes]
    durs = [float(n.get("dur", 0.0)) for n in notes]
    spb = 60.0 / max(bpm, 1e-6)
    ivs = [midis[k + 1] - midis[k] for k in range(len(midis) - 1)]
    steps = sum(1 for d in ivs if abs(d) <= 2)
    leaps = sum(1 for d in ivs if abs(d) >= 5)
    denom = max(1, len(ivs))
    lo, hi = min(midis), max(midis)

    # 动机: 音程序列(带方向的半音数)的重复 n-gram
    tokens = [("%+d" % d) for d in ivs]
    motifs = []
    if len(tokens) >= 5:
        cnt = Counter()
        pos = defaultdict(list)
        for L in (3, 4, 5, 6):
            if len(tokens) < L:
                continue
            for i in range(len(tokens) - L + 1):
                key = tuple(tokens[i:i + L])
                # 全同向的连续级进(音阶跑动)不算动机
                if len(set(key)) == 1:
                    continue
                cnt[key] += 1
                pos[key].append(i)
        ranked = sorted(cnt.items(), key=lambda kv: (-(kv[1] - 1) * len(kv[0]), -len(kv[0])))
        for key, c in ranked:
            if c < 2:
                continue
            idxs = pos[key]
            times = [round(float(notes[i].get("start", 0.0)), 2) for i in idxs[:6]]
            motifs.append({
                "intervals": list(key),
                "length": len(key),
                "count": c,
                "times": times,
                "beats": [round(float(notes[i].get("start", 0.0)) / spb, 1) for i in idxs[:6]],
                "firstMidi": int(notes[idxs[0]]["midi"]),
            })
            if len(motifs) >= 6:
                break

    # 轮廓: 前半 / 后半 的平均走向
    contour = "-"
    if len(midis) >= 6:
        h = len(midis) // 2
        first = float(np.mean(midis[h:])) - float(np.mean(midis[:h]))
        if first > 1.5:
            contour = "整体上行"
        elif first < -1.5:
            contour = "整体下行"
        else:
            peak = int(np.argmax(midis))
            if 0.2 < peak / max(1, len(midis) - 1) < 0.8:
                contour = "拱形(先上后下)"
            else:
                contour = "平缓/环绕"
    return {
        "available": True,
        "count": len(notes),
        "rangeLow": NOTE_NAMES[lo % 12] + str(lo // 12 - 1),
        "rangeHigh": NOTE_NAMES[hi % 12] + str(hi // 12 - 1),
        "rangeSemitones": int(hi - lo),
        "centerMidi": int(np.median(midis)),
        "centerName": NOTE_NAMES[int(np.median(midis)) % 12] + str(int(np.median(midis)) // 12 - 1),
        "stepRatio": round(steps / denom, 3),
        "leapRatio": round(leaps / denom, 3),
        "meanDurBeats": round(float(np.mean(durs)) / spb, 2) if durs else 0.0,
        "contour": contour,
        "densityPerBar": None,
        "motifs": motifs,
    }


# ---------------------------------------------------------------------------
# 顶层: 汇总 + 渲染
# ---------------------------------------------------------------------------


def analyze_music(*, y, harm, M, oenv, beats, sr, bpm, beats_per_bar, downbeat,
                  chords, bars, key_info, notes, duration, max_sections=10):
    """把引擎的中间结果汇总成一份曲式 + 鉴赏用的结构化分析."""
    tonic_pc, mode, kconf, kcands = key_info
    tonics = NOTE_NAMES[tonic_pc]
    key_name = "%s %s" % (tonics, "大调" if mode == "major" else "小调")

    # --- 段落 ---
    sections = segment_form(M, y, harm, oenv, beats, sr, bpm, beats_per_bar,
                            downbeat, max_sections=max_sections)

    # --- 逐拍和弦 -> 罗马数字 ---
    romans = []
    for c in chords:
        r = roman_of(c["label"], tonic_pc, mode)
        r["time"] = float(c.get("time", 0.0))
        romans.append(r)

    # 每小节一个代表和弦
    bar_seq = []
    ri = 0
    for b in bars:
        labels = b.get("chords") or []
        if not labels:
            continue
        pick = labels[0]
        if len(labels) > 1:
            cnt = Counter(labels)
            pick = max(labels, key=lambda L: (cnt[L], -labels.index(L)))
        roman = None
        for r in romans:
            if r["label"] == pick:
                roman = r
                break
        bar_seq.append({"bar": b.get("bar"), "chord": pick, "roman": roman})
        ri += 1
    for b in bar_seq:
        if b["roman"]:
            b["romanBar"] = b["roman"]["roman"]

    # --- 终止式 / 套子 / 色彩 ---
    cadences = find_cadences(bar_seq, key_name)
    loops = find_progression_loops(bar_seq)
    cnt = Counter(c["label"] for c in chords)
    tot = sum(cnt.values()) or 1
    chord_stats = [{"label": lab, "count": c, "pct": round(100.0 * c / tot, 1),
                    "roman": (roman_of(lab, tonic_pc, mode)["roman"])}
                   for lab, c in cnt.most_common(12)]
    color_suffixes = ("7", "maj7", "m7", "m7b5", "dim", "aug", "sus4", "sus2",
                      "add9", "6", "m6")
    color = [s for s in chord_stats
             if _split_label(s["label"])[1] in color_suffixes]
    borrowed = []
    seen = set()
    for r in romans:
        if r["borrowed"] and r["roman"] not in seen:
            seen.add(r["roman"])
            borrowed.append({"roman": r["roman"], "label": r["label"], "bar": None})
    for b in bar_seq:
        if b["roman"] and b["roman"]["borrowed"]:
            for x in borrowed:
                if x["roman"] == b["roman"]["roman"] and x["bar"] is None:
                    x["bar"] = b["bar"]
                    break
    n_borrowed = sum(1 for r in romans if r["borrowed"])

    # --- 每段的罗马数字骨架 ---
    for s in sections:
        seg_romans = []
        for b in bar_seq:
            if s["barStart"] <= (b.get("bar") or 0) <= s["barEnd"]:
                if b["roman"]:
                    seg_romans.append(b["roman"]["roman"])
        s["romans"] = seg_romans[:12]
        s["romansText"] = " ".join(seg_romans[:12])
        s["topChord"] = (Counter(seg_romans).most_common(1)[0][0]
                         if seg_romans else "-")

    # --- 旋律 ---
    mel = analyze_melody(notes, tonic_pc, mode, bpm)
    n_bars_total = max(1, len(bars))
    if mel.get("available"):
        mel["densityPerBar"] = round(mel["count"] / float(n_bars_total), 2)

    # --- 织体/力度曲线 ---
    energies = [s["energy"] for s in sections] or [1.0]
    peak_i = int(np.argmax(energies))
    quiet_i = int(np.argmin(energies))
    # 只有一段时"最强/最安静都是它自己", 说出来没有信息量, 改为标注单段.
    single = len(sections) <= 1
    texture = {
        "single": single,
        "energyMin": min(energies),
        "energyMax": max(energies),
        "energySpan": round(max(energies) - min(energies), 3),
        "climaxSection": sections[peak_i]["label"] if sections else "-",
        "climaxTime": sections[peak_i]["start"] if sections else 0.0,
        "quietSection": sections[quiet_i]["label"] if sections else "-",
        "quietTime": sections[quiet_i]["start"] if sections else 0.0,
        # 用下标而非标签标注最强/最安静: 同一标签可能出现多次(如 A B B),
        # 按标签比会把两段都标成"全曲最强".
        "climaxIndex": peak_i if sections else -1,
        "quietIndex": quiet_i if sections else -1,
        "contrast": round(max(energies) / max(min(energies), 1e-6), 2),
        "percMean": round(float(np.mean([s["percRatio"] for s in sections])), 3) if sections else 0.0,
    }

    harmonic_rhythm = round(len(chords) / float(n_bars_total), 2)
    return {
        "key": {"tonic": tonics, "mode": mode, "name": key_name,
                "confidence": round(float(kconf), 4),
                "candidates": kcands},
        "bpm": round(float(bpm), 1),
        "beatsPerBar": int(beats_per_bar),
        "downbeat": int(downbeat),
        "duration": float(duration),
        "bars": n_bars_total,
        "sections": sections,
        "barSeq": bar_seq,
        "romans": romans,
        "cadences": cadences,
        "loops": loops,
        "chordStats": chord_stats,
        "colorChords": color,
        "borrowed": borrowed[:8],
        "borrowedCount": n_borrowed,
        "harmonicRhythm": harmonic_rhythm,
        "melody": mel,
        "texture": texture,
        "form": _classify_form(sections),
    }


def _classify_form(sections):
    """从段落标签串推断曲式类型, 并给出依据."""
    if not sections:
        return {"formString": "-", "type": "未知", "basis": "段落不足"}
    seq = [s["label"] for s in sections]
    form_string = " ".join(seq)
    uniq = sorted(set(seq))
    counts = Counter(seq)
    n = len(seq)
    # 相邻同标签不可能是切分出来的, 但防御一下
    has_return = any(seq[k] in seq[:k] for k in range(1, n))
    basis = []

    if len(uniq) == 1:
        return {"formString": form_string, "type": "单一材料/一段式",
                "basis": "全曲段落色度同源, 未出现对比性材料"}
    if len(uniq) == 2:
        # 三段且首尾同材料 = 最常见的 ABA (带再现的三段体). 必须在"两段交替"
        # 之前判, 否则 n==3 的 ABA 会被 len(uniq)==2 抢先叫成二段体.
        if n == 3 and seq[0] == seq[-1] and seq[0] != seq[1]:
            return {"formString": form_string, "type": "带再现的三段体 (ABA)",
                    "basis": "首尾同材料, 中间段落对比"}
        # 两段式: 看两段是否交替(主歌-副歌)还是 AB 一次
        alt = sum(1 for k in range(1, n) if seq[k] != seq[k - 1])
        if alt >= 3:
            basis.append("两个标签反复交替出现")
            # 用能量区分主歌/副歌
            e = {}
            for s in sections:
                e.setdefault(s["label"], []).append(s["energy"])
            means = {k: float(np.mean(v)) for k, v in e.items()}
            hi = max(means, key=means.get)
            lo = min(means, key=means.get)
            if means[hi] - means[lo] > 0.15:
                basis.append("标签 %s 能量明显高于 %s (%.2f vs %.2f)"
                             % (hi, lo, means[hi], means[lo]))
                return {"formString": form_string, "type": "主歌-副歌式二段体 (verse-chorus)",
                        "basis": "; ".join(basis)}
            return {"formString": form_string, "type": "二段体 (AB 交替)",
                    "basis": "; ".join(basis)}
        return {"formString": form_string, "type": "二段体 (AB)",
                "basis": "两种材料, %s" % (
                    "其中 %s 有两个段落(同材料重复)" %
                    ",".join("%s" % L for L in sorted(uniq) if counts[L] > 1)
                    if any(counts[L] > 1 for L in uniq)
                    else "各成一段, 无再现")}
    if len(uniq) == 3:
        if seq[0] == seq[-1] and counts[seq[0]] >= 2:
            return {"formString": form_string, "type": "带再现的三段体 (ABA)",
                    "basis": "首尾同材料, 中间段落对比"}
        if has_return:
            repeated = [k for k, v in counts.items() if v >= 2]
            return {"formString": form_string,
                    "type": "三段体带再现 (%s)" % "/".join(repeated),
                    "basis": "三种材料, 其中 %s 有再现" % ", ".join(repeated)}
        return {"formString": form_string, "type": "三段体 (ABC)",
                "basis": "三个互不相同的材料, 无再现"}
    # 4 段以上
    if has_return:
        repeated = [k for k, v in counts.items() if v >= 2]
        if counts.most_common(1)[0][1] >= 3 and len(uniq) >= 3:
            return {"formString": form_string,
                    "type": "回旋/副歌反复式 (%s 多次回归)" % counts.most_common(1)[0][0],
                    "basis": "材料 %s 反复出现, 其余为对比段" % counts.most_common(1)[0][0]}
        return {"formString": form_string,
                "type": "多段再现式 (含 %s 的再现)" % ", ".join(repeated),
                "basis": "段落材料有再现关系"}
    return {"formString": form_string, "type": "通谱/连续展开式",
            "basis": "%d 个段落材料互不相同, 无再现" % len(uniq)}


def _rule_mood(key, bpm, harmonic_rhythm, color_ratio, texture):
    """由测量值推断风格取向. 返回 (结论, 依据列表). 明确标注为推断."""
    mode = key["mode"]
    basis = ["调式 %s" % ("小调" if mode == "minor" else "大调"),
             "速度 %.1f BPM" % bpm,
             "和声密度 %.2f 个和弦/小节" % harmonic_rhythm]
    if mode == "minor":
        mood = "偏内省、忧郁或紧张" if bpm < 120 else "紧张而有推动力"
        if bpm < 80:
            mood = "沉静、忧郁、叙事感强"
        elif bpm < 110:
            mood = "内省、克制, 略带忧伤"
        else:
            mood = "紧张、驱动, 有戏剧性"
    else:
        if bpm < 80:
            mood = "温柔、抒情、歌唱性强"
        elif bpm < 110:
            mood = "明亮、流畅、叙事性"
        elif bpm < 140:
            mood = "欢快、律动明确"
        else:
            mood = "热烈、亢奋、舞曲性"
    if color_ratio > 0.35:
        basis.append("色彩和弦占比 %.0f%%(七/九/挂留等)" % (100 * color_ratio))
        mood += ", 和声色彩丰富"
    elif color_ratio < 0.12:
        basis.append("色彩和弦占比仅 %.0f%%" % (100 * color_ratio))
        mood += ", 以朴素三和弦为主"
    if texture.get("contrast", 1.0) > 1.6:
        basis.append("段落能量落差 %.1f 倍" % texture["contrast"])
        mood += ", 段落对比强烈"
    return mood, basis


def render_form(title, meta, a):
    """曲式分析报告."""
    L = []
    add = L.append
    add("曲式分析 \u00b7 %s" % title)
    add("=" * 46)
    add("来源: %s" % meta.get("source", "-"))
    add("时长: %s   BPM: %.1f   调性: %s" % (_fmt_time(a["duration"]), a["bpm"],
                                              a["key"]["name"]))
    add("拍号: %d/4   小节数: %d   弱起: %d 拍" %
        (a["beatsPerBar"], a["bars"], a["downbeat"]))
    add("")
    add("说明: 本节所有数字都是扒谱引擎的**测量值**; 段落边界由"
        "「棋盘核新颖度的显著峰」找出, 标签由段落色度")
    add("      相似度聚类得到, 因此同一个字母 = 同一材料(再现)。")
    add("")

    # 一、段落
    add("【一、段落划分】")
    add("标签  小节      时间            和弦骨架(罗马数字)")
    for s in a["sections"]:
        add("%-5s %-9s %-15s %s" %
            (s["label"],
             "%d-%d" % (s["barStart"], s["barEnd"]),
             "%s-%s" % (_fmt_time(s["start"]), _fmt_time(s["end"])),
             s.get("romansText") or "-"))
    add("")
    add("段落能量(相对全曲均值)与织体:")
    add("  段落  能量   onset密度  打击/谐波  相似段落")
    for s in a["sections"]:
        add("  %-5s %-6s %-10s %-10s %s" %
            (s["label"], s["energy"], s.get("onset", "-"),
             s.get("percRatio", "-"), ", ".join(s.get("similarTo") or []) or "-"))
    add("")

    # 二、和声骨架
    add("【二、和声骨架 (罗马数字)】")
    add("逐小节: ")
    line = []
    for b in a["barSeq"]:
        r = b["roman"]["roman"] if b.get("roman") else b["chord"]
        line.append("%s" % r)
    for i in range(0, len(line), 16):
        add("  %4d | %s" % (i + 1, " ".join(line[i:i + 16])))
    add("")
    add("和弦频次(前 12):")
    for c in a["chordStats"]:
        add("  %-10s %-8s %4d 拍  %5.1f%%" % (c["label"], c["roman"], c["count"], c["pct"]))
    add("")
    if a["colorChords"]:
        add("色彩和弦(带七/九/挂留等): %s" %
            ", ".join("%s=%s" % (c["label"], c["roman"]) for c in a["colorChords"][:8]))
    if a["borrowed"]:
        add("调外/借用和弦: %s" % ", ".join(
            "%s=%s%s" % (b["label"], b["roman"], ("(第%s小节)" % b["bar"]) if b["bar"] else "")
            for b in a["borrowed"]))
    add("和声节奏: %.2f 个和弦/小节" % a["harmonicRhythm"])
    add("")

    # 三、终止式
    add("【三、终止式】")
    if a["cadences"]:
        add("位置          和弦进行            终止类型")
        for c in a["cadences"]:
            add("%-13s %-19s %s" % (c["position"],
                                    "%s\u2192%s" % (c["fromRoman"], c["toRoman"]),
                                    c["type"]))
    else:
        add("  在 4/8 小节句读上没有识别到明确的终止公式 (可能为弱起、循环型或"
            "和声变化不规整的素材)。")
    add("")

    # 四、反复套子
    add("【四、反复出现的和弦套子】")
    if a["loops"]:
        for lp in a["loops"]:
            add("  %-34s 出现 %d 次  起始小节 %s" %
                (lp["progression"], lp["count"],
                 ",".join(str(x) for x in lp["bars"])))
    else:
        add("  未发现反复 3 次以上的短和弦套子(和声较自由或转位/色彩变化较多)。")
    add("")

    # 五、旋律与动机
    add("【五、旋律与动机】")
    m = a["melody"]
    if m.get("available"):
        add("  音符数 %d (%.2f 个/小节)   音域 %s-%s (%d 个半音)   中心音 %s" %
            (m["count"], m.get("densityPerBar") or 0, m["rangeLow"], m["rangeHigh"],
             m["rangeSemitones"], m["centerName"]))
        add("  级进 %.0f%% / 跳进 %.0f%%   平均时值 %.2f 拍   走向: %s" %
            (100 * m["stepRatio"], 100 * m["leapRatio"], m["meanDurBeats"], m["contour"]))
        if m["motifs"]:
            add("  重复动机(音程序列, 出现 \u2265 2 次):")
            for mo in m["motifs"]:
                add("    %-22s %d 次  首次 %.1f 秒  起拍 %s" %
                    (" ".join(mo["intervals"]), mo["count"],
                     mo["times"][0] if mo["times"] else 0.0,
                     ",".join(str(b) for b in mo["beats"][:5])))
        else:
            add("  未发现重复 2 次以上的 3-6 音动机(旋律可能较自由或提取噪声偏大)。")
    else:
        add("  未提取到可信主旋律, 跳过。")
    add("")

    # 六、曲式判定
    f = a["form"]
    add("【六、曲式判定】")
    add("  段落串: %s" % f["formString"])
    add("  类型:   %s" % f["type"])
    add("  依据:   %s" % f["basis"])
    if a["texture"].get("single"):
        add("  力度:   全曲只有一段, 段落间无对比可测; 段内平均能量 %.2f (相对全曲均值)"
            % a["texture"]["energyMax"])
    else:
        add("  力度:   最强 %s 段 (%.1f 秒起, 能量 %.2f), 最弱 %s 段 (%.1f 秒起, 能量 %.2f), "
            "对比 %.2f 倍" %
            (a["texture"]["climaxSection"], a["texture"]["climaxTime"], a["texture"]["energyMax"],
             a["texture"]["quietSection"], a["texture"]["quietTime"], a["texture"]["energyMin"],
             a["texture"]["contrast"]))
    add("")
    add("提示: 段落边界来自和声/能量的统计切分, 与听感上的「主歌/副歌」不会永远"
        "重合; 若要按段落精修, 可直接用本文件的秒数区间。")
    return "\n".join(L)


def render_appreciation(title, meta, a):
    """音乐鉴赏报告: 全部由上面的测量值推导, 并标注推断部分."""
    L = []
    add = L.append
    add("音乐鉴赏 \u00b7 %s" % title)
    add("=" * 46)
    add("来源: %s" % meta.get("source", "-"))
    add("时长 %s \u00b7 BPM %.1f \u00b7 %s \u00b7 %d/4 \u00b7 调性置信度 %.2f" %
        (_fmt_time(a["duration"]), a["bpm"], a["key"]["name"], a["beatsPerBar"],
         a["key"]["confidence"]))
    add("")
    add("\u3010怎么读这份报告\u3011带「测量」的是引擎从音频里算出来的数;"
        "带「推断」的是据此所作的音乐性解读, 不是乐谱事实。")
    add("")

    # 一、整体印象
    color_ratio = 0.0
    tot_chord = sum(c["count"] for c in a["chordStats"]) or 1
    color_ratio = sum(c["count"] for c in a["colorChords"]) / float(tot_chord)
    mood, basis = _rule_mood(a["key"], a["bpm"], a["harmonicRhythm"], color_ratio,
                             a["texture"])
    add("【一、整体印象】")
    add("  推断风格: %s" % mood)
    add("  推断依据: %s" % "; ".join(basis))
    if a["key"]["candidates"]:
        # 候选要把"关系大小调"标出来: D 小调与 F 大调共用音阶, 分数接近是
        # 正常的, 不标出来读者会以为引擎自相矛盾.
        _cn = {"major": "\u5927\u8c03", "minor": "\u5c0f\u8c03"}
        _cands = a["key"]["candidates"][:3]
        _parts = []
        for c in _cands:
            tag = ""
            if a["key"]["candidates"] and abs(c["score"] - a["key"]["confidence"]) < 1e-9:
                tag = " (选定)"
            elif c["score"] >= a["key"]["confidence"] - 0.02:
                tag = " (与选定调关系近, 分数接近属正常)"
            _parts.append("%s%s %.3f%s" % (c["tonic"], _cn.get(c["mode"], c["mode"]),
                                           c["score"], tag))
        add("  调性候选(测量): %s" % ", ".join(_parts))
    add("")

    # 二、曲式与段落
    f = a["form"]
    add("【二、结构导览】(测量: 段落串 %s \u00b7 %s)" % (f["formString"], f["type"]))
    add("  段落  时间              小节   和弦骨架                能量  说明")
    seen_first = {}
    for _si, s in enumerate(a["sections"]):
        note = []
        if _si == a["texture"].get("climaxIndex"):
            note.append("全曲最强")
        if _si == a["texture"].get("quietIndex"):
            note.append("最安静")
        # 同一材料可能出现多次(如 A B B). 第一次出现是"呈示", 之后再出现才是"再现",
        # 两者对听者的意义完全不同, 所以要分开说.
        lb = s["label"]
        if lb not in seen_first:
            seen_first[lb] = _si
            if sum(1 for x in a["sections"] if x["label"] == lb) > 1:
                note.append("呈示")
        else:
            note.append("再现(第 %d 次)"
                        % (sum(1 for x in a["sections"][: _si + 1]
                               if x["label"] == lb)))
        add("  %-5s %-17s %-6s %-24s %-5s %s" %
            (s["label"], "%s-%s" % (_fmt_time(s["start"]), _fmt_time(s["end"])),
             "%d-%d" % (s["barStart"], s["barEnd"]),
             (s.get("romansText") or "-")[:23], s["energy"], " ".join(note)))
    add("")

    # 三、和声色彩
    add("【三、和声色彩】")
    if a["colorChords"]:
        add("  色彩和弦: %s" % ", ".join("%s(%s)" % (c["label"], c["roman"])
                                          for c in a["colorChords"][:6]))
    else:
        add("  基本以三和弦为主, 没有明显的七/九/挂留色彩。")
    if a["borrowed"]:
        add("  调外和弦(色彩最外的一层): %s" %
            ", ".join("%s(%s)" % (b["label"], b["roman"]) for b in a["borrowed"][:5]))
    add("  和声节奏: %.2f 个和弦/小节  \u00b7 全曲 %d 个和弦(cell)" %
        (a["harmonicRhythm"], len(a["romans"])))
    if a["loops"]:
        add("  反复出现的进行: %s" %
            "; ".join("%s(\u00d7%d)" % (lp["progression"], lp["count"]) for lp in a["loops"][:3]))
    add("")

    # 四、终止式
    add("【四、乐句如何收】")
    if a["cadences"]:
        for c in a["cadences"][:8]:
            add("  %s: %s \u2192 %s  = %s" %
                (c["position"], c["fromRoman"], c["toRoman"], c["type"]))
    else:
        add("  (测量: 未见明确终止公式 \u2014\u2014 多为循环推进或开放结束)")
    add("")

    # 五、旋律
    m = a["melody"]
    add("【五、旋律特征】")
    if m.get("available"):
        add("  音域 %s\u2013%s (%d 个半音), 中心音 %s; 级进 %.0f%% / 跳进 %.0f%%" %
            (m["rangeLow"], m["rangeHigh"], m["rangeSemitones"], m["centerName"],
             100 * m["stepRatio"], 100 * m["leapRatio"]))
        add("  平均音长 %.2f 拍, 走向 %s" % (m["meanDurBeats"], m["contour"]))
        if m["motifs"]:
            mo = m["motifs"][0]
            add("  最显著的动机: 音程 %s, 出现 %d 次(首次 %.1f 秒)\u2014\u2014"
                "注意听这个音型每次再现时的配器/力度变化。" %
                (" ".join(mo["intervals"]), mo["count"], mo["times"][0]))
        else:
            add("  未发现反复动机, 旋律更接近贯穿式陈述。")
    else:
        add("  未提取到可信主旋律。")
    add("")

    # 六、力度与织体
    t = a["texture"]
    add("【六、力度与织体曲线】")
    add("  " + " \u2192 ".join("%s(%.2f)" % (s["label"], s["energy"]) for s in a["sections"]))
    if t.get("single"):
        add("  全曲只有一段, 段落间无从对比; 段内平均能量 %.2f (相对全曲均值)。" % t["energyMax"])
        add("  推断: 若要听力度结构, 请以本文件的秒数区间自行分段对比 (引擎未找到"
            "可支撑切分的材料对比)。")
    else:
        add("  最高潮在 %s 段 (%.1f 秒起, 能量 %.2f), 最安静在 %s 段 (%.1f 秒起, 能量 %.2f), "
            "落差 %.2f 倍" %
            (t["climaxSection"], t["climaxTime"], t["energyMax"],
             t["quietSection"], t["quietTime"], t["energyMin"], t["contrast"]))
        if t["contrast"] > 1.6:
            add("  推断: 段落间力度对比明显, 听感上会有清晰的\"起\u2014落\"结构。")
        elif t["contrast"] < 1.25:
            add("  推断: 全曲力度平稳, 情绪靠和声与音色而非音量推动。")
        else:
            add("  推断: 力度有起伏但不极端, 属渐进式推动。")
    add("")

    # 七、听点索引
    add("【七、建议听点】")
    order = sorted(a["sections"], key=lambda s: -s["energy"])
    for s in order[:3]:
        add("  %-6s 第 %d-%d 小节 \u2014\u2014 %s段, 和声 %s, 能量 %.2f" %
            (_fmt_time(s["start"]), s["barStart"], s["barEnd"], s["label"],
             (s.get("romansText") or "-")[:26], s["energy"]))
    if a["cadences"]:
        c = a["cadences"][-1]
        add("  收束处: %s, %s \u2192 %s (%s)" %
            (c["position"], c["fromRoman"], c["toRoman"], c["type"]))
    add("")

    add("【八、这份报告看不到的】")
    add("  \u00b7 歌词、人声唱法与情绪表达: 扒谱不分析人声语义。")
    add("  \u00b7 音色与配器: 引擎只做谐波/打击分离, 不识别具体乐器。")
    add("  \u00b7 段落切分与和弦都是**统计估计**: 复杂编曲(密集打击、重压缩、"
        "大量转位)下会有偏差, 请当作强初稿。")
    return "\n".join(L)


def summarize(a):
    """给工具的紧凑摘要(进 JSON / 工具输出)."""
    f = a["form"]
    return {
        "formString": f["formString"],
        "formType": f["type"],
        "formBasis": f["basis"],
        "sectionCount": len(a["sections"]),
        "cadences": len(a["cadences"]),
        "cadenceList": ["%s %s\u2192%s %s" % (c["position"], c["fromRoman"],
                                              c["toRoman"], c["type"])
                        for c in a["cadences"][:6]],
        "motifs": len(a["melody"].get("motifs", [])) if a["melody"].get("available") else 0,
        "borrowed": a["borrowedCount"],
        "colorChordRatio": round(
            sum(c["count"] for c in a["colorChords"]) /
            float(sum(c["count"] for c in a["chordStats"]) or 1), 3),
        "climax": "%s 段(第 %d 段) @ %s" % (
            a["texture"]["climaxSection"],
            int(a["texture"].get("climaxIndex", 0)) + 1,
            _fmt_time(a["texture"]["climaxTime"])),
        "contrast": a["texture"]["contrast"],
    }
