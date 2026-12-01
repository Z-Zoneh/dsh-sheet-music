#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""扒谱引擎 (sheet-music transcription engine).

输入: 音频文件 (wav/mp3/m4a/flac/ogg/...) 或 URL (B站/YouTube, 经 yt-dlp).
输出: 和弦进行 + 简谱主旋律 + MIDI + JSON.

纯 Python 依赖: numpy, scipy, librosa, soundfile, mido, av (可选, 用于解码), yt-dlp (可选, 用于 URL).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np

# 曲式分析 / 音乐鉴赏: 独立模块, 只消费本引擎已算出的中间量, 不重复解码音频.
# 缺少该文件时引擎其余功能照常工作.
try:
    import music_analysis as _ma
except ImportError:                                   # pragma: no cover
    try:
        from . import music_analysis as _ma            # 作为包导入时
    except ImportError:
        _ma = None

SR = 22050          # 分析采样率
HOP = 512           # 帧移 (23.2 ms @22050)
FRAME = 2048

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_FLAT_TO_SHARP = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#",
                  "Cb": "B", "Fb": "E"}


def _note_name_to_pc(name):
    """'F#' / 'Bb' -> 0..11."""
    name = name.strip()
    if len(name) >= 2 and name[:2] in _FLAT_TO_SHARP:
        name = _FLAT_TO_SHARP[name[:2]]
    else:
        name = name[0].upper() + (name[1:2] or "")
    return NOTE_NAMES.index(name)


MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11]
MINOR_SCALE = [0, 2, 3, 5, 7, 8, 10]        # 自然小调 (简谱以主音为 1)


# --------------------------------------------------------------------------
# 音频读取
# --------------------------------------------------------------------------
def _decode_av(path, sr=SR, mono=True):
    """用 PyAV 解码任意格式 (自带 ffmpeg 解码器, 无需系统 ffmpeg)."""
    import av

    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise RuntimeError("文件里没有音频流: %s" % path)
        stream = container.streams.audio[0]
        stream.thread_type = "AUTO"
        resampler = av.audio.resampler.AudioResampler(
            format="fltp", layout="mono" if mono else "stereo", rate=sr
        )
        chunks = []
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray())
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray())

    if not chunks:
        raise RuntimeError("PyAV 解码得到 0 帧: %s" % path)
    y = np.concatenate(chunks, axis=-1)
    if y.ndim > 1:
        y = y.mean(axis=0)
    return np.ascontiguousarray(y, dtype=np.float32)


def load_audio(path, sr=SR, mono=True):
    """优先 soundfile (无损/常见格式), 失败则 PyAV."""
    path = str(path)
    try:
        import soundfile as sf

        info = sf.info(path)
        y, file_sr = sf.read(path, dtype="float32", always_2d=True)
        if mono:
            y = y.mean(axis=1)
        if file_sr != sr:
            import librosa

            y = librosa.resample(y, orig_sr=file_sr, target_sr=sr, res_type="soxr_hq")
        return np.ascontiguousarray(y, dtype=np.float32), sr, float(info.duration)
    except Exception:
        pass

    y = _decode_av(path, sr=sr, mono=mono)
    return y, sr, len(y) / float(sr)


def download_audio(url, workdir):
    """用 yt-dlp 下载音频, 返回本地文件路径."""
    try:
        from yt_dlp import YoutubeDL
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("需要 yt-dlp 才能处理链接: %s" % exc)

    os.makedirs(workdir, exist_ok=True)
    tmpl = os.path.join(workdir, "source.%(ext)s")
    opts = {
        "outtmpl": tmpl,
        "format": "bestaudio/best",
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        "retries": 3,
        "socket_timeout": 30,
    }
    info = {}
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)

    path = None
    for name in os.listdir(workdir):
        if name.startswith("source."):
            path = os.path.join(workdir, name)
            break
    if path is None:
        raise RuntimeError("yt-dlp 下载后找不到文件")
    return path, {
        "title": info.get("title"),
        "uploader": info.get("uploader"),
        "duration": info.get("duration"),
        "webpage_url": info.get("webpage_url") or url,
        "id": info.get("id"),
    }


# --------------------------------------------------------------------------
# 基础分析: 速度 / 拍 / 调性
# --------------------------------------------------------------------------
def suppress_static(chroma, pct=10.0):
    """扣掉每个音级的"静态底噪", 突出随时间变化的内容 (默认 pct=5).

    整首歌持续存在的低频嗡鸣/电源哼声会在色度上表现为某些音级恒定的高值.
    取每个音级沿时间轴的低分位作为该音级的静态底, 减掉后重新归一化, 真正的
    和声变化就显现出来. pct=None 或 pct<=0 时原样返回(仅做归一化).

    实测: 对叠加 49Hz 嗡鸣的混音, pct=10 把完全一致率从 25% 拉回 88%,
    同时对干净混音与钢琴素材无回归.
    """
    C = np.maximum(np.asarray(chroma, dtype=float), 0.0)
    if pct is not None and C.shape[1] > 4:
        base = np.percentile(C, float(pct), axis=1, keepdims=True)
        C = np.maximum(C - base, 0.0)
    n = np.linalg.norm(C, axis=0, keepdims=True)
    n[n < 1e-9] = 1.0
    return C / n


def beat_novelty(M):
    """拍同步色度矩阵 M (12 x n) -> 每拍的"和声变化量"(相邻列距离)."""
    M = np.asarray(M, dtype=float)
    d = np.zeros(M.shape[1])
    if M.shape[1] > 1:
        d[1:] = np.linalg.norm(M[:, 1:] - M[:, :-1], axis=0)
    return d


def downbeat_from_novelty(M, bpb=4):
    """用"小节线上的和声变化总量最大"来定强拍相位.

    鼓点的 kick/snare 会让 onset 法偏向第 2/4 拍, 而和弦谱关心的是和弦在哪
    一拍换. 遍历 bpb 种相位, 取落在小节线上的变化量均值最大者.
    返回相位下标(第一个完整小节的起点在逐拍序列中的位置).
    """
    d = beat_novelty(M)
    if d.size < bpb * 2:
        return 0
    best, best_score = 0, -1.0
    for off in range(bpb):
        idx = np.arange(off, len(d), bpb)
        if idx.size < 2:
            continue
        s = float(d[idx].mean())
        if s > best_score:
            best, best_score = off, s
    return best


def onset_env(y, sr=SR):
    import librosa

    return librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP, aggregate=np.median)


def track_beats(y, sr=SR, bpm_hint=None):
    import librosa

    oenv = onset_env(y, sr)
    kwargs = dict(onset_envelope=oenv, sr=sr, hop_length=HOP, trim=False, tightness=100)
    if bpm_hint:
        kwargs["start_bpm"] = float(bpm_hint)
    tempo, beats = librosa.beat.beat_track(**kwargs)
    tempo = float(np.atleast_1d(tempo)[0])
    beats = np.asarray(beats, dtype=int)

    alt = float(np.atleast_1d(librosa.feature.tempo(
        onset_envelope=oenv, sr=sr, hop_length=HOP, aggregate=np.median))[0])
    return tempo, beats, oenv, alt


def beat_times(beats, sr=SR):
    import librosa

    return librosa.frames_to_time(beats, sr=sr, hop_length=HOP)


def estimate_tuning_hz(y, sr=SR):
    import librosa

    try:
        return float(librosa.estimate_tuning(y=y, sr=sr, hop_length=HOP))
    except Exception:
        return 0.0


def harmonic_component(y, sr=SR):
    import librosa

    harm, _perc = librosa.effects.hpss(y, kernel_size=31, margin=(1.0, 5.0))
    return harm


def chroma_of(y, sr=SR, tuning=0.0, use_cens=False):
    import librosa

    if use_cens:
        C = librosa.feature.chroma_cens(
            y=y, sr=sr, hop_length=HOP, tuning=tuning, norm=2, power=0.6
        )
    else:
        C = librosa.feature.chroma_cqt(
            y=y, sr=sr, hop_length=HOP, tuning=tuning, norm=2,
            fmin=librosa.note_to_hz("C2"), n_octaves=6,
        )
    C = np.asarray(C, dtype=np.float64)
    C = np.maximum(C, 0.0)
    norm = np.linalg.norm(C, axis=0, keepdims=True)
    norm[norm < 1e-9] = 1.0
    return C / norm



def chord_templates():
    """名称 -> (音级集合, 复杂度罚分)."""
    shapes = {
        "": [0, 4, 7],
        "m": [0, 3, 7],
        "7": [0, 4, 7, 10],
        "maj7": [0, 4, 7, 11],
        "m7": [0, 3, 7, 10],
        "dim": [0, 3, 6],
        "aug": [0, 4, 8],
        "sus4": [0, 5, 7],
        "sus2": [0, 2, 7],
        "6": [0, 4, 7, 9],
        "m6": [0, 3, 7, 9],
        "m7b5": [0, 3, 6, 10],
        "add9": [0, 2, 4, 7],
    }
    penalty = {
        "": 0.0, "m": 0.0,
        "7": 0.035, "m7": 0.035, "maj7": 0.05,
        "sus4": 0.05, "sus2": 0.06, "6": 0.06, "m6": 0.08,
        "dim": 0.07, "aug": 0.08, "m7b5": 0.09, "add9": 0.09,
    }
    out = []
    for suffix, intervals in shapes.items():
        for root in range(12):
            vec = np.zeros(12)
            for iv in intervals:
                vec[(root + iv) % 12] = 1.0
            # 根音与五音略加权
            vec[root] += 0.25
            vec[(root + 7) % 12] += 0.10
            vec /= np.linalg.norm(vec)
            out.append({
                "label": NOTE_NAMES[root] + suffix,
                "root": root,
                "suffix": suffix,
                "vec": vec,
                "penalty": penalty[suffix],
            })
    return out


def beat_sync(chroma, beats, keep_pickup=False):
    """把色度图按拍切分并取均值.

    返回 (M, bounds):
      M      shape (12, n_seg), 第 i 段是 bounds[i]..bounds[i+1] 的均值色度
      bounds shape (n_seg+1,)

    keep_pickup=True 时把首个拍点之前的音频也作为第 0 段保留(弱起), 这样
    M 的列数与整段音频对齐; False 则丢弃它, M 的列数 == len(beats).
    """
    n_frames = chroma.shape[1]
    beats = np.asarray(beats, dtype=int)
    if len(beats) == 0:
        return chroma[:, :1].copy(), np.array([0, n_frames])
    grid = list(beats)
    if keep_pickup and beats[0] > 0:
        grid = [0] + grid
    bounds = np.concatenate([np.asarray(grid, dtype=int), [n_frames]])
    bounds = np.clip(bounds, 0, n_frames)
    segs = []
    for i in range(len(bounds) - 1):
        a, b = int(bounds[i]), int(bounds[i + 1])
        if b <= a:
            b = min(a + 1, n_frames)
        segs.append(chroma[:, a:b].mean(axis=1))
    M = np.vstack(segs).T
    return M, bounds


def seg_frames_to_times(bounds, sr=SR):
    """分段起始帧号 -> 起始秒. bounds 形如 [b0, b1, ..., bN]; 返回长度 N."""
    import librosa

    return librosa.frames_to_time(bounds[:-1], sr=sr, hop_length=HOP)


def bass_chroma(y, sr=SR, tuning=0.0):
    import librosa

    C = librosa.feature.chroma_cqt(
        y=y, sr=sr, hop_length=HOP, tuning=tuning, norm=2,
        fmin=librosa.note_to_hz("C1"), n_octaves=3,
    )
    C = np.maximum(C, 0.0)
    n = np.linalg.norm(C, axis=0, keepdims=True)
    n[n < 1e-9] = 1.0
    return C / n


def _viterbi(scores, switch_pen=0.35):
    """HMM 平滑.

    scores: (n_states, n_frames), 数值尺度与 switch_pen 一致 (通常 0..1).
    switch_pen: 换和弦的代价; 新和弦得分需比当前高出该值才会切换.
    """
    n_states, n_frames = scores.shape
    if n_frames == 0:
        return np.zeros(0, dtype=np.int32)
    # 按帧中心化, 消除不同帧的整体能量差异
    S = scores - scores.mean(axis=0, keepdims=True)

    dp = np.full((n_states, n_frames), -1e18)
    bp = np.zeros((n_states, n_frames), dtype=np.int32)
    dp[:, 0] = S[:, 0]
    for t in range(1, n_frames):
        prev = dp[:, t - 1]
        best_prev = int(np.argmax(prev))
        best_val = prev[best_prev]
        for s in range(n_states):
            stay = prev[s]
            switch = best_val if best_prev == s else best_val - switch_pen
            if stay >= switch:
                dp[s, t] = stay + S[s, t]
                bp[s, t] = s
            else:
                dp[s, t] = switch + S[s, t]
                bp[s, t] = best_prev
    path = np.zeros(n_frames, dtype=np.int32)
    path[-1] = int(np.argmax(dp[:, -1]))
    for t in range(n_frames - 1, 0, -1):
        path[t - 1] = bp[path[t], t]
    return path


def recognize_chords(chroma_b, bass_b, templates, switch_pen=0.35):
    """chroma_b: (12, n_beats) 已归一化; bass_b: (12, n_beats)."""
    vecs = np.stack([t["vec"] for t in templates], axis=0)          # (S,12)
    pen = np.array([t["penalty"] for t in templates])
    scores = vecs @ chroma_b                                         # (S, n_beats)
    scores = scores - pen[:, None]
    path = _viterbi(scores, switch_pen=switch_pen)

    out = []
    for i, idx in enumerate(path):
        t = templates[int(idx)]
        bass_pc = int(np.argmax(bass_b[:, i])) if bass_b.shape[1] > i else t["root"]
        ln = t["label"]
        # 只在低音明显且与根音不同时输出转位
        bvec = bass_b[:, i]
        if bvec.sum() > 0:
            strength = float(bvec[bass_pc] / (bvec.max() + 1e-9))
        else:
            strength = 0.0
        if bass_pc != t["root"] and strength > 0.55 and (bass_pc - t["root"]) % 12 in (3, 4, 5, 7, 10, 2):
            ln = "%s/%s" % (ln, NOTE_NAMES[bass_pc])
        out.append({"label": ln, "root": t["root"], "suffix": t["suffix"],
                    "score": float(scores[int(idx), i])})
    return out


# 调性内和弦表: (相对根音, 性质) -> 权重
_DIATONIC_MAJOR = {
    (0, "maj"): 1.00, (0, "maj7"): 1.00, (0, "6"): 0.85, (0, "add9"): 0.85,
    (2, "min"): 0.88, (2, "m7"): 0.88,
    (4, "min"): 0.72, (4, "m7"): 0.72,
    (5, "maj"): 0.92, (5, "maj7"): 0.92, (5, "6"): 0.80, (5, "add9"): 0.80,
    (7, "maj"): 1.00, (7, "7"): 1.05, (7, "sus4"): 0.85, (7, "sus2"): 0.80,
    (7, "6"): 0.70,
    (9, "min"): 0.88, (9, "m7"): 0.88, (9, "m6"): 0.70,
    (11, "dim"): 0.55, (11, "m7b5"): 0.60,
}
# 小调 (自然 + 和声小调)
_DIATONIC_MINOR = {
    (0, "min"): 1.00, (0, "m7"): 1.00, (0, "m6"): 0.80, (0, "maj7"): 0.55,
    (2, "dim"): 0.60, (2, "m7b5"): 0.65,
    (3, "maj"): 0.88, (3, "maj7"): 0.88, (3, "7"): 0.45,
    (5, "min"): 0.88, (5, "m7"): 0.88,
    (7, "min"): 0.65, (7, "m7"): 0.65,
    (7, "maj"): 1.00, (7, "7"): 1.05,               # 和声小调 V
    (8, "maj"): 0.92, (8, "maj7"): 0.92,
    (10, "maj"): 0.88, (10, "7"): 0.60,
    (11, "dim"): 0.70, (11, "m7b5"): 0.65,          # 和声小调 vii°
}


def _quality_bucket(suffix):
    if suffix.startswith("m") and suffix not in ("maj7",):
        return "min" if suffix in ("m", "m7", "m6", "m9") else "dim"
    if suffix in ("dim", "m7b5"):
        return "dim"
    if suffix == "aug":
        return "aug"
    if suffix in ("sus4", "sus2"):
        return suffix
    return suffix if suffix in ("maj", "7", "maj7", "6", "add9") else "maj"


def detect_key_from_chords(chords, weights=None):
    """用和弦时值分布推断调性. 返回 (tonic, mode, score, 候选表)."""
    n = len(chords)
    if n == 0:
        return 0, "major", 0.0, []
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    scores = []
    for tonic in range(12):
        for mode, table in (("major", _DIATONIC_MAJOR), ("minor", _DIATONIC_MINOR)):
            s = 0.0
            for c, wt in zip(chords, w):
                rel = (c["root"] - tonic) % 12
                q = _quality_bucket(c["suffix"])
                s += wt * table.get((rel, q), -0.55)
            # 偏爱以主和弦结束 / 开始的曲子
            first = (chords[0]["root"] - tonic) % 12
            last = (chords[-1]["root"] - tonic) % 12
            if first == 0:
                s += 0.30 * w[0] if len(w) else 0.0
            if last == 0:
                s += 0.55 * (w[-1] if len(w) else 1.0)
            scores.append((s / (w.sum() + 1e-9), tonic, mode))
    scores.sort(reverse=True)
    best_s, tonic, mode = scores[0]
    return tonic, mode, float(best_s), [
        {"tonic": NOTE_NAMES[t], "mode": m, "score": round(s, 4)} for s, t, m in scores[:8]
    ]



def segment_sections(y, sr, beats, bpm, max_sections=8):
    import librosa

    total = len(y) / float(sr)
    if len(beats) < 8:
        return [{"label": "A", "start": 0.0, "end": total, "bars": 0, "energy": 1.0}]

    # 拍同步的 CENS 色度 + 每拍能量
    try:
        C = librosa.feature.chroma_cens(y=y, sr=sr, hop_length=HOP, norm=2)
        Csync, _ = beat_sync(C, beats)
    except Exception:
        Csync = None

    times = beat_times(beats, sr)
    bt = np.concatenate([times, [total]])
    n = len(bt) - 1
    if n < 4:
        return [{"label": "A", "start": 0.0, "end": total, "bars": n, "energy": 1.0}]

    beat_rms = []
    for i in range(n):
        s = int(bt[i] * sr)
        e = int(bt[i + 1] * sr)
        seg = y[s:e]
        beat_rms.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0)
    beat_rms = np.array(beat_rms)

    if Csync is None or Csync.shape[1] < n:
        F = beat_rms[None, :] * 0 + np.vstack([np.zeros((12, n)), beat_rms[None, :]])
    else:
        Cs = Csync[:, :n]
        F = np.vstack([Cs, beat_rms[:Cs.shape[1]][None, :]])

    F = F / (np.linalg.norm(F, axis=0, keepdims=True) + 1e-9)
    k = int(max(3, min(max_sections, round(n / 16.0) + 2)))
    k = min(k, n)
    try:
        from sklearn.cluster import AgglomerativeClustering

        labels = AgglomerativeClustering(n_clusters=k, metric="cosine",
                                         linkage="average").fit_predict(F.T)
    except Exception:
        labels = np.zeros(n, dtype=int)

    # 合并相邻同标签, 且过短段落并入前一段
    merged = []
    for i, lb in enumerate(labels):
        if merged and merged[-1][0] == lb:
            merged[-1][2] = i
        else:
            merged.append([int(lb), i, i])
    merged = [m for m in merged if (m[2] - m[1] + 1) >= 2 or len(merged) == 1]
    if not merged:
        merged = [[0, 0, n - 1]]

    # 按出现顺序重命名 A/B/C...
    order, name_of = [], {}
    for lb, _a, _b in merged:
        if lb not in name_of:
            name_of[lb] = chr(ord("A") + len(order))
            order.append(lb)

    out = []
    for lb, a, b in merged:
        st = float(bt[a])
        en = float(bt[min(b + 1, n)])
        seg_rms = beat_rms[a:b + 1]
        out.append({
            "label": name_of[lb],
            "start": round(st, 2),
            "end": round(en, 2),
            "bars": int(b - a + 1),
            "energy": round(float(np.mean(seg_rms) / (beat_rms.mean() + 1e-9)), 3),
        })
    return out


# --------------------------------------------------------------------------
# 主旋律 (简谱)
# --------------------------------------------------------------------------
def extract_f0(y_harm, sr=SR, fmin_midi=55, fmax_midi=88, bins_per_octave=36,
               jump_cost=0.6, register_center=72.0, register_sigma=9.0):
    """用谐波显著性 + Viterbi 连续跟踪估主旋律音高.

    返回 (f0_midi, conf, S, midis). f0 为逐帧 MIDI 音高 (float), conf 为 0..1.
    单纯的逐帧 argmax 会被伴奏抢走音高, 所以这里加了音高连续性约束
    (相邻帧移动越远, 代价越大) 与常用人声/主旋律音区先验.
    """
    import librosa

    fmin = float(librosa.midi_to_hz(fmin_midi))
    n_bins = int(round(bins_per_octave * (fmax_midi - fmin_midi) / 12.0))
    if n_bins < 2:
        n_bins = 2
    C = np.abs(librosa.cqt(y=y_harm, sr=sr, hop_length=HOP, fmin=fmin,
                           n_bins=n_bins, bins_per_octave=bins_per_octave))
    freqs = librosa.cqt_frequencies(n_bins=n_bins, fmin=fmin,
                                    bins_per_octave=bins_per_octave)
    S = librosa.salience(C, freqs=freqs, harmonics=[1, 2, 3, 4, 5],
                         weights=[1.0, 0.45, 0.28, 0.18, 0.12],
                         filter_peaks=True, fill_value=0.0)
    S = np.nan_to_num(np.asarray(S, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    S = np.maximum(S, 0.0)
    midis = librosa.hz_to_midi(freqs)

    # 音区先验 + 逐帧归一化
    w = np.exp(-0.5 * ((midis - register_center) / register_sigma) ** 2)
    S = S * w[:, None]
    fr_max = S.max(axis=0, keepdims=True)
    Sn = S / np.where(fr_max < 1e-12, 1.0, fr_max)

    n_states, n_frames = Sn.shape
    if n_frames < 2:
        idx = np.argmax(Sn, axis=0) if n_frames else np.zeros(0, dtype=int)
        return midis[idx], Sn[idx, np.arange(n_frames)], S, midis

    step = 12.0 / bins_per_octave
    bins = np.arange(n_states)
    dist = np.abs(np.subtract.outer(bins, bins)) * step          # [s, i]
    cost = jump_cost * np.minimum(dist, 7.0) / 7.0

    dp = Sn[:, 0].copy()
    bp = np.zeros((n_states, n_frames), dtype=np.int32)
    for t in range(1, n_frames):
        v = dp[None, :] - cost                                   # [s, i]
        k = np.argmax(v, axis=1)
        dp = v[np.arange(n_states), k] + Sn[:, t]
        bp[:, t] = k

    path = np.zeros(n_frames, dtype=np.int32)
    path[-1] = int(np.argmax(dp))
    for t in range(n_frames - 1, 0, -1):
        path[t - 1] = bp[path[t], t]

    f0 = midis[path].astype(np.float64)
    conf = Sn[path, np.arange(n_frames)]

    # 抛物线插值细化
    try:
        kk = path
        ok = (kk > 0) & (kk < n_states - 1)
        a = Sn[kk - 1, np.arange(n_frames)]
        b = Sn[kk, np.arange(n_frames)]
        c = Sn[kk + 1, np.arange(n_frames)]
        den = (a - 2 * b + c)
        delta = np.where(np.abs(den) > 1e-12, 0.5 * (a - c) / np.where(np.abs(den) > 1e-12, den, 1.0), 0.0)
        delta = np.clip(delta, -0.5, 0.5)
        f0 = f0 + np.where(ok, delta * step, 0.0)
    except Exception:
        pass

    return f0, conf, S, midis


def smooth_f0(f0, conf, win=5, min_conf=0.06):
    med = np.copy(f0)
    k = win // 2
    for i in range(len(f0)):
        a, b = max(0, i - k), min(len(f0), i + k + 1)
        vals = f0[a:b][conf[a:b] >= min_conf]
        if len(vals) == 0:
            med[i] = np.nan
        else:
            med[i] = float(np.median(vals))
    return med


def f0_to_notes(f0, conf, sr=SR, bpm=120.0, min_conf=0.06,
                min_dur=0.09, grid=0.25, gap_merge=0.09):
    """把音高轨迹转成音符事件 (量化到 grid 拍)."""
    spb = 60.0 / max(bpm, 1e-6)
    hop_t = HOP / float(sr)
    n = len(f0)
    voiced = np.array([(not math.isnan(f0[i])) and conf[i] >= min_conf for i in range(n)])

    events = []
    i = 0
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and voiced[j + 1] and abs(f0[j + 1] - f0[i]) < 0.6:
            j += 1
        seg = f0[i:j + 1]
        midi = float(np.median(seg))
        events.append({"i0": i, "i1": j, "midi": midi})
        i = j + 1

    # 合并小间隙的同音
    merged = []
    for ev in events:
        if merged:
            prev = merged[-1]
            gap = (ev["i0"] - prev["i1"]) * hop_t
            if gap <= gap_merge and abs(ev["midi"] - prev["midi"]) < 0.6:
                tot = (prev["i1"] - prev["i0"] + 1) + (ev["i1"] - ev["i0"] + 1)
                prev["midi"] = (prev["midi"] * (prev["i1"] - prev["i0"] + 1) +
                                ev["midi"] * (ev["i1"] - ev["i0"] + 1)) / tot
                prev["i1"] = ev["i1"]
                continue
        merged.append(dict(ev))

    notes = []
    for ev in merged:
        dur = (ev["i1"] - ev["i0"] + 1) * hop_t
        if dur < min_dur:
            continue
        start_t = ev["i0"] * hop_t
        start_q = round(start_t / (spb * grid)) * (spb * grid)
        dur_q = max(grid * spb, round(dur / (spb * grid)) * (spb * grid))
        midi = int(round(ev["midi"]))
        notes.append({
            "start": round(start_q, 4),
            "dur": round(dur_q, 4),
            "midi": midi,
            "name": "%s%d" % (NOTE_NAMES[midi % 12], midi // 12 - 1),
            "start_beat": round(start_q / spb, 3),
            "dur_beats": round(dur_q / spb, 3),
        })
    notes.sort(key=lambda x: x["start"])
    return notes


# --------------------------------------------------------------------------
# 简谱渲染
# --------------------------------------------------------------------------
def _degree_table(tonic_pc, mode):
    """12 个相对音级 -> (度数, 变音记号)."""
    scale = MAJOR_SCALE if mode == "major" else MINOR_SCALE
    tbl = {}
    for rel in range(12):
        if rel in scale:
            tbl[rel] = (scale.index(rel) + 1, "")
            continue
        # 优先升号 (rel-1 在音阶内), 否则降号
        if (rel - 1) % 12 in scale:
            tbl[rel] = (scale.index((rel - 1) % 12) + 1, "#")
        elif (rel + 1) % 12 in scale:
            tbl[rel] = (scale.index((rel + 1) % 12) + 1, "b")
        else:
            tbl[rel] = (0, "?")
    return tbl


def _dur_marks(dur_beats):
    """返回 (记号, 拖音横线数)."""
    q = max(0.25, round(dur_beats / 0.25) * 0.25)
    if q < 1.0:
        if q == 0.25:
            return "=", 0
        if q == 0.5:
            return "_", 0
        return "._", 0
    extra = int(q) - 1
    dot = "." if abs(q - int(q) - 0.5) < 1e-6 else ""
    return dot, extra


def notes_to_jianpu(notes, tonic_pc, mode, bpm, beats_per_bar=4, bars_per_line=8):
    tbl = _degree_table(tonic_pc, mode)
    base_midi = tonic_pc + 60          # 1 = 主音 (中央 C 所在八度)
    spb = 60.0 / max(bpm, 1e-6)
    total_beats = 0.0
    if notes:
        last = max(n["start"] + n["dur"] for n in notes)
        total_beats = last / spb
    n_bars = max(1, int(math.ceil((total_beats + 1e-6) / beats_per_bar)))

    bars = [[] for _ in range(n_bars)]
    for n in notes:
        beat = n["start"] / spb
        bar = int(beat // beats_per_bar)
        if bar >= n_bars:
            bar = n_bars - 1
        rel = (n["midi"] - tonic_pc) % 12
        deg, acc = tbl.get(rel, (0, "?"))
        octs = (n["midi"] - base_midi) // 12
        o = abs(int(octs))
        mark = "'" * o if octs > 0 else ("," * o if octs < 0 else "")
        dmark, extra = _dur_marks(n["dur"] / spb)
        sym = "%s%s%s%s" % (acc, deg if deg else "?", mark, dmark)
        sym += " -" * extra
        bars[bar].append({"beat": round(beat - bar * beats_per_bar, 3), "sym": sym,
                          "midi": n["midi"], "deg": "%s%s" % (acc, deg)})

    lines = []
    for i in range(0, n_bars, bars_per_line):
        chunk = bars[i:i + bars_per_line]
        line = " | ".join(" ".join(b["sym"] for b in bb) if bb else "0" for bb in chunk)
        lines.append("(%d) %s |" % (i + 1, line))
    return lines, bars


def render_jianpu(title, meta, notes, tonic_pc, mode, bpm, beats_per_bar=4):
    tonic_name = NOTE_NAMES[tonic_pc]
    mode_cn = "大调" if mode == "major" else "小调"
    out = []
    out.append("简谱 · %s" % title)
    out.append("=" * 46)
    out.append("来源: %s" % meta.get("source", "-"))
    out.append("时长: %s   BPM: %s   调性: %s %s (1 = %s)" %
               (fmt_time(meta.get("duration", 0)), fmt_bpm(bpm), tonic_name,
                mode_cn, tonic_name))
    out.append("拍号: %d/4 (推定)" % beats_per_bar)
    out.append("")
    out.append("符号说明: 1-7 为音级; # / b 为变化音; ' 高八度, , 低八度;")
    out.append("          '=' 十六分音符, '_' 八分音符, 无记号 四分音符, '.' 附点,")
    out.append("          '-' 延长一拍, '0' 休止.")
    out.append("")
    if not notes:
        out.append("(未检测到可信的主旋律音符 — 可尝试 --melody-min-conf 调低阈值)")
        return "\n".join(out), []

    lines, bars = notes_to_jianpu(notes, tonic_pc, mode, bpm, beats_per_bar)
    out.append("【主旋律】")
    out.extend(lines)
    out.append("")
    out.append("【音符明细】")
    out.append("起拍    时长(拍)  音高      音名    简谱")
    spb = 60.0 / max(bpm, 1e-6)
    tbl = _degree_table(tonic_pc, mode)
    for n in notes:
        rel = (n["midi"] - tonic_pc) % 12
        deg, acc = tbl.get(rel, (0, "?"))
        octs = (n["midi"] - (tonic_pc + 60)) // 12
        mark = "'" * int(octs) if octs > 0 else ("," * int(-octs) if octs < 0 else "")
        out.append("%-7.2f %-9.2f %-9d %-7s %s%s%s" %
                   (n["start"] / spb, n["dur"] / spb, n["midi"], n["name"],
                    acc, deg if deg else "?", mark))
    return "\n".join(out), bars


# --------------------------------------------------------------------------
# 文本渲染 (和弦谱)
# --------------------------------------------------------------------------
def fmt_time(sec):
    if sec is None:
        return "-"
    sec = float(sec)
    m = int(sec // 60)
    s = sec - m * 60
    return "%d:%04.1f" % (m, s)


def fmt_bpm(bpm):
    return "%.1f" % bpm if bpm else "-"


def bar_table(chords, beats_per_bar=4, downbeat=0):
    """把逐拍和弦聚成小节. chords[i] 必须带 'time' 字段.

    downbeat 是"第一个完整小节的起点"在逐拍序列里的下标. 若 downbeat > 0,
    说明音频开头有一段不足一小节的弱起, 它单独作为第 1 小节输出(与乐谱的
    弱起记法一致), 之后每 beats_per_bar 拍一小节.
    """
    bars = []
    n = len(chords)
    if n == 0:
        return bars

    def _emit(i, j, idx):
        st = float(chords[i]["time"])
        if j < n:
            en = float(chords[j]["time"])
        else:
            if n > 1:
                en = float(chords[-1]["time"]) + (float(chords[-1]["time"]) - float(chords[-2]["time"]))
            else:
                en = st + 0.5
        labels = []
        for k in range(i, j):
            if chords[k]["label"] not in labels:
                labels.append(chords[k]["label"])
        bars.append({"bar": idx, "start": st, "end": float(en), "chords": labels})

    idx = 1
    i = 0
    if downbeat and downbeat < n:
        _emit(0, downbeat, idx)
        idx += 1
        i = downbeat
    while i < n:
        _emit(i, min(i + beats_per_bar, n), idx)
        i += beats_per_bar
        idx += 1
    return bars


def render_chords(title, meta, chords, bpm, key_info, sections,
                  beats_per_bar=4, downbeat=0):
    tonic_pc, mode, conf, cands = key_info
    out = []
    out.append("和弦谱 · %s" % title)
    out.append("=" * 46)
    out.append("来源: %s" % meta.get("source", "-"))
    out.append("时长: %s   BPM: %s" % (fmt_time(meta.get("duration", 0)), fmt_bpm(bpm)))
    out.append("调性: %s %s (置信度 %.2f, 1 = %s)" %
               (NOTE_NAMES[tonic_pc], "大调" if mode == "major" else "小调",
                conf, NOTE_NAMES[tonic_pc]))
    out.append("拍号: %d/4 (推定, 弱起 %d 拍)" % (beats_per_bar, downbeat))
    out.append("")
    out.append("【调性候选 (由和弦进行推断)】")
    for c in cands[:4]:
        out.append("  %-4s %-6s %.4f" % (c["tonic"], c["mode"], c["score"]))
    out.append("")
    if sections:
        out.append("【曲式结构】")
        out.append("段落  起始     结束     小节数  相对能量")
        for s in sections:
            out.append("%-5s %-8s %-8s %-7d %s" %
                       (s["label"], fmt_time(s["start"]), fmt_time(s["end"]),
                        s["bars"], s.get("energy", "-")))
        out.append("")
    out.append("【和弦时间轴 (每拍)】")
    for c in chords:
        out.append("%-8s %s" % (fmt_time(c["time"]), c["label"]))
    out.append("")

    bars = bar_table(chords, beats_per_bar, downbeat)
    out.append("【和弦 per 小节】")
    out.append("小节   时间      和弦")
    for b in bars:
        out.append("%-6d %-9s %s" % (b["bar"], fmt_time(b["start"]), " ".join(b["chords"])))
    out.append("")
    out.append("【和弦进行速查 (每小节, 两小节一行)】")
    # 简化和弦: 去掉七度等色彩
    simple_bars = []
    for b in bars:
        base = []
        for lab in b["chords"]:
            m = re.match(r"^([A-G]#?)(.*)$", lab)
            if not m:
                base.append(lab)
                continue
            root, suf = m.group(1), m.group(2)
            slash = ""
            if "/" in suf:
                suf, slash_note = suf.split("/", 1)
                slash = "/" + slash_note
            core = {"": "", "m": "m", "m7": "m", "m6": "m", "m7b5": "dim",
                    "7": "", "maj7": "", "6": "", "dim": "dim", "aug": "aug",
                    "sus4": "sus4", "sus2": "sus2", "add9": ""}.get(suf, "")
            base.append(root + core + slash)
        simple_bars.append(" ".join(dict.fromkeys(base)))
    for i in range(0, len(simple_bars), 2):
        pair = simple_bars[i:i + 2]
        out.append("  %4d | %-14s | %-14s |" %
                   (i + 1, pair[0] if pair else "", pair[1] if len(pair) > 1 else ""))
    out.append("")
    out.append("【和弦统计】")
    from collections import Counter

    cnt = Counter(c["label"] for c in chords)
    tot = sum(cnt.values()) or 1
    for lab, c in cnt.most_common(18):
        out.append("  %-10s %4d 拍  %5.1f%%" % (lab, c, 100.0 * c / tot))
    return "\n".join(out), bars


# --------------------------------------------------------------------------
# MIDI
# --------------------------------------------------------------------------
def write_midi(path, notes, bars, bpm, tonic_pc, mode, beats_per_bar=4):
    import mido

    mid = mido.MidiFile(ticks_per_beat=480)
    tpb = 480
    meta = mido.MidiTrack()
    mid.tracks.append(meta)
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    key_names = ["C", "G", "D", "A", "E", "B", "F#", "Db", "Ab", "Eb", "Bb", "F"]
    if mode == "minor":
        key_names = ["Am", "Em", "Bm", "F#m", "C#m", "G#m", "D#m", "Bbm", "Fm",
                     "Cm", "Gm", "Dm"]
    meta.append(mido.MetaMessage("key_signature", key=key_names[tonic_pc], time=0))

    mel = mido.MidiTrack()
    mid.tracks.append(mel)
    mel.append(mido.MetaMessage("track_name", name="melody", time=0))
    events = []
    for n in notes:
        events.append((n["start"], 1, n["midi"]))
        events.append((n["start"] + n["dur"], 0, n["midi"]))
    events.sort(key=lambda e: (e[0], e[1]))
    last = 0.0
    for t, kind, midi_n in events:
        dt = int(round((t - last) * tpb / (60.0 / bpm)))
        dt = max(0, dt)
        last = t
        mel.append(mido.Message("note_on" if kind else "note_off",
                                note=int(midi_n), velocity=84, time=dt))

    ch = mido.MidiTrack()
    mid.tracks.append(ch)
    ch.append(mido.MetaMessage("track_name", name="chords", time=0))
    ev = []
    shapes = {"": [0, 4, 7], "m": [0, 3, 7], "7": [0, 4, 7, 10], "maj7": [0, 4, 7, 11],
              "m7": [0, 3, 7, 10], "dim": [0, 3, 6], "aug": [0, 4, 8],
              "sus4": [0, 5, 7], "sus2": [0, 2, 7], "6": [0, 4, 7, 9],
              "m6": [0, 3, 7, 9], "m7b5": [0, 3, 6, 10], "add9": [0, 2, 4, 7]}
    for b in bars:
        st = b["start"]
        en = max(b["end"], b["start"] + 0.1)
        lab = b["chords"][0] if b["chords"] else None
        if not lab:
            continue
        m = re.match(r"^([A-G]#?)(.*)$", lab)
        if not m:
            continue
        root = NOTE_NAMES.index(m.group(1))
        suf = m.group(2)
        bass = None
        if "/" in suf:
            suf, bnote = suf.split("/", 1)
            if bnote in NOTE_NAMES:
                bass = NOTE_NAMES.index(bnote)
        ivs = shapes.get(suf, [0, 4, 7])
        pitches = sorted({48 + root + iv for iv in ivs})
        if bass is not None:
            pitches = sorted(set(pitches) | {36 + bass})
        for p in pitches:
            ev.append((st, 1, p))
            ev.append((en, 0, p))
    ev.sort(key=lambda e: (e[0], e[1]))
    last = 0.0
    for t, kind, p in ev:
        dt = int(round((t - last) * tpb / (60.0 / bpm)))
        dt = max(0, dt)
        last = t
        ch.append(mido.Message("note_on" if kind else "note_off", note=int(p),
                               velocity=70, time=dt))
    mid.save(path)
    return path


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def downbeat_offset(oenv, beats, bpb=4):
    """用每拍起始处的 onset 强度之和估计弱起拍数."""
    if len(beats) < bpb * 2:
        return 0
    vals = []
    for i in range(len(beats)):
        a = int(beats[i])
        b = int(beats[i + 1]) if i + 1 < len(beats) else min(a + 1, len(oenv) - 1)
        vals.append(float(oenv[a:b].max()) if b > a else 0.0)
    vals = np.array(vals)
    best, best_score = 0, -1
    for off in range(bpb):
        idx = np.arange(off, len(vals), bpb)
        if len(idx) < 2:
            continue
        s = float(vals[idx].mean())
        if s > best_score:
            best, best_score = off, s
    return best


def analyze(path_or_url, outdir=None, title=None, bpm_hint=None,
            key_hint=None, beats_per_bar=4, max_duration=None,
            progress=None, melody_min_conf=0.06, static_pct=5.0,
            max_sections=12):
    t0 = time.time()
    def say(msg):
        if progress:
            progress(msg)

    meta = {"source": str(path_or_url)}
    workdir = tempfile.mkdtemp(prefix="sheet_")
    local = str(path_or_url)
    if re.match(r"^https?://", str(path_or_url)):
        say("下载音频 ...")
        local, info = download_audio(str(path_or_url), workdir)
        meta.update({k: v for k, v in info.items() if v is not None})
        meta["local_file"] = local

    # Resolved after the download so that "beside the audio file" means the
    # caller's own directory for a local file, instead of the current working
    # directory of whatever process happens to be hosting this engine. A link
    # has no directory of its own, so it falls back to the caller's cwd rather
    # than the throwaway download directory the engine is about to forget.
    if not outdir:
        outdir = (os.path.join(os.getcwd(), "sheet_out")
                  if re.match(r"^https?://", str(path_or_url))
                  else os.path.join(os.path.dirname(os.path.abspath(local)), "sheet_out"))
    os.makedirs(outdir, exist_ok=True)

    say("解码音频 ...")
    y, sr, dur = load_audio(local, sr=SR)
    if max_duration and dur > max_duration:
        y = y[:int(max_duration * sr)]
        dur = len(y) / float(sr)
    meta["duration"] = round(float(dur), 2)
    if title is None:
        title = meta.get("title") or os.path.splitext(os.path.basename(local))[0]

    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0:
        y = y / peak * 0.9

    say("估计速度与节拍 ...")
    tempo, beats, oenv, tempo_alt = track_beats(y, sr, bpm_hint)
    bpm = float(bpm_hint) if bpm_hint else tempo
    if len(beats) < 4:
        # 退化: 用固定网格
        spb = 60.0 / max(bpm, 1e-6)
        n = int(dur / spb)
        beats = np.array([int(round(t * sr / HOP)) for t in
                          np.arange(0, n) * spb], dtype=int)

    say("分离谐波 / 计算色度 ...")
    harm = harmonic_component(y, sr)
    tuning = estimate_tuning_hz(y, sr)

    C = suppress_static(chroma_of(harm, sr, tuning=tuning), static_pct)
    B = suppress_static(bass_chroma(harm, sr, tuning=tuning), static_pct)

    say("识别和弦 ...")
    M, bounds = beat_sync(C, beats)
    Mb, _ = beat_sync(B, beats)
    seg_times = seg_frames_to_times(bounds, sr)
    templates = chord_templates()
    chords = recognize_chords(M, Mb, templates)
    for c, t in zip(chords, seg_times):
        c["time"] = float(t)

    say("推断调性 ...")
    # 调性由和弦进行推断(原始色度法把五度音当主音, 已弃用)
    tonic_pc, mode, kconf, kcands = detect_key_from_chords(chords)
    key_info = (tonic_pc, mode, kconf, kcands)
    if key_hint:
        try:
            kh = key_hint.strip()
            mm = re.match(r"^([A-Ga-g])([#b]?)(m?)$", kh)
            if mm:
                pc = _note_name_to_pc(mm.group(1).upper() + mm.group(2))
                tonic_pc, mode = pc, ("minor" if mm.group(3) else "major")
                key_info = (tonic_pc, mode, kconf, kcands)
        except Exception:
            pass

    say("分析曲式 ...")
    sections = segment_sections(y, sr, beats, bpm)

    say("提取主旋律 ...")
    f0, conf, _S, _m = extract_f0(harm, sr)
    f0s = smooth_f0(f0, conf, win=5, min_conf=melody_min_conf)
    notes = f0_to_notes(f0s, conf, sr=sr, bpm=bpm, min_conf=melody_min_conf)

    # 强拍相位: 由和弦变化量决定(比 onset 强度更贴合和弦谱)
    downbeat = downbeat_from_novelty(M, beats_per_bar)
    if downbeat <= 0:
        downbeat = downbeat_offset(oenv, beats, beats_per_bar) or 0

    bars_all = bar_table(chords, beats_per_bar, downbeat)

    # 曲式分析 / 音乐鉴赏: 用同一批中间量做, 不重复解码.
    # 它同时给出比旧 segment_sections 更可靠的段落划分, 因此优先采用.
    form = None
    sections = None
    if _ma is not None:
        try:
            form = _ma.analyze_music(
                y=y, harm=harm, M=M, oenv=oenv, beats=beats, sr=sr, bpm=bpm,
                beats_per_bar=beats_per_bar, downbeat=downbeat, chords=chords,
                bars=bars_all, key_info=key_info, notes=notes,
                duration=meta.get("duration", 0.0), max_sections=max_sections)
            sections = form.get("sections") or None
        except Exception as e:                        # 曲式分析失败不影响扒谱主流程
            form = None
            say("曲式分析跳过 (%s)" % e)
    if not sections:
        say("分析曲式 (基础模式) ...")
        sections = segment_sections(y, sr, beats, bpm)

    say("生成输出 ...")
    slug = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", str(title)).strip("_")[:60] or "sheet"
    files = {}

    chord_text, bars = render_chords(title, meta, chords, bpm, key_info,
                                     sections, beats_per_bar, downbeat)
    p = os.path.join(outdir, slug + ".chords.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write(chord_text + "\n")
    files["chords"] = p

    jp_text, jp_bars = render_jianpu(title, meta, notes, tonic_pc, mode, bpm, beats_per_bar)
    p = os.path.join(outdir, slug + ".jianpu.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write(jp_text + "\n")
    files["jianpu"] = p

    p = os.path.join(outdir, slug + ".mid")
    write_midi(p, notes, bars, bpm, tonic_pc, mode, beats_per_bar)
    files["midi"] = p

    # 曲式分析 / 音乐鉴赏报告 (两个独立 txt, 便于直接阅读与分享)
    form_text = appreciation_text = None
    if form is not None:
        form_text = _ma.render_form(title, meta, form)
        p = os.path.join(outdir, slug + ".form.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write(form_text + "\n")
        files["form"] = p

        appreciation_text = _ma.render_appreciation(title, meta, form)
        p = os.path.join(outdir, slug + ".appreciation.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write(appreciation_text + "\n")
        files["appreciation"] = p

    data = {
        "title": title,
        "meta": meta,
        "bpm": round(bpm, 2),
        "tempo_alt": round(tempo_alt, 2),
        "key": {"tonic": NOTE_NAMES[tonic_pc], "mode": mode,
                "confidence": round(kconf, 4), "candidates": kcands},
        "beats_per_bar": beats_per_bar,
        "downbeat_offset": downbeat,
        "beat_times": [round(float(t), 3) for t in beat_times(beats, sr)],
        "chords": [{"time": round(float(c.get("time", 0.0)), 3),
                    "label": c["label"], "root": c["root"], "suffix": c["suffix"]}
                   for c in chords],
        "bars": [{"bar": b["bar"], "start": round(b["start"], 3),
                  "end": round(b["end"], 3), "chords": b["chords"]} for b in bars],
        "sections": sections,
        "tuning_cents": round(float(tuning) * 100, 1),
        "melody": notes,
        "notes_count": len(notes),
        "chord_count": len(chords),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if form is not None:
        data["form"] = form
        data["form_summary"] = _ma.summarize(form)
    p = os.path.join(outdir, slug + ".json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    files["json"] = p

    return {"title": title, "files": files, "data": data, "chord_text": chord_text,
            "jianpu_text": jp_text, "form_text": form_text,
            "appreciation_text": appreciation_text,
            "form": form, "elapsed": round(time.time() - t0, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="扒谱引擎: 音频 -> 和弦 + 简谱 + MIDI")
    ap.add_argument("source", help="音频文件路径或 URL")
    ap.add_argument("--outdir", "-o", default=None)
    ap.add_argument("--title", default=None)
    ap.add_argument("--bpm", type=float, default=None)
    ap.add_argument("--key", default=None, help="调性提示, 如 G / Am / F#m")
    ap.add_argument("--beats-per-bar", type=int, default=4)
    ap.add_argument("--max-duration", type=float, default=None)
    ap.add_argument("--melody-min-conf", type=float, default=0.06)
    ap.add_argument("--static-pct", type=float, default=5.0,
                    help="逐音级静态底噪扣减的分位数 (0 关闭, 默认 5)")
    ap.add_argument("--max-sections", type=int, default=12,
                    help="曲式分析最多切多少段 (默认 12)")
    ap.add_argument("--json", action="store_true", help="把摘要 JSON 打到 stdout")
    ap.add_argument("--json-out", default=None,
                    help="把摘要 JSON 写入指定文件 (避免与下载器输出混流)")
    args = ap.parse_args(argv)

    def prog(m):
        print("[sheet] %s" % m, file=sys.stderr, flush=True)

    res = analyze(args.source, outdir=args.outdir, title=args.title,
                  bpm_hint=args.bpm, key_hint=args.key,
                  beats_per_bar=args.beats_per_bar, max_duration=args.max_duration,
                  progress=prog, melody_min_conf=args.melody_min_conf,
                  static_pct=args.static_pct, max_sections=args.max_sections)

    if args.json or args.json_out:
        d = res["data"]
        ki = d["key"]
        summary = {
            "title": res["title"],
            "bpm": d["bpm"],
            "key": "%s %s" % (ki["tonic"], ki["mode"]),
            "keyConfidence": ki["confidence"],
            "duration": fmt_time(d["meta"].get("duration", 0)),
            "beatsPerBar": d["beats_per_bar"],
            "pickupBeats": d["downbeat_offset"],
            "sections": len(d["sections"]),
            "chords": d["chord_count"],
            "notes": d["notes_count"],
            "elapsed": res["elapsed"],
            "files": res["files"],
            "chordChart": res["chord_text"],
            "jianpu": res["jianpu_text"],
        }
        if res.get("form") is not None:
            summary["form"] = _ma.summarize(res["form"])
            summary["formText"] = res["form_text"]
            summary["appreciation"] = res["appreciation_text"]
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False)
        if args.json:
            print(json.dumps(summary, ensure_ascii=False, indent=1))
    else:
        print(res["chord_text"])
        print()
        print(res["jianpu_text"])
        if res.get("form_text"):
            print()
            print(res["form_text"])
            print()
            print(res["appreciation_text"])
        print()
        for k, v in res["files"].items():
            print("%-12s %s" % (k, v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
