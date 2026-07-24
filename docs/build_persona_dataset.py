#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_persona_dataset.py — 把 docs/ 下的角色人格语料切分成可投喂给 Qwen-4B
训练的数据集（GRPO/SFT 通用），格式对齐 biomemory 项目。

设计思路（借鉴 biomemory 的 scripts/convert_benchmarks.py + split_and_save）：
  原始角色语料 (*.txt)
      → 解析成角色发言列表 (DialogueParser 三格式规则)
      → 每条发言构造 (prompt, answer) 训练样本
      → 去重 + 按角色(source)分层 + 70/15/15 切 train/val/test
      → 写出 JSONL

输出样本 schema（与 biomemory 完全兼容，多余字段训练端会忽略）：
  {
    "prompt":    "<自包含的角色扮演指令：人设 + 用户/情景 turn>",
    "answer":    "<角色本人的台词，作为参考回复 / reward ground-truth>",
    "tools":     [],                       # 人格任务不用工具，占位保持格式一致
    "task":      "persona_roleplay",
    "source":    "firefly",                # 角色 key，用于分层切分（训练端忽略）
    "character": "流萤",                    # 展示名（元数据）
    "context":   "<用户/情景 turn 原文，便于换模板>"  # 元数据
  }

与 biomemory 的字段映射：
  prompt   ← 已内嵌人设，可直接用 alpaca/chatml 模板透传；
             也可只取 context 字段配合自定义 persona 模板（见 data_utils）。
  answer   ← 角色原句，对应 reward 的 correctness / 风格相似度 ground-truth。
  tools    ← [] （persona 任务无工具 reward）。

不依赖任何 LLM / 网络，纯规则、确定性（固定 seed）。技术文档 (*.md) 会被跳过。

用法：
  python docs/build_persona_dataset.py
  python docs/build_persona_dataset.py --input-dir docs --out-dir docs/dataset \
         --ratios 0.7 0.15 0.15 --min-chars 3 --seed 42
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ── 角色 key → preset 别名（用于自动关联 presets/ 下的人格画像）──────────────
PRESET_ALIASES: Dict[str, List[str]] = {
    "firefly": ["流萤", "liuying", "firefly", "萨姆"],
    "alysia":  ["爱莉希雅", "alysia", "elysia"],
}

# ── 角色 key → 中文展示名（无 preset 时的回退）────────────────────────────
DISPLAY_NAMES: Dict[str, str] = {
    "firefly": "流萤",
    "alysia":  "爱莉希雅",
}

# 句末标点（用于上下文/回复切分）
_SENT_END = "。！？!?…～~"
_SENT_SPLIT_RE = re.compile(r"(?<=[" + re.escape(_SENT_END) + r"])")

# 命名对话：  角色名: 内容   /   角色名：内容
_NAMED_RE = re.compile(r"^\s*[^\s:：]{1,12}[:：]\s*(?P<body>.+)$")
# 引号对话：「...」/『...』/“...”
_QUOTE_RE = re.compile(r"[「『“](?P<body>[^」』”]+)[」』”]")
# 纯旁白/舞台提示（整行被括号包裹）
_NARRATION_RE = re.compile(r"^\s*[（(【\[].*[)）】\]]\s*$")


# ════════════════════════════════════════════════════════════════════════
#  人设加载
# ════════════════════════════════════════════════════════════════════════
def find_preset(source_key: str, presets_dir: Path) -> Optional[dict]:
    """在 presets/ 下按别名查找匹配的人格画像 JSON。找不到返回 None。"""
    if not presets_dir.is_dir():
        return None
    aliases = PRESET_ALIASES.get(source_key, [source_key])

    candidates: List[Path] = list(presets_dir.glob("*.json"))
    candidates += list(presets_dir.glob("*/profile.json"))
    for path in candidates:
        hay = path.name.lower()
        # 也读一眼内容里的 source_summary / name，提升命中率
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        blob = (hay + " " + str(data.get("name", "")) +
                " " + str(data.get("source_summary", ""))).lower()
        if any(a.lower() in blob for a in aliases):
            return data
    return None


def build_persona_block(source_key: str, presets_dir: Path) -> Tuple[str, str]:
    """构造人设文本块。返回 (display_name, persona_block)。

    优先用 presets/ 里的真实画像；没有则用最小人设桩。
    """
    display = DISPLAY_NAMES.get(source_key, source_key)
    preset = find_preset(source_key, presets_dir)

    if preset:
        prof = preset.get("character_profile") or {}
        display = prof.get("display_name") or display
        traits = prof.get("core_traits") or []
        style = prof.get("speech_style") or ""
        phrases = prof.get("common_phrases") or []
        background = prof.get("background") or ""
        blocks = preset.get("system_prompt_blocks") or {}
        identity = blocks.get("identity") or ""
        speech_rules = blocks.get("speech_rules") or ""

        lines = [f"你现在扮演「{display}」。"]
        if identity:
            lines.append(identity.strip())
        elif background:
            lines.append(f"背景：{background.strip()}")
        if traits:
            lines.append("核心性格：" + "、".join(traits))
        if style:
            lines.append("说话风格：" + style.strip())
        if speech_rules:
            lines.append("说话规则：\n" + speech_rules.strip())
        if phrases:
            lines.append("口头禅：" + " / ".join(phrases[:8]))
        return display, "\n".join(lines)

    # ── 回退：最小人设桩（无 preset）──
    stub = (
        f"你现在扮演「{display}」。请始终以第一人称、保持该角色一贯的语气、"
        f"用词习惯和情绪基调说话，不要跳出角色，不要解释你是 AI。"
    )
    return display, stub


# ════════════════════════════════════════════════════════════════════════
#  语料解析（DialogueParser 三格式）
# ════════════════════════════════════════════════════════════════════════
def parse_utterances(text: str, min_chars: int) -> List[str]:
    """把原始语料解析成角色发言列表，过滤旁白/过短行。"""
    out: List[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _NARRATION_RE.match(line):          # 整行旁白，丢弃
            continue

        # 1) 命名对话：取冒号后内容
        m = _NAMED_RE.match(line)
        if m:
            line = m.group("body").strip()

        # 2) 引号对话：抽取所有引号内内容（可能一行多句）
        quotes = _QUOTE_RE.findall(line)
        if quotes:
            for q in quotes:
                q = q.strip()
                if len(q) >= min_chars:
                    out.append(q)
            continue

        # 3) 段落回退：整行即角色发言
        if len(line) >= min_chars:
            out.append(line)
    return out


def split_context_response(line: str) -> Tuple[Optional[str], str]:
    """上下文回退规则：若一行含≥2句且首句像"抛给角色的话/情景"，
    则 (首句=上下文, 其余=角色回复)；否则 (None, 整行)。

    这样能从"想问其他英桀的事。啊？怎么不问问我的事呀？"这类行里
    还原出真实的 (用户 turn, 角色回复) 对。
    """
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(line) if p.strip()]
    if len(parts) >= 2:
        first, rest = parts[0], "".join(parts[1:]).strip()
        # 首句较短、且不是明显的自述开头 → 当作上下文
        if 2 <= len(first) <= 20 and rest:
            return first, rest
    return None, line


# ════════════════════════════════════════════════════════════════════════
#  样本构造
# ════════════════════════════════════════════════════════════════════════
# 无显式上下文时，轮换使用的中性用户 turn（确定性，不随机）
_GENERIC_OPENERS = [
    "（对方在等你开口）",
    "和我说说话吧。",
    "在吗？",
    "今天过得怎么样？",
    "我来看你了。",
    "陪我聊会儿天。",
]


def build_prompt(persona_block: str, context: str) -> str:
    """拼一个自包含的角色扮演 prompt（人设 + 用户/情景 turn + 指令）。"""
    return (
        f"{persona_block}\n\n"
        f"对方对你说：{context}\n\n"
        f"请以该角色的身份，用符合其性格与语气的方式，自然地回应一句。"
    )


def make_samples(
    utterances: List[str],
    persona_block: str,
    display_name: str,
    source_key: str,
) -> List[dict]:
    samples: List[dict] = []
    for i, utt in enumerate(utterances):
        ctx, resp = split_context_response(utt)
        if ctx is None:
            ctx = _GENERIC_OPENERS[i % len(_GENERIC_OPENERS)]
        if len(resp.strip()) < 2:
            continue
        samples.append({
            "prompt":    build_prompt(persona_block, ctx),
            "answer":    resp.strip(),
            "tools":     [],
            "task":      "persona_roleplay",
            "source":    source_key,
            "character": display_name,
            "context":   ctx,
        })
    return samples


# ════════════════════════════════════════════════════════════════════════
#  去重 + 分层切分
# ════════════════════════════════════════════════════════════════════════
def dedup(samples: List[dict]) -> List[dict]:
    seen = set()
    out = []
    for s in samples:
        key = (s["source"], s["answer"])
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def stratified_split(
    by_source: Dict[str, List[dict]],
    ratios: Tuple[float, float, float],
    seed: int,
) -> Tuple[List[dict], List[dict], List[dict]]:
    """每个角色内部独立 shuffle 后按 ratios 切分，保证各集合角色均衡。"""
    import random
    rng = random.Random(seed)
    r_train, r_val, _ = ratios
    train, val, test = [], [], []
    for src in sorted(by_source):
        items = by_source[src][:]
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * r_train)
        n_val = int(n * r_val)
        train += items[:n_train]
        val += items[n_train:n_train + n_val]
        test += items[n_train + n_val:]
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ════════════════════════════════════════════════════════════════════════
#  main
# ════════════════════════════════════════════════════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser(description="把角色人格语料切分成 Qwen 训练数据集")
    here = Path(__file__).resolve().parent          # docs/
    ap.add_argument("--input-dir", default=str(here),
                    help="语料目录（默认脚本所在目录 docs/）")
    ap.add_argument("--out-dir", default=str(here / "dataset"),
                    help="输出目录（默认 docs/dataset）")
    ap.add_argument("--presets-dir", default=str(here.parent / "presets"),
                    help="人格画像目录（默认 ../presets）")
    ap.add_argument("--glob", default="*.txt",
                    help="语料文件匹配模式（默认 *.txt，技术文档 *.md 自动跳过）")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.15, 0.15],
                    metavar=("TRAIN", "VAL", "TEST"), help="切分比例")
    ap.add_argument("--min-chars", type=int, default=3, help="最短发言字符数")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（确定性）")
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    presets_dir = Path(args.presets_dir)

    if abs(sum(args.ratios) - 1.0) > 1e-6:
        print(f"[ERROR] ratios 之和必须为 1.0，当前 {sum(args.ratios)}", file=sys.stderr)
        return 2

    files = sorted(p for p in input_dir.glob(args.glob)
                   if p.suffix.lower() != ".md" and p.name != Path(__file__).name)
    if not files:
        print(f"[ERROR] 在 {input_dir} 下没找到匹配 {args.glob} 的语料文件", file=sys.stderr)
        return 1

    by_source: Dict[str, List[dict]] = {}
    print("=" * 60)
    print("  角色人格语料 → 训练数据集")
    print("=" * 60)
    for path in files:
        source_key = path.stem.lower()
        text = path.read_text(encoding="utf-8", errors="ignore")
        display, persona_block = build_persona_block(source_key, presets_dir)
        utts = parse_utterances(text, args.min_chars)
        samples = make_samples(utts, persona_block, display, source_key)
        samples = dedup(samples)
        by_source[source_key] = samples
        has_preset = find_preset(source_key, presets_dir) is not None
        print(f"  [{source_key:>10}] {display}: {len(utts)} 句发言 → "
              f"{len(samples)} 条样本  (人设: {'preset' if has_preset else '桩'})")

    train, val, test = stratified_split(
        by_source, tuple(args.ratios), args.seed)

    # 每角色单独目录（glob 友好，对齐 biomemory data/processed/<task>/）
    for src, samples in by_source.items():
        tr, va, te = stratified_split({src: samples}, tuple(args.ratios), args.seed)
        write_jsonl(out_dir / src / "train.jsonl", tr)
        write_jsonl(out_dir / src / "val.jsonl", va)
        write_jsonl(out_dir / src / "test.jsonl", te)

    # 合并集（train.jsonl / eval.jsonl 供直接投喂）
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "val.jsonl", val)
    write_jsonl(out_dir / "test.jsonl", test)
    write_jsonl(out_dir / "eval.jsonl", val)   # eval = val 别名，方便配置

    print("-" * 60)
    print(f"  合计: train={len(train)}  val={len(val)}  test={len(test)}")
    print(f"  输出目录: {out_dir}")
    print(f"    ├─ <角色>/{{train,val,test}}.jsonl   (分角色, glob 友好)")
    print(f"    └─ {{train,val,test,eval}}.jsonl      (合并集)")
    print("=" * 60)

    # 打印一条真实样本，便于核对格式
    if train:
        print("  样本示例:")
        print(json.dumps(train[0], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
