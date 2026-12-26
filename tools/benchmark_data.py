"""Materialize reproducible benchmark inputs and the corresponding prefix warmups."""

from bisect import bisect_left
from collections import defaultdict, deque
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import shutil
import tempfile
import time


DATASET_VERSION = 1


def mix_sources(rows, rng):
    groups = defaultdict(list)
    for row in rows:
        groups[row["source"]].append(row)
    sources = sorted(groups)
    rng.shuffle(sources)
    for group in groups.values():
        rng.shuffle(group)
    active = deque(groups[source] for source in sources)
    while active:
        group = active.popleft()
        yield group.pop()
        if group:
            active.append(group)


def sample_lengths(params):
    rng = random.Random(params["seed"])
    low, high = params.get("length_min", 1), params.get("length_max")
    if "length_mean" in params:
        lengths = [max(low, round(rng.gauss(params["length_mean"], params["length_std"])))
                   for _ in range(params["data_num"])]
        return [min(high, length) for length in lengths] if high else lengths
    if high:
        return [rng.randint(low, high) for _ in range(params["data_num"])]
    return [params["input_len"]] * params["data_num"]


def _finish(folder, params, warmups, lengths, prefixes, distinct):
    (folder / "warmup.json").write_text(json.dumps(warmups, separators=(",", ":")), encoding="utf-8")
    manifest = dict(params, data_num=len(lengths), distinct_final_questions=distinct,
                    min_input_tokens=min(lengths), max_input_tokens=max(lengths),
                    prefix_tokens=min(prefixes), max_prefix_tokens=max(prefixes))
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _prompt(tokens, tokenizer, chat):
    return tokenizer.decode(tokens, skip_special_tokens=False) if chat else tokens


def _question(prompt):
    return prompt if isinstance(prompt, str) else json.dumps(prompt, separators=(",", ":"))


def _read_input(row, tokenizer, chat):
    value = row.get("question", row.get("prompt"))
    if isinstance(value, str) and "prefix_group" in row and value.startswith("["):
        # The native AISBench reader expects a string, even for ID sequences.
        try:
            ids = json.loads(value)
        except ValueError:
            ids = None
        if isinstance(ids, list):
            value = ids
    if isinstance(value, str) and value.strip():
        tokens = tokenizer.encode(value, add_special_tokens=False).ids
        if tokens:
            return tokens, value if chat else tokens
    if isinstance(value, list) and value and all(type(v) is int and v >= 0 for v in value):
        return value, _prompt(value, tokenizer, chat)
    raise ValueError("Expected a non-empty question or prompt (text or token IDs)")


def _numeric_answer(answer):
    number = str(answer).rsplit("####", 1)[-1].strip().replace(",", "")
    try:
        return str(int(number))
    except ValueError as error:
        raise ValueError("--test_accuracy requires a GSM8K integer answer, e.g. '#### 42'") from error


def import_dataset(folder, params, tokenizer, source):
    """Read JSONL in order. Never modify the source or pad external prompts."""
    same = params.get("same_prompt", False)
    chat = params.get("chat", False)
    accuracy = params.get("accuracy", False)
    limit, groups = params["data_num"], params["prefix_num"]
    ratio, block = Fraction(params["repeat_rate"]), params["block_size"]
    lengths = []
    shared = {}
    warmups = []
    with source.open(encoding="utf-8-sig") as src, (folder / "dataset.jsonl").open("w", encoding="utf-8") as dst:
        for lineno, line in enumerate(src, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected a JSON object")
                if not params.get("external") and row.get("source") != "gsm8k_test":
                    continue
                ids, prompt = _read_input(row, tokenizer, chat)
                answer = _numeric_answer(row.get("answer")) if accuracy else ""
            except ValueError as error:
                raise ValueError(f"{source}:{lineno}: {error}") from error
            group = len(lengths) % groups
            if same:
                warmups.append(prompt)
            elif ratio:
                cap = int(len(ids) * ratio)
                if group not in shared:
                    shared[group] = ids[:cap]
                else:
                    common = shared[group]
                    end = min(cap, len(common))
                    mismatch = next((i for i in range(end) if ids[i] != common[i]), end)
                    del common[mismatch:]
            record = dict(question=_question(prompt), answer=answer, prefix_group=group)
            encoded = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            for _ in range(limit if same else 1):
                dst.write(encoded)
                lengths.append(len(ids))
            if limit and len(lengths) == limit:
                break
    if not lengths or len(lengths) < groups or (limit and len(lengths) < limit):
        raise ValueError(f"Only {len(lengths)} usable rows in {source}. Check --data_num and --prefix_num.")
    sizes = lengths if same else []
    for ids in shared.values():
        size = len(ids) // block * block
        sizes.append(size)
        if size:
            warmups.append(_prompt(ids[:size], tokenizer, chat))
    return _finish(folder, params, warmups, lengths, sizes or [0], 1 if same else None)


def build_dataset(folder, params, tokenizer_file, pool):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    if params.get("external") or params.get("accuracy"):
        return import_dataset(folder, params, tokenizer, pool)
    with pool.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    rng = random.Random(params["seed"])
    lengths = sample_lengths(params)
    same = params.get("same_prompt", False)
    chat = params.get("chat", False)
    block_size = params["block_size"]
    count = 1 if same else params["data_num"]
    prefix_num = params["prefix_num"]
    # The identical mode builds one whole ordinary prompt, then reuses it verbatim.
    ratio = Fraction(0 if same else params["repeat_rate"])
    prefix_sizes = [min(int(n * ratio), n - min(128, max(1, n // 4))) // block_size * block_size
                    for n in lengths]
    if ratio and not min(prefix_sizes):
        raise ValueError(f"Input leaves no full shared KV block of {block_size} tokens with this repeat rate")
    if prefix_num > 1 and not min(prefix_sizes):
        raise ValueError("Multiple prefixes require at least one shared KV block")

    def encode(value):
        return tokenizer.encode(value, add_special_tokens=False).ids

    padding = encode("\n") or encode(" ")
    if not padding:
        raise ValueError("Tokenizer must encode a newline or space for padding")
    pad_token = padding[-1]
    instruction = encode("Solve the following math problems. Show your step-by-step reasoning.\n\n")
    # Use the shortest available suffix that fits each question. Requests with
    # the same budget retain their original order, including fixed-length runs.
    slots = defaultdict(deque)
    for index in range(count):
        slots[min(lengths[index] - prefix_sizes[index], 128)].append(index)
    budgets = sorted(slots)
    final_rows = [None] * count
    final_ids = set()
    for row in mix_sources(rows, rng):
        tokens = tuple(encode(f'\n\nQ: {row["question"]}\nA:'))
        position = bisect_left(budgets, len(tokens))
        if position == len(budgets) or tokens in final_ids:
            continue
        available = slots[budgets[position]]
        final_rows[available.popleft()] = (row, tokens)
        final_ids.add(tokens)
        if not available:
            budgets.pop(position)
            if not budgets:
                break
    if budgets:
        raise ValueError(f"Only {len(final_ids)} of {count} distinct questions fit the requested suffixes. "
                         f"Shortest unfilled suffix allows {budgets[0]} tokens.")
    reserved = {row["question"] for row, _ in final_rows}
    exemplars = [row for row in rows if row["question"] not in reserved]

    @lru_cache(maxsize=8192)
    def exemplar_tokens(question, answer):
        return encode(f"Q: {question}\nA: {answer}\n\n")

    def context(length, start=()):
        if length <= 0:
            return []
        tokens = list(start[:length])
        skipped = 0
        for row in mix_sources(exemplars, rng):
            remaining = length - len(tokens)
            if remaining <= 8 or skipped == 96:
                break
            candidate = exemplar_tokens(row["question"], row["answer"])
            if 0 < len(candidate) <= remaining:
                tokens.extend(candidate)
                skipped = 0
            else:
                skipped += 1
        tokens.extend([pad_token] * (length - len(tokens)))
        return tokens

    prefixes = [context(max(prefix_sizes[group::prefix_num]), instruction) for group in range(prefix_num)]
    shortest = min(prefix_sizes)
    if prefix_num > 1 and len({tuple(prefix[:shortest]) for prefix in prefixes}) != prefix_num:
        raise ValueError("Could not construct distinct shared prefixes at this length")
    warmups = [_prompt(prefix + [pad_token], tokenizer, chat) for prefix in prefixes if prefix]
    with (folder / "dataset.jsonl").open("w", encoding="utf-8") as dest:
        for index, (row, question) in enumerate(final_rows):
            group = index % prefix_num
            prefix_len = prefix_sizes[index]
            remaining = lengths[index] - prefix_len - len(question)
            if ratio == 1:
                tail_context = [pad_token] * remaining
            else:
                tail_context = context(remaining, () if prefix_len else instruction)
            tokens = prefixes[group][:prefix_len] + tail_context + list(question)
            prompt = _prompt(tokens, tokenizer, chat)
            record = {
                "question": _question(prompt),
                "answer": "",
                "final_question": row["question"],
                "source": row["source"],
                "prefix_group": group,
            }
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            if same:
                warmups = [prompt]
                prefix_sizes = lengths
            for _ in range(len(lengths) if same else 1):
                dest.write(line)
    return _finish(folder, params, warmups, lengths, prefix_sizes, count)


def _publish(stage, destination):
    # Windows can briefly lock a just-written directory. A parallel producer
    # may also have published this exact cache key while we were generating.
    for attempt in range(4):
        try:
            stage.rename(destination)
            return
        except OSError as error:
            if (destination / "manifest.json").is_file():
                return
            if getattr(error, "winerror", None) not in (5, 32) or attempt == 3:
                raise
            time.sleep(0.05 * (attempt + 1))


def get_dataset(root, args, block_size, tokenizer_file):
    def sha256(file):
        digest = hashlib.sha256()
        with file.open("rb") as source:
            for chunk in iter(lambda: source.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    pool = (args.dataset or args.pool).expanduser().resolve()
    if not pool.is_file():
        if args.dataset:
            raise ValueError(f"Dataset missing at {pool}")
        raise ValueError(f"Question pool missing at {pool}. Run download_datasets.py or set POOL_PATH in config.py.")
    params = {
        "version": DATASET_VERSION,
        "pool_sha256": sha256(pool),
        "tokenizer_sha256": sha256(tokenizer_file),
        "input_len": args.input_len,
        "data_num": args.data_num,
        "seed": args.seed,
        "block_size": block_size,
        "prefix_num": args.prefix_num,
        "repeat_rate": str(args.ratio),
    }
    # Keep existing fixed-length dataset keys unchanged.
    for name in ("length_mean", "length_std", "length_min", "length_max"):
        if getattr(args, name) is not None:
            params[name] = getattr(args, name)
    for name, enabled in (("same_prompt", args.same_prompt), ("chat", args.api_type == "chat"),
                          ("external", args.dataset), ("accuracy", args.test_accuracy)):
        if enabled:
            params[name] = True
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:20]
    root.mkdir(parents=True, exist_ok=True)
    destination = root / key
    if not (destination / "manifest.json").is_file():
        stage = Path(tempfile.mkdtemp(prefix=f".{key}-", dir=root))
        try:
            build_dataset(stage, params, tokenizer_file, pool)
            stage.chmod(0o755)
            _publish(stage, destination)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    print(f"Dataset: {destination / 'dataset.jsonl'}", flush=True)
    low = manifest.get("min_input_tokens", manifest["input_len"])
    high = manifest.get("max_input_tokens", manifest["input_len"])
    prefix = manifest["prefix_tokens"]
    longest = manifest.get("max_prefix_tokens", prefix)
    size = str(low) if low == high else f"{low}..{high}"
    share = str(prefix) if longest == prefix else f"{prefix}..{longest}"
    distinct = manifest["distinct_final_questions"]
    description = f"{manifest['data_num']} requests"
    if distinct is not None:
        description += f", {distinct} distinct question" + ("" if distinct == 1 else "s")
    print(f"{description}, {size} input tokens, {share} shared tokens per prefix, KV block size {block_size}",
          flush=True)
    if args.api_type == "chat":
        print("Chat templates and text re-tokenization can change server-side token counts.", flush=True)
    if args.prefix_test and not prefix:
        raise ValueError("No common prefix available for warmup in this dataset")
    return destination
