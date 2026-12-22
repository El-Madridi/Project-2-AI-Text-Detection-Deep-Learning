"""
textcommon.py - shared helpers for the "Detecting AI-generated text (HC3)" project.

Everything that must be identical across notebooks lives here: data loading, the grouped
70/10/20 split, preprocessing, vocabulary, datasets, models (RNN, LSTM, BERT/RoBERTa + custom
head), the training loop with per-epoch checkpoints, metrics and the inference function.
"""
import os, io, re, json, time, random, hashlib, math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler

# --------------------------------------------------------------------------------------
# 0. Configuration
# --------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"
RUNS_DIR = ART_DIR / "runs"
FIG_DIR = ART_DIR / "figures"
CACHE_DIR = ROOT / "cache"
for _d in (DATA_DIR, ART_DIR, RUNS_DIR, FIG_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
SOURCES = ["reddit_eli5", "open_qa", "wiki_csai", "medicine", "finance"]    # English HC3 subsets
SPLIT_FRACTIONS = dict(train=0.70, val=0.10, test=0.20)
MAX_LEN_RNN = 256            # tokens kept for RNN / LSTM
MAX_LEN_TR = 256             # tokens kept for BERT / RoBERTa
MAX_VOCAB = 20000
MIN_FREQ = 2
THRESHOLD = 0.5              # decision threshold on the sigmoid probability (AI = positive class)
ENCODERS = {"bert": "bert-base-uncased", "roberta": "roberta-base"}
LABEL_NAMES = {0: "human", 1: "AI-generated"}

# Smoke-test switches (leave unset for the real experiments)
DEBUG = os.environ.get("TEXT_DEBUG", "0") == "1"        # tiny epochs/subsets
TINY = os.environ.get("TEXT_TINY_TEST", "0") == "1"     # offline stubs for NLTK + HF models


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# --------------------------------------------------------------------------------------
# 1. Loading HC3 (English) and building one human + one ChatGPT answer per question
# --------------------------------------------------------------------------------------
def _valid_hc3_file(path):
    """Return True when a downloaded/local file contains valid HC3 JSONL records."""
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                return all(k in row for k in ("question", "human_answers", "chatgpt_answers"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    return False


def _find_or_download(source):
    fname = f"{source}.jsonl"
    hits = list(DATA_DIR.rglob(fname))
    for hit in hits:
        if _valid_hc3_file(hit):
            return hit

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"downloading {fname} from Hugging Face (Hello-SimpleAI/HC3) ...")
    download_error = None

    try:
        from huggingface_hub import hf_hub_download
        downloaded = Path(hf_hub_download(
            repo_id="Hello-SimpleAI/HC3",
            filename=fname,
            repo_type="dataset",
            revision="main",
            local_dir=str(DATA_DIR),
        ))
        if _valid_hc3_file(downloaded):
            return downloaded
        download_error = RuntimeError(f"The downloaded file {fname} is not valid HC3 JSONL.")
    except Exception as exc:
        download_error = exc

    # Fallback for environments where the Hub client fails but direct HTTPS is available.
    import urllib.request
    url = f"https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/{fname}"
    target = DATA_DIR / fname
    temporary = DATA_DIR / f"{fname}.part"
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "HC3-project-dataset-loader/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, open(temporary, "wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
        if not _valid_hc3_file(temporary):
            raise RuntimeError(f"The downloaded file {fname} is empty or is not valid HC3 JSONL.")
        temporary.replace(target)
        return target
    except Exception as fallback_error:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download {fname} from the official HC3 dataset. "
            f"Check your internet connection and try again. "
            f"Hugging Face client error: {download_error}. Direct-download error: {fallback_error}"
        ) from fallback_error


def _first_nonempty(answers):
    for a in answers or []:
        if isinstance(a, str) and a.strip():
            return a.strip()
    return None


def load_hc3():
    """
    Returns (df, stats): df has one row per ELIGIBLE question with columns
    qid, source, question, human, ai. Eligible = has >= 1 non-empty human answer AND >= 1 non-empty
    ChatGPT answer; we keep the first non-empty answer of each kind (deterministic).
    """
    rows, stats = [], {}
    for s in SOURCES:
        path = _find_or_download(s)
        n_total = n_ok = 0
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                n_total += 1
                h, a = _first_nonempty(r.get("human_answers")), _first_nonempty(r.get("chatgpt_answers"))
                if h is None or a is None:
                    continue
                n_ok += 1
                rows.append(dict(qid=f"{s}_{i}", source=s, question=str(r.get("question", "")).strip(), human=h, ai=a))
        stats[s] = dict(questions=n_total, eligible=n_ok)
    return pd.DataFrame(rows), stats


# --------------------------------------------------------------------------------------
# 2. Grouped, source-stratified 70/10/20 split (duplicates stay together)
# --------------------------------------------------------------------------------------
def _norm(t):
    return re.sub(r"\s+", " ", str(t).lower()).strip()


def assign_groups(df):
    """Union-find: questions that share the same (normalised) question text, human answer or ChatGPT
    answer belong to one group, so exact matches within each field stay in one split. Cross-field and near-duplicate leakage require separate audits."""
    parent = list(range(len(df)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen = {}
    for i, (q, h, a) in enumerate(zip(df.question, df.human, df.ai)):
        for key in (("q", _norm(q)), ("h", _norm(h)), ("a", _norm(a))):
            if key[1] == "":
                continue
            if key in seen:
                union(i, seen[key])
            else:
                seen[key] = i
    roots = [find(i) for i in range(len(df))]
    return pd.Series(roots, index=df.index).map({r: k for k, r in enumerate(sorted(set(roots)))})


def make_split(df, seed=SEED, fractions=SPLIT_FRACTIONS):
    """Assign each question group to train/val/test, stratified by source. Returns df with 'group', 'split'."""
    df = df.copy()
    df["group"] = assign_groups(df)
    rng = np.random.default_rng(seed)
    split_of_group = {}
    grp_source = df.groupby("group").source.first()
    grp_size = df.groupby("group").size()
    for s in SOURCES:
        groups = sorted(grp_source[grp_source == s].index.tolist())
        rng.shuffle(groups)
        total = int(grp_size[groups].sum())
        cum, t_train, t_val = 0, fractions["train"] * total, (fractions["train"] + fractions["val"]) * total
        for g in groups:
            split_of_group[g] = "train" if cum < t_train else ("val" if cum < t_val else "test")
            cum += int(grp_size[g])
    df["split"] = df.group.map(split_of_group)
    return df


# --------------------------------------------------------------------------------------
# 3. Preprocessing (lower-case, remove punctuation and stop words, lemmatise)
# --------------------------------------------------------------------------------------
_TINY_STOP = set("a an the and or but if of to in on at for with is are was were be been it this that i you he she we they as by from not".split())
_nlp = {}


def _init_nlp():
    if _nlp:
        return
    if TINY:
        _nlp["stop"] = _TINY_STOP
        _nlp["lem"] = lambda w, pos: w[:-1] if (w.endswith("s") and len(w) > 3 and pos == "n") else w
        return
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    lem = WordNetLemmatizer()
    for res, probe in (("stopwords", lambda: stopwords.words("english")),
                       ("wordnet", lambda: lem.lemmatize("dogs")), ("omw-1.4", lambda: None)):
        try:
            probe()
        except LookupError:
            nltk.download(res, quiet=True)
    _nlp["stop"] = set(stopwords.words("english"))
    _nlp["lem"] = lambda w, pos: lem.lemmatize(w, pos)


@lru_cache(maxsize=500000)
def _lemma(word):
    lem = _nlp["lem"]
    v = lem(word, "v")
    return v if v != word else lem(word, "n")


def preprocess_text(text):
    """lowercase -> punctuation to spaces -> drop stop words -> lemmatise. Same function for every split."""
    _init_nlp()
    t = re.sub(r"[^\w\s]|_", " ", str(text).lower())
    stop = _nlp["stop"]
    return " ".join(_lemma(w) for w in t.split() if w not in stop)


def build_prepared(force=False):
    """Create artifacts/hc3_prepared.csv (long format: one row per text) + split_ids.csv + data_summary.json."""
    out = ART_DIR / "hc3_prepared.csv"
    if out.exists() and not force:
        return pd.read_csv(out, keep_default_na=False)
    q, stats = load_hc3()
    if (ART_DIR / "split_ids.csv").exists():
        ids = pd.read_csv(ART_DIR / "split_ids.csv")
        q = q.merge(ids, on=["qid", "source"], validate="one_to_one")
        if len(q) != len(ids) or len(q) != sum(x["eligible"] for x in stats.values()):
            raise ValueError("Existing split IDs do not match source data")
    else:
        q = make_split(q)
    long = pd.concat([
        pd.DataFrame(dict(sample_id=q.qid + "_h", qid=q.qid, group=q.group, source=q.source, split=q.split, label=0, text_raw=q.human)),
        pd.DataFrame(dict(sample_id=q.qid + "_a", qid=q.qid, group=q.group, source=q.source, split=q.split, label=1, text_raw=q.ai))
    ], ignore_index=True)
    long["text_pre"] = long.text_raw.map(preprocess_text)
    long["n_words"] = long.text_raw.str.split().str.len()
    long.to_csv(out, index=False)
    if not (ART_DIR / "split_ids.csv").exists():
        q[["qid", "source", "group", "split"]].to_csv(ART_DIR / "split_ids.csv", index=False)
    if not (ART_DIR / "load_stats.json").exists():
        (ART_DIR / "load_stats.json").write_text(json.dumps(stats, indent=2))
    return long


def load_prepared():
    p = ART_DIR / "hc3_prepared.csv"
    if not p.exists():
        raise FileNotFoundError("Run notebook 01 first (artifacts/hc3_prepared.csv is missing).")
    df = pd.read_csv(p, keep_default_na=False)
    if DEBUG:                                   # smoke-test subset, keeps whole questions together
        keep = df.qid.drop_duplicates().sample(frac=1, random_state=0).head(240)
        df = df[df.qid.isin(set(keep))].reset_index(drop=True)
    return df


TEXT_COL = {"raw": "text_raw", "pre": "text_pre"}


# --------------------------------------------------------------------------------------
# 4. Vocabulary / tokenisation for the recurrent models (built from TRAINING data only)
# --------------------------------------------------------------------------------------
def rnn_tokens(text, variant):
    if variant == "raw":                         # keeps case + punctuation tokens (style cues)
        return re.findall(r"\w+|[^\w\s]", text)
    return text.split()                          # preprocessed text is already clean lower-case words


def build_vocab(train_texts, variant, max_size=MAX_VOCAB, min_freq=MIN_FREQ):
    cnt = Counter()
    for t in train_texts:
        cnt.update(rnn_tokens(t, variant))
    words = [w for w, c in cnt.most_common() if c >= min_freq][: max_size - 2]
    vocab = {"<pad>": 0, "<unk>": 1}
    for w in words:
        vocab[w] = len(vocab)
    return vocab


def get_vocab(variant, df=None, force=False):
    p = ART_DIR / f"vocab_{variant}.json"
    if p.exists() and not force and not DEBUG:
        return json.loads(p.read_text())
    df = load_prepared() if df is None else df
    vocab = build_vocab(df[df.split == "train"][TEXT_COL[variant]], variant)
    p.write_text(json.dumps(vocab))
    return vocab


def encode_rnn(text, vocab, variant, max_len=MAX_LEN_RNN):
    ids = [vocab.get(t, 1) for t in rnn_tokens(text, variant)[:max_len]]
    return ids or [1]


# --------------------------------------------------------------------------------------
# 5. Datasets, samplers, collate
# --------------------------------------------------------------------------------------
class SeqDataset(Dataset):
    def __init__(self, ids, labels):
        self.ids, self.labels = ids, np.asarray(labels)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], int(self.labels[i]), i


class FeatDataset(Dataset):
    def __init__(self, feats, labels):
        self.feats, self.labels = torch.as_tensor(feats), torch.as_tensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return dict(feats=self.feats[i], labels=self.labels[i], idx=torch.tensor(i))


def make_collate(mode, pad_id=0):
    """mode 'rnn' -> ids/lengths ; mode 'tr' -> input_ids/attention_mask"""
    def collate(batch):
        seqs, labels, idx = zip(*batch)
        lens = torch.tensor([len(s) for s in seqs])
        T = int(lens.max())
        ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
        out = dict(labels=torch.tensor(labels), idx=torch.tensor(idx))
        if mode == "rnn":
            out.update(ids=ids, lengths=lens)
        else:
            out.update(input_ids=ids, attention_mask=(torch.arange(T)[None, :] < lens[:, None]).long())
        return out
    return collate


class BucketBatchSampler(Sampler):
    """Batches of similar-length sequences (much less padding). Training: random chunks sorted by
    length, batches shuffled. Evaluation: global sort by length (we restore the order afterwards)."""

    def __init__(self, lengths, batch_size, shuffle, seed=SEED, chunk=50):
        self.lengths, self.bs, self.shuffle, self.seed, self.chunk, self.epoch = np.asarray(lengths), batch_size, shuffle, seed, chunk, 0

    def __iter__(self):
        n = len(self.lengths)
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self.epoch)
            self.epoch += 1
            idx = rng.permutation(n)
            batches = []
            for s in range(0, n, self.bs * self.chunk):
                c = idx[s:s + self.bs * self.chunk]
                c = c[np.argsort(self.lengths[c], kind="stable")]
                batches += [c[i:i + self.bs] for i in range(0, len(c), self.bs)]
            batches = [batches[i] for i in rng.permutation(len(batches))]
            batches = [b for b in batches if len(b) > 1] or batches        # BatchNorm-free, but avoid size-1 batches
        else:
            idx = np.argsort(self.lengths, kind="stable")
            batches = [idx[i:i + self.bs] for i in range(0, n, self.bs)]
        for b in batches:
            yield b.tolist()

    def __len__(self):
        n = len(self.lengths)
        return math.ceil(n / self.bs)


def seq_loader(ids, labels, batch_size, shuffle, mode, pad_id=0):
    ds = SeqDataset(ids, labels)
    lengths = [len(x) for x in ids]
    return DataLoader(ds, batch_sampler=BucketBatchSampler(lengths, batch_size, shuffle),
                      collate_fn=make_collate(mode, pad_id), num_workers=0)


def feat_loader(feats, labels, batch_size, shuffle):
    g = torch.Generator()
    g.manual_seed(SEED)
    return DataLoader(FeatDataset(feats, labels), batch_size=batch_size, shuffle=shuffle, generator=g)


def rnn_loaders(variant, batch_size=64):
    df = load_prepared()
    vocab = get_vocab(variant, df)
    col = TEXT_COL[variant]
    out = {}
    for sp in ("train", "val", "test"):
        d = df[df.split == sp]
        ids = [encode_rnn(t, vocab, variant) for t in d[col]]
        out[sp] = seq_loader(ids, d.label.values, batch_size, shuffle=(sp == "train"), mode="rnn")
    return out, vocab


# --------------------------------------------------------------------------------------
# 6. Models
# --------------------------------------------------------------------------------------
class RecurrentClassifier(nn.Module):
    """Embedding -> (RNN | LSTM) -> last hidden state -> dropout -> Linear(h,64) -> ReLU -> dropout -> Linear(64,1)."""

    def __init__(self, kind, vocab_size, emb_dim=100, hidden=128, dropout=0.3):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        rnn_cls = nn.RNN if kind == "rnn" else nn.LSTM
        self.rnn = rnn_cls(emb_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))
        self.drop = nn.Dropout(dropout)

    def forward(self, ids, lengths):
        x = self.drop(self.emb(ids))
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        h = h[0] if self.kind == "lstm" else h              # LSTM returns (h_n, c_n)
        return self.head(h[-1]).squeeze(-1)


HEAD_SPECS = {
    "required": [512, 256, 128, 64],       # 768 -> 512 -> 256 -> 128 -> 64 -> 1  (assignment)
    "two_layer": [256],                    # alternative: 768 -> 256 -> 1
    "linear": [],                          # alternative: 768 -> 1 (linear probe)
}


def build_head(kind, in_dim=768, dropout=0.1):
    dims = [in_dim] + HEAD_SPECS[kind]
    layers = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
    layers.append(nn.Linear(dims[-1], 1))
    return nn.Sequential(*layers)


class HeadOnly(nn.Module):
    """Classifier head trained on cached (frozen-encoder) first-token vectors."""

    def __init__(self, head_kind="required", dropout=0.1):
        super().__init__()
        self.head = build_head(head_kind, 768, dropout)

    def forward(self, feats):
        return self.head(feats).squeeze(-1)


def load_encoder(enc_key):
    """(encoder, tokenizer). TINY mode builds small random models + a local tokenizer for offline smoke tests."""
    from transformers import AutoModel, AutoTokenizer
    if TINY:
        from transformers import BertConfig, BertModel, RobertaConfig, RobertaModel, BertTokenizerFast
        tok_dir = ART_DIR / "tiny_tokenizer"
        if not (tok_dir / "vocab.txt").exists():
            tok_dir.mkdir(exist_ok=True)
            df = pd.read_csv(ART_DIR / "hc3_prepared.csv", keep_default_na=False)
            cnt = Counter(w.lower() for t in df.text_raw.head(3000) for w in re.findall(r"\w+|[^\w\s]", t))
            words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [w for w, _ in cnt.most_common(3000)]
            (tok_dir / "vocab.txt").write_text("\n".join(words))
        tok = BertTokenizerFast(str(tok_dir / "vocab.txt"), do_lower_case=True)
        torch.manual_seed(1234)
        common = dict(vocab_size=tok.vocab_size, hidden_size=768, num_hidden_layers=4, num_attention_heads=12,
                      intermediate_size=128, max_position_embeddings=600, pad_token_id=0)
        enc = BertModel(BertConfig(**common), add_pooling_layer=False) if enc_key == "bert" else \
            RobertaModel(RobertaConfig(**common), add_pooling_layer=False)
        return enc, tok
    name = ENCODERS[enc_key]
    return AutoModel.from_pretrained(name, add_pooling_layer=False), AutoTokenizer.from_pretrained(name)


def load_tokenizer(enc_key):
    if TINY:
        return load_encoder(enc_key)[1]
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(ENCODERS[enc_key])


def encoder_layers(encoder):
    return encoder.encoder.layer


class TransformerDetector(nn.Module):
    """Pretrained encoder -> first-token (<CLS>/<s>) hidden state (768) -> custom head -> 1 logit."""

    def __init__(self, enc_key, head_kind="required", dropout=0.1):
        super().__init__()
        self.encoder, _ = load_encoder(enc_key)
        self.head = build_head(head_kind, self.encoder.config.hidden_size, dropout)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.head(h).squeeze(-1)


def set_encoder_trainable(model, unfreeze_layers):
    """Freeze the whole encoder, then unfreeze its last `unfreeze_layers` transformer layers. Head stays trainable."""
    for p in model.encoder.parameters():
        p.requires_grad = False
    if unfreeze_layers > 0:
        for layer in encoder_layers(model.encoder)[-unfreeze_layers:]:
            for p in layer.parameters():
                p.requires_grad = True
    for p in model.head.parameters():
        p.requires_grad = True
    model._unfreeze_layers = unfreeze_layers


def count_params(model):
    return sum(p.numel() for p in model.parameters()), sum(p.numel() for p in model.parameters() if p.requires_grad)


def _train_mode(model):
    model.train()
    if isinstance(model, TransformerDetector):          # frozen encoder parts behave like feature extractors (eval)
        layers = list(encoder_layers(model.encoder))
        k = getattr(model, "_unfreeze_layers", 0)
        model.encoder.embeddings.eval()
        for l in (layers[:-k] if k > 0 else layers):
            l.eval()


# --------------------------------------------------------------------------------------
# 7. Tokenisation for transformers + frozen feature extraction
# --------------------------------------------------------------------------------------
def tokenize_variant(enc_key, variant, df=None):
    """{split: (list of token-id lists, labels)} using the model's pretrained tokenizer (truncation to MAX_LEN_TR)."""
    df = load_prepared() if df is None else df
    tok = load_tokenizer(enc_key)
    out = {}
    for sp in ("train", "val", "test"):
        d = df[df.split == sp]
        enc = tok(d[TEXT_COL[variant]].tolist(), truncation=True, max_length=MAX_LEN_TR, add_special_tokens=True)
        out[sp] = (enc["input_ids"], d.label.values)
    return out, tok.pad_token_id


@torch.no_grad()
def extract_features(enc_key, variant, batch_size=64, force=False):
    """First-token vectors of the FROZEN pretrained encoder for all splits (cached on disk)."""
    path = CACHE_DIR / f"feats_{enc_key}_{variant}{'_dbg' if DEBUG else ''}.npz"
    if path.exists() and not force:
        z = np.load(path)
        return {sp: (z[f"{sp}_x"], z[f"{sp}_y"]) for sp in ("train", "val", "test")}
    device = get_device()
    enc, _ = load_encoder(enc_key)
    enc.to(device).eval()
    toks, pad = tokenize_variant(enc_key, variant)
    out = {}
    for sp, (ids, y) in toks.items():
        loader = seq_loader(ids, y, batch_size, shuffle=False, mode="tr", pad_id=pad)
        feats = np.zeros((len(y), enc.config.hidden_size), dtype=np.float32)
        for b in loader:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                h = enc(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device)).last_hidden_state[:, 0]
            feats[b["idx"].numpy()] = h.float().cpu().numpy()
        out[sp] = (feats, np.asarray(y))
    np.savez(path, **{f"{sp}_x": v[0] for sp, v in out.items()}, **{f"{sp}_y": v[1] for sp, v in out.items()})
    del enc
    return out


# --------------------------------------------------------------------------------------
# 8. Metrics
# --------------------------------------------------------------------------------------
def binary_metrics(y, p, thr=THRESHOLD):
    """AI-generated = positive class (1). p = sigmoid probability."""
    from sklearn.metrics import roc_auc_score
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= thr).astype(int)
    tp, tn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    fp, fn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    d = lambda a, b: a / b if b else 0.0
    prec, rec, spec = d(tp, tp + fp), d(tp, tp + fn), d(tn, tn + fp)
    return dict(accuracy=d(tp + tn, len(y)), precision=prec, recall=rec, specificity=spec,
                f1=d(2 * prec * rec, prec + rec), auc=float(roc_auc_score(y, p)) if len(set(y.tolist())) > 1 else float("nan"),
                tp=tp, tn=tn, fp=fp, fn=fn, threshold=thr)


@torch.no_grad()
def predict(model, loader, device, amp=False):
    """Probabilities in the ORIGINAL dataset order + mean BCE loss + pure forward time."""
    model.eval()
    use_amp = amp and device.type == "cuda"
    probs, idxs, labels = [], [], []
    loss_sum, n, fwd = 0.0, 0, 0.0
    for b in loader:
        inputs = {k: v.to(device) for k, v in b.items() if k not in ("labels", "idx")}
        y = b["labels"].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(**inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        fwd += time.perf_counter() - t0
        logits = logits.float()
        loss_sum += F.binary_cross_entropy_with_logits(logits, y.float(), reduction="sum").item()
        n += len(y)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        idxs.append(b["idx"].numpy())
        labels.append(b["labels"].numpy())
    probs, idxs, labels = np.concatenate(probs), np.concatenate(idxs), np.concatenate(labels)
    order = np.argsort(idxs)
    return dict(probs=probs[order], labels=labels[order], loss=loss_sum / max(n, 1), forward_time_s=fwd)


# --------------------------------------------------------------------------------------
# 9. Training loop (Adam + BCE, per-epoch checkpoints, best-on-validation)
# --------------------------------------------------------------------------------------
def run_dir(name):
    d = RUNS_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_done(name):
    d = RUNS_DIR / name
    try:
        h = json.loads((d / "history.json").read_text())
        n = int(h["epochs_run"])
        return n > 0 and all(p.is_file() and p.stat().st_size > 0 for p in
            [d / "best.pt", d / "run_config.json", *[d / f"epoch_{i:02d}.pt" for i in range(1, n + 1)]])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def load_history(name):
    return json.loads((RUNS_DIR / name / "history.json").read_text())


def all_histories():
    return {p.parent.name: json.loads(p.read_text()) for p in sorted(RUNS_DIR.glob("*/history.json"))}


def fit(model, name, loaders, epochs, lr, *, config, schedule="constant", warmup=0.06, clip=1.0, amp=False,
        weight_decay=0.0, force=False):
    """
    Saved in artifacts/runs/<name>/ :
      epoch_XX.pt   checkpoint after EVERY epoch (trainable tensors only - frozen encoder weights come from the pretrained id)
      best.pt       trainable tensors of the best-VALIDATION-accuracy epoch
      run_config.json / history.json   everything needed to rebuild the model + the training log
    """
    if run_done(name) and not force:
        h = load_history(name)
        print(f"[skip] {name}: best val acc {h['best_val_acc']:.4f}")
        return h
    if (RUNS_DIR / name).exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {name}")
    device = get_device()
    set_seed(SEED)
    model.to(device)
    d = run_dir(name)
    if hasattr(loaders["train"], "batch_sampler") and hasattr(loaders["train"].batch_sampler, "epoch"):
        loaders["train"].batch_sampler.epoch = 0          # same shuffling order for every run
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    steps = max(1, epochs * len(loaders["train"]))
    if schedule == "linear":
        wu = max(1, int(warmup * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / wu if s < wu else max(0.0, (steps - s) / max(1, steps - wu)))
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    use_amp = amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    total_p, train_p = count_params(model)
    hist = dict(name=name, config=dict(config, lr=lr, epochs=epochs, schedule=schedule, optimizer="Adam", loss="BCEWithLogits",
                                       batch_size=loaders["train"].batch_size or loaders["train"].batch_sampler.bs, seed=SEED, amp=use_amp),
                total_params=total_p, trainable_params=train_p, train_loss=[], train_acc=[], val_loss=[], val_acc=[], val_f1=[], epoch_time=[])
    (d / "run_config.json").write_text(json.dumps(hist["config"], indent=1))
    best_acc, best_loss, best_ep = -1.0, 1e9, -1
    t_start = time.time()
    print(f"== {name} | params {total_p/1e6:.1f}M (trainable {train_p/1e6:.2f}M) | {device}")
    for ep in range(1, epochs + 1):
        t0 = time.time()
        _train_mode(model)
        tl, tc, seen = 0.0, 0, 0
        for b in loaders["train"]:
            inputs = {k: v.to(device, non_blocking=True) for k, v in b.items() if k not in ("labels", "idx")}
            y = b["labels"].to(device).float()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**inputs)
            loss = F.binary_cross_entropy_with_logits(logits.float(), y)
            scaler.scale(loss).backward()
            if clip:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(params, clip)
            previous_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if not use_amp or scaler.get_scale() >= previous_scale:
                sched.step()
            tl += loss.item() * len(y)
            tc += ((logits.detach() > 0).float() == y).sum().item()
            seen += len(y)
        va = predict(model, loaders["val"], device, amp=use_amp)
        m = binary_metrics(va["labels"], va["probs"])
        hist["train_loss"].append(tl / seen)
        hist["train_acc"].append(tc / seen)
        hist["val_loss"].append(va["loss"])
        hist["val_acc"].append(m["accuracy"])
        hist["val_f1"].append(m["f1"])
        hist["epoch_time"].append(time.time() - t0)
        trainable = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
        torch.save(dict(epoch=ep, state=trainable, val_acc=m["accuracy"]), d / f"epoch_{ep:02d}.pt")
        better = m["accuracy"] > best_acc or (m["accuracy"] == best_acc and va["loss"] < best_loss)
        if better:
            best_acc, best_loss, best_ep = m["accuracy"], va["loss"], ep
            torch.save(trainable, d / "best.pt")
        print(f"  ep {ep:02d}/{epochs} | train loss {hist['train_loss'][-1]:.4f} acc {hist['train_acc'][-1]:.4f} | "
              f"val loss {va['loss']:.4f} acc {m['accuracy']:.4f} f1 {m['f1']:.4f} | {hist['epoch_time'][-1]:.0f}s{'  <- best' if better else ''}")
    hist.update(best_val_acc=best_acc, best_epoch=best_ep, train_time_sec=time.time() - t_start, epochs_run=len(hist["val_acc"]))
    (d / "history.json").write_text(json.dumps(hist, indent=1))
    model.load_state_dict(torch.load(d / "best.pt", map_location=device), strict=False)
    return hist


# --------------------------------------------------------------------------------------
# 10. Rebuilding saved models + the INFERENCE function
# --------------------------------------------------------------------------------------
def rebuild_model(run_name):
    """Re-create the model of a finished run (architecture from run_config.json, weights from best.pt)."""
    cfg = json.loads((RUNS_DIR / run_name / "run_config.json").read_text())
    kind = cfg["kind"]
    state = torch.load(RUNS_DIR / run_name / "best.pt", map_location="cpu")
    if kind in ("rnn", "lstm"):
        model = RecurrentClassifier(kind, cfg["vocab_size"], cfg["emb_dim"], cfg["hidden"], cfg["dropout"])
        model.load_state_dict(state)
    elif cfg["stage"] == "frozen":
        model = HeadOnly(cfg["head"], cfg["dropout"])
        model.load_state_dict(state)
    else:
        model = TransformerDetector(kind, cfg["head"], cfg["dropout"])
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected, unexpected
        set_encoder_trainable(model, cfg.get("unfreeze", 0))
    return model.eval(), cfg


class Detector:
    """Loaded detector: `predict(text)` -> predicted class and AI probability. Predictions are NOT proof of authorship."""

    def __init__(self, run_name, device=None):
        self.device = device or get_device()
        self.run_name = run_name
        model, self.cfg = rebuild_model(run_name)
        kind, self.variant = self.cfg["kind"], self.cfg["variant"]
        if kind in ("rnn", "lstm"):
            self.vocab = json.loads((ART_DIR / f"vocab_{self.variant}.json").read_text())
            self.model = model.to(self.device).eval()
        else:
            self.tok = load_tokenizer(kind)
            if self.cfg["stage"] == "frozen":                      # frozen encoder + trained head
                full = TransformerDetector(kind, self.cfg["head"], self.cfg["dropout"])
                full.head.load_state_dict(model.head.state_dict())
                model = full
            self.model = model.to(self.device).eval()

    @torch.no_grad()
    def predict_proba(self, texts):
        texts = [texts] if isinstance(texts, str) else list(texts)
        if self.variant == "pre":                                   # same preprocessing as in training
            texts = [preprocess_text(t) for t in texts]
        if self.cfg["kind"] in ("rnn", "lstm"):
            ids = [encode_rnn(t, self.vocab, self.variant) for t in texts]
            b = make_collate("rnn")([(x, 0, i) for i, x in enumerate(ids)])
            logits = self.model(b["ids"].to(self.device), b["lengths"])
        else:
            enc = self.tok(texts, truncation=True, max_length=MAX_LEN_TR, padding=True, return_tensors="pt")
            logits = self.model(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
        return torch.sigmoid(logits.float()).cpu().numpy()

    def predict(self, text, threshold=THRESHOLD):
        p = float(self.predict_proba(text)[0])
        cls = int(p >= threshold)
        return dict(predicted_class=cls, label=LABEL_NAMES[cls], ai_probability=p, threshold=threshold)


def predict_text(text, run_name):
    """Convenience wrapper: loads the saved model (+ vocabulary or tokenizer) and classifies one text."""
    return Detector(run_name).predict(text)


# --------------------------------------------------------------------------------------
# 11. Reporting helpers
# --------------------------------------------------------------------------------------
def experiments_table():
    rows = []
    for name, h in all_histories().items():
        c = h["config"]
        rows.append(dict(run=name, model=c.get("kind"), variant=c.get("variant"), stage=c.get("stage"), head=c.get("head", ""),
                         lr=c["lr"], dropout=c.get("dropout"), hidden=c.get("hidden", ""), unfreeze=c.get("unfreeze", ""),
                         batch=c["batch_size"], epochs=h["epochs_run"], best_epoch=h["best_epoch"],
                         best_val_acc=round(h["best_val_acc"], 4), final_train_acc=round(h["train_acc"][-1], 4),
                         trainable_M=round(h["trainable_params"] / 1e6, 2), train_time_min=round(h["train_time_sec"] / 60, 1)))
    return pd.DataFrame(rows)


def plot_history(histories, title="", save=None):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    cmap = plt.get_cmap("tab10")
    for i, (label, h) in enumerate(histories.items()):
        ep = np.arange(1, len(h["val_acc"]) + 1)
        c = cmap(i % 10)
        axes[0].plot(ep, h["train_loss"], "--", color=c, alpha=.7, label=label + " train")
        axes[0].plot(ep, h["val_loss"], "-", color=c, label=label + " val")
        axes[1].plot(ep, h["train_acc"], "--", color=c, alpha=.7, label=label + " train")
        axes[1].plot(ep, h["val_acc"], "-", color=c, label=label + " val")
    axes[0].set_title("BCE loss (dashed = train, solid = validation)")
    axes[1].set_title("Accuracy (dashed = train, solid = validation)")
    for a in axes:
        a.set_xlabel("epoch")
        a.grid(alpha=.3)
    for ax in axes: ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(.5,-.18), ncol=2)
    fig.suptitle(title)
    fig.tight_layout()
    if save:
        fig.savefig(FIG_DIR / save, dpi=140, bbox_inches="tight")
    return fig


# Analysis-only normalization; never used for training or ordinary inference.
def normalize_artifacts(text):
    text = str(text).replace(r'\n', ' ')
    text = re.sub(r"\s+([,.;:!?%])", r"\1", text)
    text = re.sub(r"\s+(n['’]t|['’](?:s|re|ve|ll|d|m))\b", r"\1", text, flags=re.I)
    text = re.sub(r"(?<=\w)\s+(['’])\s*(s|re|ve|ll|d|m|t)\b", r"\1\2", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def formatting_audit(df):
    x = df.assign(literal_backslash_n=df.text_raw.str.contains(r'\n', regex=False),
                  space_before_punctuation=df.text_raw.str.contains(r'\s+[,.;:!?%]', regex=True),
                  changed=df.text_raw.map(normalize_artifacts).ne(df.text_raw))
    return x.groupby('label').agg(texts=('sample_id','size'), literal_backslash_n_share=('literal_backslash_n','mean'),
        space_before_punctuation_share=('space_before_punctuation','mean'), changed=('changed','sum')).reset_index()


@torch.no_grad()
def evaluate_saved_test(run_name, test, *, ablation=False, batch_size=16, amp=True):
    """Fixed checkpoint/threshold; warmup excluded, forward-only timing, ID-aligned output."""
    import gc
    assert not DEBUG and not TINY and SEED == 42 and THRESHOLD == .5
    assert test.sample_id.is_unique and test.split.eq('test').all()
    device = get_device()
    amp = bool(amp and device.type == 'cuda')
    det = Detector(run_name, device=device)
    cfg = det.cfg
    kind, variant = cfg['kind'], cfg['variant']
    raw = test.text_raw.map(normalize_artifacts) if ablation else test.text_raw
    texts = (raw.map(preprocess_text) if ablation else test.text_pre) if variant == 'pre' else raw
    if kind in ('rnn','lstm'):
        ids = [encode_rnn(t, det.vocab, variant) for t in texts]
        loader = seq_loader(ids, test.label.to_numpy(), batch_size, False, 'rnn')
    else:
        ids = det.tok(texts.tolist(), truncation=True, max_length=MAX_LEN_TR, add_special_tokens=True)['input_ids']
        loader = seq_loader(ids, test.label.to_numpy(), batch_size, False, 'tr', det.tok.pad_token_id)
    try:
        for i,b in enumerate(loader):
            if i == 3: break
            inputs = {k:v.to(device) for k,v in b.items() if k not in ('labels','idx')}
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp): det.model(**inputs)
        if device.type == 'cuda': torch.cuda.synchronize()
        r = predict(det.model, loader, device, amp=amp)
        assert np.array_equal(r['labels'],test.label.to_numpy()) and np.isfinite(r['probs']).all()
        suffix = 'ablation' if ablation else 'v2'
        stem = ART_DIR / f'testpred_{kind}_{variant}_{suffix}'
        meta = dict(run=run_name, kind=kind, variant=variant, **binary_metrics(r['labels'],r['probs']),
                    ms_per_text=r['forward_time_s']*1000/len(test), batch_size=batch_size, amp=amp,
                    gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None, device=str(device),
                    timing='forward only; excludes preprocessing, tokenization, transfer, warmup and loading',
                    changed_human=int(((raw!=test.text_raw)&(test.label==0)).sum()),
                    changed_ai=int(((raw!=test.text_raw)&(test.label==1)).sum()))
        np.savez(stem.with_suffix('.npz'),sample_id=test.sample_id.astype(str).to_numpy(dtype=str),labels=r['labels'],probs=r['probs'])
        stem.with_suffix('.json').write_text(json.dumps(meta,indent=2))
        return meta, r
    finally:
        del det
        gc.collect()
        if device.type=='cuda': torch.cuda.empty_cache()
