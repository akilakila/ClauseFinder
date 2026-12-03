# ClauseFinder

ClauseFinder is a BM25 retrieval prototype for finding important passages in Terms of Service and privacy-policy documents, including clauses about arbitration, recurring charges, data sharing, content licensing, and changes to terms. `prepare_data.py` turns the ToS;DR source dataset into the corpus and labels used by the retriever.

**The processed files are already committed in `data/processed/`**, so you can use them without running anything. You only need the steps below if you change `category_map.json` or the script's settings.

## Requirements

- Python 3.9+ (tested on 3.13)
- pandas 2.2+ (tested on 2.2.3 and 3.0.5, identical output): `pip install "pandas>=2.2"`
- Pyserini and `tqdm` to run the retriever: `python3 -m pip install pyserini tqdm`

## Reproduce the processed data

1. Download `documents.csv`, `points.csv` and `services.csv` from https://zenodo.org/records/15012282 into `data/raw/`. This folder is gitignored; never commit it (`documents.csv` is ~268 MB).

2. Run:
   ```
   python prepare_data.py --data data/raw --map category_map.json --out data/processed --english-only
   ```

3. Check you got the same files:
   ```
   python -c "import hashlib,sys;[print(hashlib.md5(open(f,'rb').read()).hexdigest(),f) for f in sys.argv[1:]]" data/processed/qrels.txt data/processed/eval_pairs.csv data/processed/corpus/passages.jsonl data/processed/stats.json
   ```
   Expected:
   ```
   50102521b8cdbe094a144ec4ae6afeef  qrels.txt
   041476ff24f875383096b0f46094e0ad  eval_pairs.csv
   13468f15bc89afe18d1bfed61f1d3665  corpus/passages.jsonl
   e46308478694aa9c0b4f1276168b5056  stats.json
   ```
   If they differ, check you used `--english-only`, the committed `category_map.json`, and default settings. (On Windows, Git line-ending conversion can change the committed files' checksums without changing their content.)

If the team changes the data, commit the new `data/processed/` along with the change, but avoid unnecessary recommits: Git keeps every version (~37 MB each).

## Output files (`data/processed/`)

| File | MP1 equivalent | Contents |
|---|---|---|
| `corpus/passages.jsonl` | `processed_corpus/` | One passage per line: `{"id": "<doc_id>_<n>", "contents": "..."}`. Index the `corpus/` folder with Pyserini. |
| `qrels.txt` | `*-qrels.txt` | `<qid> <passage_id> 1`, where qid = `<doc_id>:<category>` |
| `queries.tsv` | `*-queries.txt` | Starter phrasings: `<category>\t<phrasing>` |
| `eval_pairs.csv` | | Every (document, category) pair, its number of relevant passages, and dev/test split |
| `passages_meta.csv` | | Each passage's document, service, raw character offsets, and word count |
| `stats.json` | | Counts for the report: 428 services, 1,214 documents, 101,234 passages, 833 labelled pairs |

## Retriever Usage

From the repository root, run:
```
python3 bm25_retriever.py
```

This runs the default `test` split. The first run indexes `data/processed/corpus/passages.jsonl` directly, preserving its passage IDs. Later runs reuse the existing index.

The command-line options are:

| Option | Meaning |
|---|---|
| `-h`, `--help` | Show usage and option descriptions |
| `--split {dev,test,all}` | Select the development split, test split, or both; defaults to `test` |
| `--k FLOAT` | Set BM25 `k1`, which controls term-frequency saturation |
| `--b FLOAT` | Set BM25 `b`, which controls document-length normalization |

For example, tune parameters on the development split, then report the held-out test result:

```bash
python3 bm25_retriever.py --split dev --k 0.9 --b 0.4
python3 bm25_retriever.py --split test --k 0.9 --b 0.4
```

Use `dev` to compare settings; avoid tuning against `test`. `all` is useful for a combined run, but not for selecting parameters. If neither `--k` nor `--b` is supplied, Pyserini's BM25 defaults are used. If only one is supplied, the other uses the retriever's fallback (`k1=0.9`, `b=0.4`). The retriever returns up to 10 passages per query pair; the current `top_k` value is configured in `bm25_retriever.py`.

## How it works

1. **Prepare the data.** `prepare_data.py` keeps non-deleted, comprehensively reviewed services and their non-empty documents, then selects approved reviewer quotes whose case IDs appear in `category_map.json`.
2. **Create passages and labels.** Each document's raw HTML is split at block boundaries. Short blocks are merged, long blocks are cut, and HTML is stripped after quote offsets are aligned. A passage is labeled relevant when it overlaps a quote by at least 30 characters (or half of a shorter quote). Each passage keeps an ID of the form `<doc_id>_<passage_number>`.
3. **Assign evaluation splits.** Services are assigned deterministically to dev (25%) or test (75%), so documents from one service do not appear in both splits. `eval_pairs.csv` records each document/category qid and its split; `qrels.txt` lists relevant passage IDs for labeled qids.
4. **Build or reuse the index.** Pyserini indexes `corpus/passages.jsonl` as a `JsonCollection`, preserving passage IDs so search results can be matched to qrels. The index is stored in `indexes/clausefinder_passages/` and reused on later runs. If you change the corpus, remove or move that generated index directory to force a rebuild.
5. **Retrieve passages for each pair.** For each qrel-backed document/category pair in the selected split, the retriever searches passages from that document using the category's starter phrases in `queries.tsv`. It combines the phrase rankings with reciprocal-rank fusion and keeps up to 10 passages per pair.
6. **Evaluate and save.** Ranked passage IDs are compared with `qrels.txt`; the script reports aggregate NDCG@10 and Precision@10 and saves the ranked passage IDs, scores, and metrics to `results_<split>.json` in the repository root. These generated outputs are gitignored.

The current dataset contains 1,214 documents, 101,234 passages, and 833 labeled document/category pairs across 428 services. Only qrel-backed pairs are evaluated. Qrels are incomplete, so an unjudged passage should not automatically be interpreted as incorrect.

## Limitations

- Labels are incomplete; some "wrong" results will actually be correct.
- ToS;DR has no auto-renewal case, so `recurring_charges` uses case 384 (recurring card charges). It's the smallest category (53 documents).
- The regex baseline needs `docbot_regex` from `cases.csv`, and the interface may need company names from `services.csv`. Neither is in the processed files yet.
- July 2023 snapshot; some policies have changed since.

## Source and license

Derived from the ToS;DR policies dataset (21/07/2023) by Terms of Service; Didn't Read, https://doi.org/10.5281/zenodo.15012282, licensed GPL-3.0 or later. The processed files are shared under the same license.
