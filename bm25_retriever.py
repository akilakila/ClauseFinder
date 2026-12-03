import argparse
import csv
import json
import os
import subprocess
import sys

from pyserini.analysis import Analyzer, get_lucene_analyzer
from pyserini.pyclass import autoclass
from pyserini.search.lucene import LuceneSearcher
from pyserini.search.lucene.querybuilder import (
    JBooleanClauseOccur,
    JTerm,
    JTermQuery,
    get_boolean_query_builder,
)
from tqdm import tqdm

JPrefixQuery = autoclass("org.apache.lucene.search.PrefixQuery")


def build_index(input_dir, index_dir):
    if os.path.exists(index_dir) and os.listdir(index_dir):
        print(f"Index already exists at {index_dir}. Skipping index building.")
        return

    os.makedirs(os.path.dirname(index_dir), exist_ok=True)
    cmd = [
        sys.executable, "-m", "pyserini.index.lucene",
        "--collection", "JsonCollection",
        "--input", input_dir,
        "--index", index_dir,
        "--generator", "DefaultLuceneDocumentGenerator",
        "--threads", "1",
        "--storePositions", "--storeDocvectors", "--storeRaw"
    ]
    subprocess.run(cmd, check=True)


def load_queries(query_file):
    queries = {}
    with open(query_file, newline="") as f:
        for line_number, line in enumerate(f, start=1):
            category, separator, query = line.rstrip("\r\n").partition("\t")
            if not separator or not category or not query:
                raise ValueError(f"Incorrect query row at {query_file}:{line_number}")
            queries.setdefault(category, []).append(query)
    return queries


def load_eval_pairs(eval_pairs_file):
    required_columns = {"qid", "doc_id", "category", "split"}
    with open(eval_pairs_file, newline="") as f:
        reader = csv.DictReader(f)
        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(f"{eval_pairs_file} is missing required columns")
        return list(reader)


def load_qrels(qrels_file):
    qrels = {}
    with open(qrels_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3:
                qid, docid, rel = parts
            else:
                raise Exception(f"incorrect line: {line.strip()}")

            if qid not in qrels:
                qrels[qid] = {}
            qrels[qid][docid] = int(rel)
    return qrels


def search(searcher, category_queries, eval_pairs, qrels, top_k=10, split="test"):
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    analyzer = Analyzer(get_lucene_analyzer())
    query_terms = {
        category: [analyzer.analyze(query) for query in phrases]
        for category, phrases in category_queries.items()
    }
    results = {}
    eval_rows = (
        row for row in eval_pairs
        if (split == "all" or row["split"] == split) and row["qid"] in qrels
    )
    for row in tqdm(eval_rows, desc=f"Searching {split} pairs"):
        qid = row["qid"]
        category = row["category"]
        if category not in query_terms:
            raise ValueError(f"No starter queries found for category {category!r}")

        doc_prefix_query = JPrefixQuery(JTerm("id", f"{row['doc_id']}_"))
        fused_scores = {}
        for terms in query_terms[category]:
            if not terms:
                continue
            content_builder = get_boolean_query_builder()
            for term in terms:
                content_builder.add(
                    JTermQuery(JTerm("contents", term)),
                    JBooleanClauseOccur.should.value,
                )

            query_builder = get_boolean_query_builder()
            query_builder.add(content_builder.build(), JBooleanClauseOccur.must.value)
            query_builder.add(doc_prefix_query, JBooleanClauseOccur.filter.value)
            hits = searcher.search(query_builder.build(), k=top_k)
            for rank, hit in enumerate(hits, start=1):
                fused_scores[hit.docid] = fused_scores.get(hit.docid, 0.0) + 1 / (60 + rank)

        results[qid] = sorted(
            fused_scores.items(),
            key=lambda result: (-result[1], result[0]),
        )[:top_k]

    if not results:
        raise ValueError(f"No qrel-backed evaluation pairs found for split {split!r}")
    return results


def compute_ndcg(results, qrels, k=10):
    if k <= 0:
        raise ValueError("k must be greater than zero")

    def dcg(relevances):
        import math

        return sum(rel / math.log2(rank + 2) for rank, rel in enumerate(relevances[:k]))

    ndcg_scores = []
    for qid, query_results in results.items():
        relevances_current = [qrels[qid].get(docid, 0) for docid, _ in query_results]
        idcg = dcg(sorted(qrels[qid].values(), reverse=True)[:k])
        if idcg == 0:
            continue
        ndcg_scores.append(dcg(relevances_current) / idcg)

    if not ndcg_scores:
        return 0.0
    return sum(ndcg_scores) / len(ndcg_scores)


def compute_precision(results, qrels, k=10):
    precision_scores = []
    for qid, query_results in results.items():
        if qid not in qrels:
            continue
        relevances_current = [qrels[qid].get(docid, 0) for docid, _ in query_results]
        # If relevances current is a list like: [0,1,0,0,1]
        # then our sum will be 2 relevant docs
        rel = 0
        for relevance in relevances_current:
            if relevance > 0:
                rel += 1
        precision = rel / k

        # now we have the precicision for one result, add it to a list
        precision_scores.append(precision)

    # now that we have a list of all the precision scores, calculate avg precision
    return sum(precision_scores) / len(precision_scores)


def main(k=None, b=None, split="test"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.join(script_dir, "data", "processed")
    corpus_dir = os.path.join(base_dir, "corpus")
    corpus_file = os.path.join(corpus_dir, "passages.jsonl")
    query_file = os.path.join(base_dir, "queries.tsv")
    qrels_file = os.path.join(base_dir, "qrels.txt")
    eval_pairs_file = os.path.join(base_dir, "eval_pairs.csv")
    index_dir = os.path.join(script_dir, "indexes", "clausefinder_passages")

    if not os.path.isfile(corpus_file):
        raise FileNotFoundError(f"Processed corpus not found: {corpus_file}")

    build_index(corpus_dir, index_dir)
    category_queries = load_queries(query_file)
    qrels = load_qrels(qrels_file)
    eval_pairs = load_eval_pairs(eval_pairs_file)

    searcher = LuceneSearcher(index_dir)
    if k is not None or b is not None:
        searcher.set_bm25(
            k1=0.9 if k is None else k,
            b=0.4 if b is None else b,
        )

    top_k = 10
    results = search(
        searcher,
        category_queries,
        eval_pairs,
        qrels,
        top_k=top_k,
        split=split,
    )
    ndcg = compute_ndcg(results, qrels, k=top_k)
    precision = compute_precision(results, qrels, k=top_k)
    print(f"Evaluated queries: {len(results)} ({split})")
    print(f"NDCG@{top_k}: {ndcg:.4f}")
    print(f"Precision@{top_k}: {precision:.4f}")

    result_file = os.path.join(script_dir, f"results_{split}.json")
    with open(result_file, "w") as f:
        json.dump(
            {"results": results, "ndcg": ndcg, "precision": precision},
            f,
            indent=2,
        )
    print(f"Saved results to {result_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Search processed ClauseFinder passages and evaluate the rankings "
            "against the prepared qrels."
        ),
        add_help=True,
    )
    parser.add_argument(
        "--k",
        type=float,
        help="BM25 k1 parameter, controlling term-frequency saturation.",
    )
    parser.add_argument(
        "--b",
        type=float,
        help="BM25 b parameter, controlling document-length normalization.",
    )
    parser.add_argument(
        "--split",
        choices=["dev", "test", "all"],
        default="test",
        help="Evaluation split: use dev for tuning and test for final evaluation.",
    )
    args = parser.parse_args()
    main(k=args.k, b=args.b, split=args.split)
