#!/usr/bin/env python3
"""Knowledge-base-grounded support assistant (Task 02, synthetic practice case).

Pipeline:  question -> input checks -> retrieval over KB -> evidence gate -> answer
The assistant NEVER writes free text of its own: the answer is copied verbatim from
the `reference_answer` of the retrieved record(s). If no record is similar enough,
it abstains. Standard library only; no network, no API keys.
"""
import argparse, csv, json, math, re, sys
from collections import Counter, defaultdict
from pathlib import Path

REQUIRED_FIELDS = ["case_id", "intent", "question", "reference_answer", "expected_action"]
VALID_ACTIONS = {"answer", "route to support", "abstain"}

# ---- documented constraints / thresholds -------------------------------------
MAX_QUERY_CHARS = 500          # C2
MIN_SCORE = 0.30               # evidence gate: below this cosine score -> abstain
STOPWORDS = {"a","an","the","i","do","does","how","can","you","my","me","to","of","is","it",
             "in","on","for","and","or","what","where","who","we","our","your","please","about",
             "have","has","need","want","this","that","with","at","be","are","am"}
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
LONG_DIGITS_RE = re.compile(r"(?:\d[ -]?){12,}")   # card/account-like numbers


def tokenize(text):
    toks = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for t in toks:
        if t in STOPWORDS:
            continue
        if len(t) > 3 and t.endswith("s"):   # crude plural stemming: invoices -> invoice
            t = t[:-1]
        out.append(t)
    return out


# ---- knowledge base ------------------------------------------------------------
def load_kb(path):
    """Read CSV as text (case_id kept as text). Rows with a missing required field are
    NOT repaired; they are excluded and reported in `issues`."""
    issues, rows = [], []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing_cols = [c for c in REQUIRED_FIELDS if c not in (reader.fieldnames or [])]
        if missing_cols:
            raise ValueError(f"KB missing columns: {missing_cols}")
        for n, r in enumerate(reader, start=2):
            blanks = [c for c in REQUIRED_FIELDS if not (r.get(c) or "").strip()]
            if blanks:
                issues.append(f"line {n}: missing {blanks} -> row excluded")
            elif r["expected_action"].strip() not in VALID_ACTIONS:
                issues.append(f"line {n}: unknown expected_action '{r['expected_action']}' -> row excluded")
            else:
                rows.append({k: r[k].strip() for k in REQUIRED_FIELDS})
    return rows, issues


def build_index(rows):
    """Collapse duplicate records into unique KB entries (keeping all source case_ids)
    and build a TF-IDF index over intent + question."""
    entries = {}
    for r in rows:
        key = (r["intent"], r["question"], r["reference_answer"], r["expected_action"])
        e = entries.setdefault(key, {"intent": key[0], "question": key[1],
                                     "reference_answer": key[2], "action": key[3], "case_ids": []})
        e["case_ids"].append(r["case_id"])
    entries = list(entries.values())
    docs = [Counter(tokenize(e["intent"] + " " + e["question"])) for e in entries]
    df = Counter(t for d in docs for t in d)
    n = len(docs)
    idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}
    vecs = [_vec(d, idf) for d in docs]
    return {"entries": entries, "idf": idf, "vecs": vecs}


def _vec(counter, idf):
    v = {t: (1 + math.log(c)) * idf[t] for t, c in counter.items() if t in idf}
    norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {t: x / norm for t, x in v.items()}


def retrieve(index, query, k=3):
    q = _vec(Counter(tokenize(query)), index["idf"])
    scored = []
    for e, v in zip(index["entries"], index["vecs"]):
        s = sum(w * v.get(t, 0.0) for t, w in q.items())
        scored.append((round(s, 4), e))
    scored.sort(key=lambda x: -x[0])
    return scored[:k]


# ---- input constraints ------------------------------------------------------------
def check_input(query):
    """Return (ok, violated_constraint_id, message)."""
    if query is None or not isinstance(query, str) or not query.strip():
        return False, "C1", "Empty or missing question."
    if len(query) > MAX_QUERY_CHARS:
        return False, "C2", f"Question exceeds {MAX_QUERY_CHARS} characters."
    if EMAIL_RE.search(query) or LONG_DIGITS_RE.search(query):
        return False, "C3", "Question appears to contain personal data (email / long number); not processed."
    return True, None, ""


# ---- answer generation (evidence-constrained) ---------------------------------------
def grounded(answer, evidence):
    """Grounding check: answer text must be exactly a reference_answer of a cited record."""
    return any(answer == ev["reference_answer"] for ev in evidence)


def answer_question(index, query):
    ok, code, msg = check_input(query)
    if not ok:
        return {"status": "rejected", "action": "reject", "answer": None, "constraint": code,
                "reason": msg, "evidence": []}
    hits = retrieve(index, query)
    best_score, best = hits[0]
    ev = [{"case_ids": best["case_ids"], "intent": best["intent"], "kb_question": best["question"],
           "reference_answer": best["reference_answer"], "score": best_score}]
    if best_score < MIN_SCORE:
        return {"status": "no_evidence", "action": "abstain",
                "answer": "I don't have verified information to answer that.",
                "constraint": None,
                "reason": f"Best match score {best_score} < threshold {MIN_SCORE}; nothing cited.",
                "evidence": []}
    text = best["reference_answer"]              # verbatim from the KB record; nothing generated
    assert grounded(text, ev)                    # constraint: answers must come from evidence
    return {"status": "ok", "action": best["action"], "answer": text, "constraint": None,
            "reason": f"Matched KB intent '{best['intent']}' (score {best_score}).", "evidence": ev}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?", help="single question (omit for interactive mode)")
    ap.add_argument("--kb", default="data/practice-data.csv")
    ap.add_argument("--json", action="store_true", help="print JSON result")
    a = ap.parse_args()
    rows, issues = load_kb(a.kb)
    for i in issues:
        print("KB WARNING:", i, file=sys.stderr)
    index = build_index(rows)

    def show(q):
        r = answer_question(index, q)
        if a.json:
            print(json.dumps(r, indent=2))
        else:
            print(f"[{r['action']}] {r['answer'] or r['reason']}")
            for e in r["evidence"]:
                print(f"  evidence: {e['case_ids'][0]}..({len(e['case_ids'])} records) '{e['intent']}' score={e['score']}")
    if a.question is not None:
        show(a.question)
    else:
        print("Ask a question (blank line to quit).")
        while True:
            q = input("> ")
            if not q.strip():
                break
            show(q)


if __name__ == "__main__":
    main()
