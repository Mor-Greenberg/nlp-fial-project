import json
import pandas as pd
import time
import re
import os
from collections import Counter
import torch
from collections import Counter
import math
torch.set_default_device('cpu')
from transformers import pipeline

from transformers import AutoModelForCausalLM, AutoTokenizer
from utils.evaluate_results import NO_ANSWER_MARKER, evaluate_results

"""
Production-style SQuAD 2.0 extractive QA pipeline.

This module implements an extractive QA system for SQuAD2-style CSV input.
It outputs a CSV with a `final answer` column containing either:
- an answer span copied verbatim from the original context, or
- the exact marker `NO ANSWER`.

Main components:
- Context selection (sentence/chunk retrieval) to reduce noise & truncation.
- Extractive QA stage (RoBERTa SQuAD2) producing (answer, confidence).
- Guardrails (abstention rules) to reduce false positives on No-Answer cases.
- LLM fallback (Llama) constrained to extractive behavior + alignment back to context.
- CPU optimizations: thread limiting + dynamic quantization for Linear layers.

External requirements:
- HuggingFace access approval for the Meta Llama model repository .
"""



#  QA Baseline 
# RoBERTa QA model that supports impossible answers .
# Used as the first (fast) stage and provides both span + confidence score.

QA_MODEL_NAME = "deepset/roberta-base-squad2"

qa_pipe = pipeline(
    "question-answering",
    model=QA_MODEL_NAME,
    tokenizer=QA_MODEL_NAME,
    device=-1,
    handle_impossible_answer=True
)


# Model Loading & Optimization 
model_name = 'meta-llama/Llama-3.2-3B-Instruct'
tokenizer = AutoTokenizer.from_pretrained(model_name, token=True)

tokenizer.truncation_side = "left"
tokenizer.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(model_name, token=True)

model.config.pad_token_id = tokenizer.eos_token_id
tokenizer.pad_token_id = tokenizer.eos_token_id
model.eval()


#  Optimization 
try:
    # Limit threads to prevent CPU contention
    torch.set_num_threads(max(1, min(8, (os.cpu_count() or 4))))
except Exception:
    pass

model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)


def squad_qa(data_filename):


    """
    Run the QA pipeline on a SQuAD2-style CSV file and write predictions to disk.

    Parameters-
    data_filename : str
        Path to an input CSV file containing at least:
        - "context": the passage
        - "question": the question
        - "is_impossible": whether the example is unanswerable (used only for analysis/logging)

    Returns-
    str
        Path to the output CSV file. 

    High-Level Pipeline-
    For each (question, context):
    1) Rule-based shortcuts for a few frequent patterns (optional quick wins).
    2) Extractive QA with RoBERTa over a selected subset of the context.
       - If confidence is high and guardrails pass: accept.
       - If confidence is very low and lexical support is weak: return NO ANSWER.
    3) LLM fallback (Llama) constrained to extractive output:
       - Generate an answer from the selected context.
       - Align the generated text back to an exact span in the full context
         (exact match; if not found, fuzzy token-F1 match).
       - Apply guardrails; otherwise abstain.

    The system is conservative by design to improve performance on SQuAD2 "No Answer".
    """

    # Minimum RoBERTa confidence to accept a span without using LLM fallback.
    QA_ACCEPT_SCORE_ENTITY = 0.60 
    QA_ACCEPT_SCORE_OTHER  = 0.40

    # Early abstention when confidence is extremely low and lexical support is weak.
    QA_EARLY_NOANS_ENTITY = 0.20   
    QA_EARLY_NOANS_OTHER  = 0.05  

    # Minimum token-F1 threshold for fuzzy alignment of LLM output back to context.
    FINAL_SPAN_THRESHOLD = 0.70
  



    df = pd.read_csv(data_filename)
    imp = df["is_impossible"].astype(str).str.lower().eq("true")
    print(f"sample breakdown: NoAns={int(imp.sum())}, HasAns={int((~imp).sum())}, total={len(df)}")


    # text utils

    # Normalize a short model output line.
    def norm(s: str) -> str:
        s = (s or "").strip()
        s = re.sub(r"\s+", " ", s)
        s = s.strip(" \t\r\n\"'“”‘’.,;:()[]{}")
        return s

    TOKEN_RE = re.compile(
        r"(?:[A-Za-z](?:\.[A-Za-z])+\.?)|[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*"
    )

    #Tokenize text into normalized word-like tokens for overlap checks.
    def tokenize_words(s: str):
        toks = []
        for m in TOKEN_RE.finditer(s or ""):
            t = m.group(0).lower().replace(".", "")  # U.S. -> us
            if t:
                toks.append(t)
        return toks

    # Split context into sentence-like chunks for retrieval. Splits by punctuation boundaries and newlines.
    def split_chunks(context: str):
        chunks = re.split(r"(?<=[\.\!\?\;\:])\s+|\n+", context or "")
        return [c.strip() for c in chunks if c.strip()]

    MONTHS = {
        "january","february","march","april","may","june",
        "july","august","september","october","november","december"
    }

    ORDINALS = {
        "first","second","third","fourth","fifth","sixth","seventh","eighth","ninth","tenth",
        "eleventh","twelfth","thirteenth","fourteenth","fifteenth","sixteenth","seventeenth",
        "eighteenth","nineteenth","twentieth"
    }

    STOP = {
        "a","an","the","and","or","of","to","in","on","at","for","from","by","with","without","as",
        "is","are","was","were","be","been","being","that","which","who","whom","whose","what",
        "when","where","why","how","this","these","those","it","its","their","his","her"
    }



    
    NUMBER_WORDS = {
            "one","two","three","four","five","six","seven","eight","nine","ten",
            "eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen","eighteen","nineteen","twenty"
    }
    FOCUS_STOP = STOP | {
        "very","most","many","also","such","which","out","into","over","under","up","down",
        "turned","turn","turns","being","been","be","can","could","would","should",
        "there","here","then","than","this","these","those"
    }

    #Decide whether to reject a candidate span and output NO ANSWER. This function is the main false-positive filter
    def should_abstain(question: str, context_full: str, ctx_sel: str, span: str) -> bool:
        """
        True => return NO ANSWER
        False => keep span
        """

        question = question or ""
        context_full = context_full or ""
        ctx_sel = ctx_sel or ""
        span = clean_edges(span or "")

        if (not span) or span.upper() == "NO ANSWER" or span.upper() == NO_ANSWER_MARKER:
            return True

        span_low = span.lower()

        ql = question.lower().strip()
        is_entity_q = (
            ql.startswith(("where", "who", "which"))
            or ("which city" in ql) or ("which country" in ql) or ("which company" in ql)
            or ("what is the name" in ql) or ql.startswith("what name")
        )

        if len(tokenize_words(span)) <= 4 and not is_entity_q:
            pass


        if span_low in {"yes", "no", "yes or no"}:
            return False

        # Acronyms like NP / PSPACE / DVB-S2 shouldn't be blocked aggressively
        if re.fullmatch(r"[A-Z]{2,12}(?:-[A-Z0-9]{1,12})*", span):
            return False

        ql = question.lower().strip()

        def is_entity_like_span(s: str) -> bool:
            s = (s or "").strip()
            if not s:
                return False
            # Acronym / code-like (NP, PSPACE, DVB-S2)
            if re.fullmatch(r"[A-Z]{2,12}(?:-[A-Z0-9]{1,12})*", s):
                return True
            # Proper noun-ish: starts with capital OR multiword with capitals
            if s[0].isupper():
                return True
            if any(w and w[0].isupper() for w in s.split()):
                return True
            return False

        YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20\d{2})\b")
        NUM_RE  = re.compile(r"\b\d[\d,\.]*\b")

        # helpers: word-boundary checks
        def has_word(text: str, w: str) -> bool:
            return re.search(rf"\b{re.escape(w)}\b", (text or "").lower()) is not None

        def split_sents(text: str):
            parts = re.split(r"(?<=[.!?])\s+|\n+", text or "")
            return [p.strip() for p in parts if p.strip()]

        def best_support_sentence(text: str) -> str:
            sp = span.lower()
            sents = [s for s in split_sents(text) if sp in s.lower()]
            if not sents:
                return ""
            q_set = {t for t in tokenize_words(question) if t not in STOP and len(t) >= 3}
            def score(sent: str):
                s_set = {t for t in tokenize_words(sent) if t not in STOP and len(t) >= 3}
                return (len(q_set & s_set), -len(sent))
            sents.sort(key=score, reverse=True)
            return sents[0]

        sent = best_support_sentence(ctx_sel) or best_support_sentence(context_full) or ""
        if not sent:
            return True
        
        sent_l = sent.lower()
        
        # soften abstain for short, non-entity spans (saves HasAns) — but require some question overlap
        if len(tokenize_words(span)) <= 4 and (not is_entity_q):
            if span_low in sent_l:
                q_set = {t for t in tokenize_words(question) if t not in STOP and len(t) >= 3}
                s_set = {t for t in tokenize_words(sent)     if t not in STOP and len(t) >= 3}
                if len(q_set & s_set) >= 1:
                    return False


        is_entity_q = (
            ql.startswith(("where", "who", "which"))
            or ("which city" in ql) or ("which country" in ql) or ("which company" in ql)
            or ("what is the name" in ql) or ql.startswith("what name")
        )

        expects_num = (
            ql.startswith(("how many", "how much", "when"))
            or ("what year" in ql) or ("in what year" in ql)
        )

                

        anchors = set()
        anchors |= {m.group(0).lower().rstrip("'s") for m in re.finditer(r"\b[A-Z][a-z]{2,}\b", question)}
        anchors |= {m.group(0).lower() for m in re.finditer(r"\b[A-Z]{2,}\b", question)}
        anchors |= {re.sub(r"\D","", m.group(0)) for m in re.finditer(r"\b\d[\d,\.]*\b", question)}

        sent_l = sent.lower()
        #YEAR PRECISION: if question asks a specific year, span must contain that year as a whole token
        q_years = re.findall(r"\b(1[5-9]\d{2}|20\d{2})\b", ql)
        if q_years:
            # allow decade questions like "1980s"
            decade_in_q = any(re.search(rf"\b{y}s\b|\b{y}'s\b", ql) for y in q_years)
            if not decade_in_q:
                for y in q_years:
                    # require exact word-boundary match in the answer span
                    if re.search(rf"\b{re.escape(y)}\b", span) is None:
                        return True


        is_entity_q = (
            ql.startswith(("where", "who", "which"))
            or ("which city" in ql) or ("which country" in ql) or ("which company" in ql)
            or ("what is the name" in ql) or ql.startswith("what name")
        )

        expects_num = (
            ql.startswith(("how many", "how much", "when"))
            or ("what year" in ql) or ("in what year" in ql)
        )

        # if question contains strong named anchors, require them in the supporting sentence
        has_strong_anchor = any(a for a in anchors if (not a.isdigit()) and len(a) >= 3)

        if has_strong_anchor and expects_num:
            hit = 0
            for a in anchors:
                if not a:
                    continue
                if a.isdigit():
                    if a in re.sub(r"\D","", sent_l):
                        hit += 1
                else:
                    if re.search(r"\b" + re.escape(a) + r"\b", sent_l):
                        hit += 1
            if hit == 0:
                return True


        is_entity_q = (
            ql.startswith(("where", "who", "which"))
            or ("which city" in ql) or ("which country" in ql) or ("which company" in ql)
            or ("what is the name" in ql) or ql.startswith("what name")
        )

        sent_l = sent.lower()
        if is_entity_q and anchors and (not is_entity_like_span(span)):
            hit = 0
            for a in anchors:
                if not a:
                    continue
                if a.isdigit():
                    if a in re.sub(r"\D","", sent_l):
                        hit += 1
                else:
                    if re.search(r"\b" + re.escape(a) + r"\b", sent_l):
                        hit += 1
            if hit == 0:
                return True


        sent_l = sent.lower()
        # past/future contradiction 
        if has_word(ql, "past") and has_word(sent_l, "future"):
            return True
        if has_word(ql, "future") and has_word(sent_l, "past"):
            return True


        # overlap gate 
        q_set = {t for t in tokenize_words(question) if t not in STOP and len(t) >= 3}
        s_set = {t for t in tokenize_words(sent)     if t not in STOP and len(t) >= 3}

        is_entity_q = (
            ql.startswith(("where", "who")) or
            "which city" in ql or "which country" in ql or "which company" in ql or
            "what is the name" in ql or ql.startswith("what name")
        )
        expects_num = ql.startswith(("how many", "how much", "when")) or ("what year" in ql) or ("in what year" in ql)

        if q_set and len(q_set & s_set) == 0:
            if not (is_entity_q or expects_num):
                return True

        # hard negation/qualifiers must appear 
        hard_in_q = set(tokenize_words(question)) & HARD_Q_WORDS
        if hard_in_q:
            s_words = set(tokenize_words(sent))
            if (len(tokenize_words(span)) <= 6) and not (hard_in_q & s_words):
                return True

        # qualifiers that SQuAD2 loves to flip
        qual_words = ["additional", "within", "short", "dependent", "required", "never"]
        for w in qual_words:
            if has_word(ql, w) and not has_word(sent_l, w):
                # "dependent" is tricky because "independent" contains it as substring,
                # but has_word() fixes that.
                return True

        # antonym traps
        if has_word(ql, "dependent") and has_word(sent_l, "independent"):
            return True
        if has_word(ql, "short") and (has_word(sent_l, "long") or has_word(sent_l, "lengthy")):
            return True

        # definitional acronym questions: must actually define it e.g. "What does MAS stand for?"
        if ("stand for" in ql) or ("stands for" in ql) or ("abbreviat" in ql):
            acrs = re.findall(r"\b[A-Z]{2,10}\b", question)  # from original question casing
            ok_acr = any(re.search(rf"\b{re.escape(a)}\b", sent, flags=re.IGNORECASE) for a in acrs) if acrs else False
            ok_def = ("stand for" in sent_l) or ("stands for" in sent_l) or ("abbreviat" in sent_l) or ("short for" in sent_l)
            if not (ok_acr and ok_def):
                return True

        # "extend from" trap: sentence must include "from" 
        if ("extend from" in ql) and not has_word(sent_l, "from"):
            return True

        #  time/year/number constraints
        if ("what year" in ql) or ("in what year" in ql) or ("which year" in ql):
            if not YEAR_RE.search(span):
                return True

        if ql.startswith("when"):
            has_year = YEAR_RE.search(span) is not None
            has_month = any(m in span.lower() for m in MONTHS)
            if not (has_year or has_month):
                return True

        if ql.startswith("how many") or ql.startswith("how much"):
            if not looks_like_date_or_num(span):
                return True

        # numeric condition in question must appear in supporting sentence 
        q_nums = NUM_RE.findall(question)
        q_nums = [n for n in q_nums if ("," in n) or (len(re.sub(r"\D", "", n)) >= 2)]
        if q_nums:
            sent_flat = sent_l.replace(",", "")
            for n in q_nums:
                if n.replace(",", "") not in sent_flat:
                    return True

        # list questions: cardinality sanity 
        if re.search(r"\b(three|four)\b", ql):
            # "X or Y" is almost always too short for three/four
            if " or " in span_low:
                return True
            toks = tokenize_words(span)
            # still too short and no list markers
            if len(toks) <= 3 and ("," not in span) and (" and " not in span_low):
                return True

        if re.search(r"\b(two|examples)\b", ql):
            toks = tokenize_words(span)
            if len(toks) <= 2 and ("," not in span) and (" and " not in span_low) and (" or " not in span_low):
                return True


        return False
    

    # Lightweight pattern-based extractor for recurring question types.
    def rule_based_answer(question: str, context_full: str) -> str | None:
        q = question or ""
        ql = q.lower()
        ctx = context_full or ""

        STOP_RB = {
            "a","an","the","and","or","of","to","in","on","at","for","from","by","with","without","as",
            "is","are","was","were","be","been","being","that","which","who","whom","whose","what",
            "when","where","why","how","this","these","those","it","its","their","his","her"
        }


        def split_sents(text: str):
            parts = re.split(r"(?<=[.!?])\s+|\n+", text or "")
            return [p.strip() for p in parts if p.strip()]



        def best_sent_by_overlap():
            sents = split_sents(ctx)
            q_set = {t for t in tokenize_words(q) if t not in STOP_RB and len(t) >= 3}
            if not q_set or not sents:
                return ""
            best = ""
            best_score = -1
            for s in sents:
                s_set = {t for t in tokenize_words(s) if t not in STOP_RB and len(t) >= 3}
                score = len(q_set & s_set)
                if score > best_score:
                    best_score = score
                    best = s
            return best

        # year questions with census 
        year_q = any(p in ql for p in ("what year", "in what year", "which year", "from which year", "from what year"))
        if year_q and "census" in ql:
            m = re.search(r"\b(?:as of|according to|from|in)\s+the\s+(\d{4})\b[^.\n]{0,40}\bcensus\b", ctx, flags=re.IGNORECASE)
            if m:
                return m.group(1)

        #where ... fled/flee to ...
        if ql.startswith("where") and ("flee" in ql or "fled" in ql):
            m = re.search(r"\bfl(?:ee|ed)\s+to\s+([^,.;\n]+)", ctx, flags=re.IGNORECASE)
            if m:
                return clean_edges(m.group(1))

        # “independent of what?” / “bounds independent of what?” 
        if "independent of what" in ql or ("independent" in ql and "of what" in ql):
            m = re.search(r"\bindependent of\s+(?:the\s+)?([^,.;\n]+)", ctx, flags=re.IGNORECASE)
            if m:
                return clean_edges(m.group(1))

        # thesis/hypothesis: return the "<Name> thesis/hypothesis" phrase 
        if "thesis" in ql or "hypothesis" in ql:
            m = re.search(r"\b([A-Z][A-Za-z]+(?:[–-][A-Z][A-Za-z]+)?)\s+(thesis|hypothesis)\b", ctx)
            if m:
                return clean_edges(m.group(0))

        # “what type/kind of X” where X appears in context as "<modifier> X" 
        if ("what type" in ql or "what kind" in ql) and "turing machine" in ql:
            m = re.search(r"\b[Aa]n?\s+[^,.;\n]{0,60}\bTuring machine\b", ctx)
            if m:
                return clean_edges(m.group(0))

        #  “two examples ...” often answered as “A or B” in the best supporting sentence 
        if re.search(r"\b(two|three|four|examples)\b", ql):
            sent = best_sent_by_overlap()
            if sent:
                m = re.search(r"\b([A-Za-z-]+)\s+or\s+([A-Za-z-]+)\b", sent, flags=re.IGNORECASE)
                if m:
                    return f"{m.group(1)} or {m.group(2)}"

        #  “name associated with the eight ...” => grab “<Category> of <Region>” and drop the number
        # generic: number-word + "<Capitalized Phrase> of ..."
        num_words = ["one","two","three","four","five","six","seven","eight","nine","ten","eleven","twelve"]
        for w in num_words:
            if re.search(rf"\b{w}\b", ql) and "name" in ql:
                m = re.search(rf"\b{w}\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){{0,6}})\s+of\b", ctx)
                if m:
                    return clean_edges(m.group(1))
                break

        # complexity class questions: choose the class from the sentence that best matches the question 
        if "complexity class" in ql:
            best = None
            best_score = -1
            q_set = {t for t in tokenize_words(q) if t not in STOP_RB and len(t) >= 3}

            for s in split_sents(ctx):
                # candidates: "complexity class NP" OR "class P"
                cands = []
                for m in re.finditer(r"\bcomplexity class\s+([A-Z]{1,12}(?:-[A-Z0-9]{1,12})*)\b", s):
                    cands.append(m.group(1))
                for m in re.finditer(r"\bclass\s+([A-Z]{1,3})\b", s):
                    cands.append(m.group(1))

                if not cands:
                    continue

                s_set = {t for t in tokenize_words(s) if t not in STOP_RB and len(t) >= 3}
                score = len(q_set & s_set)

                if score > best_score:
                    best_score = score
                    best = cands[0]  # first candidate in best sentence

            if best:
                return best

        return None


    HARD_Q_WORDS = {"not","never","only","except"} 

    ACRONYM_RE = re.compile(r"\b(?:[A-Z]\.){2,}|[A-Z]{2,10}\b")

    
    DIRECTION_WORDS = {"north","south","southern","northern","eastern","western","central"}
    
    #Strip common leading/trailing punctuation/quotes/whitespace.
    def clean_edges(s: str) -> str:
        return (s or "").strip(" \t\r\n\"'“”‘’.,;:()[]{}")

    #Expand a location span inside a sentence by absorbing adjacent proper nouns and direction words (e.g., 'Northern', 'West').
    def expand_where_span(span: str, sent: str) -> str:
        if not sent or not span or span not in sent:
            return span
        i = sent.find(span)
        j = i + len(span)

        # expand left
        left = i
        while left > 0:
            # skip spaces
            while left > 0 and sent[left-1].isspace():
                left -= 1
            k = left
            while k > 0 and (sent[k-1].isalnum() or sent[k-1] in "-'"):
                k -= 1
            prev = clean_edges(sent[k:left])
            if not prev:
                break
            pl = prev.lower()
            if prev[0].isupper() or pl in DIRECTION_WORDS:
                left = k
            else:
                break

        # expand right
        right = j
        n = len(sent)
        while right < n:
            while right < n and sent[right].isspace():
                right += 1
            k = right
            while k < n and (sent[k].isalnum() or sent[k] in "-'"):
                k += 1
            nxt = clean_edges(sent[right:k])
            if not nxt:
                break
            nl = nxt.lower()
            if nxt[0].isupper() or nl in DIRECTION_WORDS:
                right = k
            else:
                break

        return clean_edges(sent[left:right])
    
    #Run RoBERTa SQuAD2 extractive QA on a retrieved subset of the context.
    def qa_extractive_answer(question: str, context_full: str):
        ctx_sel = select_relevant_context(question, context_full, top_k=10, max_chars=2800)
        if not ctx_sel.strip():
            return ("", 0.0, ctx_sel)

        out = qa_pipe(question=question, context=ctx_sel)
        ans = (out.get("answer") or "").strip()
        score = float(out.get("score") or 0.0)

        return (ans, score, ctx_sel)

    # Post-process an aligned span to better match question intent.
    def postprocess_span(question: str, context_full: str, span: str) -> str:
        span = clean_edges(span)
        ql = (question or "").lower().strip()

        year_q = any(p in ql for p in (
            "what year", "in what year",
            "which year", "in which year",
            "from which year", "from what year"
        ))
        expects_num = ql.startswith("when") or ql.startswith("how many") or ql.startswith("how much") or year_q
        if expects_num:
            month_re = r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
            m = re.search(rf"\b\d{{1,2}}\s+{month_re}\s+\d{{4}}\b", span, flags=re.IGNORECASE)
            if m: return m.group(0)
            m = re.search(r"\b(1[5-9]\d{2}|20\d{2})\b", span)
            if m: return m.group(0)
            m = re.search(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b", span)
            if m: return m.group(0)


        m = re.search(r"\b(" + "|".join(sorted(NUMBER_WORDS)) + r")\b", span, flags=re.IGNORECASE)
        if m:
            return m.group(1)
        # ranking => רק ordinal
        if any(k in ql for k in ("rank", "ranking", "busiest", "position", "order")):
            sent = sentence_containing_span_best(context_full, span, question) or span
            m = re.search(r"\b(" + "|".join(sorted(ORDINALS)) + r")\b", sent, flags=re.IGNORECASE)
            if m:
                return m.group(0)
            
        if ("what kind" in ql) or ("what type" in ql) or ("what sort" in ql):
            toks_ = span.split()
            for L in range(1, 4):
                suf = " ".join(toks_[-L:])
                if suf and suf in context_full:
                    return suf

        if ql.startswith("where") or ("which city" in ql):
            sent = sentence_containing_span_best(context_full, span, question) or ""
            span2 = expand_where_span(span, sent) if sent else span

            loc_pat = r"(?:north|south|southern|northern|eastern|western|central)\s+[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3}|[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3}"
            locs = re.findall(loc_pat, span2)
            if locs:
                return clean_edges(locs[-1])

            if span2 and span2 in context_full:
                return span2

        sent = sentence_containing_span_best(context_full, span, question) or span
        sl = sent.lower()
        ql = (question or "").lower()

        if "border" in ql:
            m = re.search(r"\b([A-Z][^.\n]*?\bborder)\b", sent)
            if m:
                return clean_edges(m.group(1))
            

        if ("business district" in ql) and ("what is the name" in ql):
            qlow = (question or "").lower()
            cands = []
            for m in re.finditer(r"\b[A-Z][A-Za-z/]*(?:\s+[A-Z][A-Za-z/]*(?:/[A-Z][A-Za-z/]+)*){0,6}\b", sent):
                name = clean_edges(m.group(0))
                if not name:
                    continue
                if name.lower() in qlow:
                    continue
                cands.append(name)

            for kw in ("Centre", "Center", "District", "Riverside", "Town"):
                for c in cands:
                    if kw.lower() in c.lower():
                        return c
            if cands:
                return cands[0]

            
        if "abbreviat" in ql or "abbreviation" in ql:
            m = re.search(r"\babbreviat\w*\s+(?:as|to)\s+([A-Za-z0-9-]{2,12})\b",
                        sent, flags=re.IGNORECASE)
            if m:
                return m.group(1)

            # fallback
            m = re.search(r"\b([A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b", sent)
            if m:
                return m.group(1)

            # fallback: ALLCAPS acronym
            m = re.search(r"\b([A-Z]{2,10})\b", sent)
            if m:
                return m.group(1)


        if "standard" in ql:
            m = re.search(r"\buses?\s+(?:the\s+)?([A-Z]{2,}(?:-[A-Z0-9]+)*)\s+standard\b",
                        sent, flags=re.IGNORECASE)
            if m:
                return m.group(1)

            # fallback
            m = re.search(r"\b([A-Z]{2,}(?:-[A-Z0-9]+)*)\s+standard\b", sent)
            if m:
                return m.group(1)
            

        if "kind of climate" in ql or "type of climate" in ql:
            sent2 = sentence_containing_span_best(context_full, span, question) or span
            m = re.search(r"\b(a\s+|an\s+|the\s+)?([A-Za-z]+)\s+climate\b", sent2, flags=re.IGNORECASE)
            if m:
                return m.group(2)

        if "kind of sport" in ql or "type of sport" in ql:
            sent2 = sentence_containing_span_best(context_full, span, question) or span
            m = re.search(r"\b([A-Za-z]+)\s+sports\b", sent2, flags=re.IGNORECASE)
            if m:
                return m.group(1)
            

        if "formerly known" in ql:
            m = re.search(r"\bformerly\s+known\s+as\s+([^.\n]+)", sent, flags=re.IGNORECASE)
            if m:
                return clean_edges(m.group(1))

        if "lower part of" in ql:
            m = re.search(r"\blower\s+part\s+of\s+([^.\n]+)", sent, flags=re.IGNORECASE)
            if m:
                return clean_edges(m.group(1))

        if ("thesis" in ql) or ("hypothesis" in ql):
            m = re.search(r"\b([A-Z][A-Za-z]+(?:[–-][A-Z][A-Za-z]+)?)\s+(thesis|hypothesis)\b", sent)
            if m:
                return clean_edges(m.group(0))

        if "border" in ql:
            m = re.search(r"\b(?:is|was)\s+(?:the\s+)?([^.\n]*?\bborder)\b", sent)
            if m:
                return clean_edges(m.group(1))




        return span


    def extract_acronyms(q: str):
        # U.S. -> US
        return [m.group(0).replace(".", "") for m in ACRONYM_RE.finditer(q or "")]



    #Split context into sentence-like strings using punctuation/newlines.
    def all_sentences(context: str):
        parts = re.split(r"(?<=[.!?])\s+|\n+", context or "")
        return [p.strip() for p in parts if p.strip()]

    #Among sentences containing `span`, choose the one with highest token overlap with the question (ties broken by shorter sentence).
    def sentence_containing_span_best(context: str, span: str, question: str) -> str:
        if not context or not span:
            return ""
        span_low = span.lower()
        sents = [s for s in all_sentences(context) if span_low in s.lower()]
        if not sents:
            return ""

        q_set = set(t for t in tokenize_words(question) if t not in STOP and len(t) >= 3)

        def score(sent):
            s_set = set(t for t in tokenize_words(sent) if t not in STOP and len(t) >= 3)
            return (len(q_set & s_set), -len(sent)) 

        sents.sort(key=score, reverse=True)
        return sents[0]




    # Heuristic: return True if text contains digits, month names, or number words.
    def looks_like_date_or_num(text: str) -> bool:
        if re.search(r"\d", text):
            return True
        if re.search(r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b", text, flags=re.IGNORECASE):
            return True
        if re.search(r"\b(" + "|".join(sorted(NUMBER_WORDS)) + r")\b", text, flags=re.IGNORECASE):
            return True
        return False

    #  retrieval 
 
    #Pick the single most relevant sentence to the question by token overlap. Used to generate additional relaxed candidates when global overlap is weak.
    def best_focus_sentence(ctx: str, question: str) -> str:
        sents = re.split(r"(?<=[.!?])\s+|\n+", ctx or "")
        sents = [s.strip() for s in sents if s.strip()]
        if not sents:
            return ""
        q_set = {t for t in tokenize_words(question) if t not in STOP and (len(t) >= 3 or t.isdigit())}

        def score(sent: str):
            s_set = {t for t in tokenize_words(sent) if t not in STOP and (len(t) >= 3 or t.isdigit())}
            return (len(q_set & s_set), -len(sent))

        sents.sort(key=score, reverse=True)
        return sents[0]

    #Detect 'type/kind/sort' questions where a short descriptor may be valid.
    def expects_descriptor(question: str) -> bool:
        ql = (question or "").lower()
        return (
            ("what kind" in ql) or ("what type" in ql) or ("what sort" in ql) or
            ("kind of" in ql) or ("type of" in ql) or ("sort of" in ql)
        )

    #Generate candidate spans from the most relevant sentence even if global overlap is weak.
    def build_focus_candidates(question: str, focus: str, max_len_words: int = 6):
   
        q_tokens = set(tokenize_words(question))
        fm = list(TOKEN_RE.finditer(focus or ""))
        out = set()

        for i in range(len(fm)):
            for L in range(1, max_len_words + 1):
                j = i + L
                if j > len(fm):
                    break
                span = focus[fm[i].start():fm[j-1].end()].strip(" \t\r\n\"'“”‘’.,;:()[]{}")
                if not span:
                    continue
                if len(span) > 120 or len(span.split()) > 18:
                    continue

                toks = [m.group(0).lower().replace(".", "") for m in fm[i:j]]
                if all(t in FOCUS_STOP for t in toks):
                    continue

                if not any((t.isdigit() or len(t) >= 3) and t not in FOCUS_STOP and t not in q_tokens for t in toks):
                    continue


                if len(span.split()) == 1 and not expects_descriptor(question):
                    w = span.strip()
                    wl = w.lower()
                    if not (
                        w.isdigit()
                        or wl in NUMBER_WORDS
                        or wl in ("yes", "no")
                        or re.fullmatch(r"[A-Z]{2,12}(?:-[A-Z0-9]{1,12})*", w)
                        or w[0].isupper()
                    ):
                        continue

                out.add(span)

        def rank(c: str):
            wc = len(c.split())
            return (0 if wc >= 2 else 1, wc, len(c))
        return sorted(out, key=rank)


    # Retrieve a compact context subset for faster and more reliable inference.
    # Central safety mechanism for SQuAD2.0:
    # Reject candidate spans if they:
    # - violate required qualifiers (e.g., dependent vs independent),
    # - fail year/number constraints,
    # - contradict the question (past vs future),
    # - miss essential anchors from the question,
    # - are likely a false positive.
    # If rejected -> return "NO ANSWER".

    def select_relevant_context(question: str, context_full: str, top_k: int = 10, max_chars: int = 2600) -> str:
        context_full = context_full or ""

        q_tokens = [w for w in tokenize_words(question)
                    if w not in STOP and (len(w) >= 3 or w.isdigit())]
        q_tokens += [a.lower() for a in extract_acronyms(question)]
        q_set = set(q_tokens)

        if not q_set:
            return context_full[:max_chars]

        chunks = split_chunks(context_full)
        chunk_sets = []
        df = Counter()

        for ch in chunks:
            s = set(w for w in tokenize_words(ch) if w not in STOP and (len(w) >= 3 or w.isdigit()))
            chunk_sets.append(s)
            for t in s:
                df[t] += 1

        def token_weight(t: str) -> float:
            return 1.0 / (1.0 + math.log(1.0 + df[t]))

        scored = []
        for idx, ch_set in enumerate(chunk_sets):
            ov = q_set & ch_set
            if not ov:
                continue
            score = sum(token_weight(t) for t in ov) / ((len(ch_set) ** 0.5) + 1e-6)
            scored.append((score, idx))

        if not scored:
            return context_full[:max_chars]

        scored.sort(reverse=True)
        best_idx = scored[0][1]

        idxs = []
        for j in (best_idx - 1, best_idx, best_idx + 1):
            if 0 <= j < len(chunks):
                idxs.append(j)

        for _, idx in scored[1:]:
            if idx not in idxs:
                idxs.append(idx)
            if len(idxs) >= top_k:
                break

        unique_idxs = []
        for i in idxs:
            if i not in unique_idxs:
                unique_idxs.append(i)

        if best_idx in unique_idxs:
            unique_idxs = [i for i in unique_idxs if i != best_idx] + [best_idx]

        idxs = unique_idxs
        chosen, total_len = [], 0
        for idx in idxs:
            ch = chunks[idx]
            if total_len + len(ch) + 2 > max_chars:
                continue
            chosen.append(ch)
            total_len += len(ch) + 2

        return "\n".join(chosen) if chosen else context_full[:max_chars]

    # normalization / span utils 
    def normalize_for_match(s: str):
        s = (s or "").lower()
        s = re.sub(r"(?<=[a-z])\.(?=[a-z])", "", s)
        s = re.sub(r"[^a-z0-9\-]+", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    # Build (normalized_text, index_map) to map positions in normalized text back to indices in the original string.
    def build_norm_map(original: str):
        norm_chars = []
        idx_map = []
        prev_space = True

        for i, ch in enumerate(original):
            low = ch.lower()
            if ("a" <= low <= "z") or ("0" <= low <= "9"):
                norm_chars.append(low)
                idx_map.append(i)
                prev_space = False
            else:
                if not prev_space:
                    norm_chars.append(" ")
                    idx_map.append(i)
                    prev_space = True

        joined = "".join(norm_chars)
        if not joined.strip():
            return "", []

        left = 0
        while left < len(joined) and joined[left] == " ":
            left += 1
        right = len(joined) - 1
        while right >= 0 and joined[right] == " ":
            right -= 1

        return joined[left:right + 1], idx_map[left:right + 1]

    # Align `pred` back to an exact span in `context_full` using normalized mapping.
    def extract_exact_span_from_context(pred: str, context_full: str):
        pred_n = normalize_for_match(pred)
        if not pred_n:
            return None

        ctx_n, map_n = build_norm_map(context_full)
        if not ctx_n:
            return None

        pos = ctx_n.find(pred_n)
        if pos == -1:
            return None

        start_orig = map_n[pos]
        end_norm_pos = pos + len(pred_n) - 1
        end_orig = map_n[end_norm_pos]

        span = (context_full[start_orig:end_orig + 1] or "").strip()
        return span if span else None

    #  anti-echo helpers 

    # Extract a likely entity/list-head from specific question
    def guess_entity_from_question(q: str) -> str | None:
        q = (q or "").strip()
        m = re.search(r"^(.*?)\s+is\s+an?\s+example", q, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip()

        m = re.search(r"^what are\s+(.+?)(?:\?|$)", q, flags=re.IGNORECASE)
        if m:
            first = re.split(r"\s*(?:,| and )\s*", m.group(1).strip())[0]
            return first.strip() if first.strip() else None

        return None

    def extract_label_before_of(entity: str, context_full: str, max_words: int = 6) -> str | None:
        entity_n = normalize_for_match(entity)
        if not entity_n:
            return None

        ctx_n, map_n = build_norm_map(context_full)
        if not ctx_n:
            return None

        target = f" of {entity_n}"
        pos = ctx_n.find(target)
        if pos == -1:
            return None

        end_label = pos
        start = end_label
        spaces = 0
        while start > 0 and spaces < max_words:
            start -= 1
            if ctx_n[start] == " ":
                spaces += 1
        while start < end_label and ctx_n[start] == " ":
            start += 1

        start_orig = map_n[start]
        end_orig = map_n[end_label - 1] + 1
        span = (context_full[start_orig:end_orig] or "").strip()
        span = re.sub(r"^(its|the|a|an)\s+", "", span, flags=re.IGNORECASE).strip()

        return span if span else None

    #  fuzzy alignment helpers 

    #Tokenize text while keeping character spans for each token.
    def tokenize_with_spans(text: str):
        spans = []
        tokens = []
        for m in TOKEN_RE.finditer(text or ""):
            tok = m.group(0).lower().replace(".", "")  # U.S. -> us
            tokens.append(tok)
            spans.append((m.start(), m.end()))
        return tokens, spans

    # Compute token-level F1 overlap between two token sequences.
    def token_f1(a_tokens, b_tokens):
        if not a_tokens or not b_tokens:
            return 0.0
        ca = Counter(a_tokens)
        cb = Counter(b_tokens)
        common = sum((ca & cb).values())
        if common == 0:
            return 0.0
        p = common / len(b_tokens)
        r = common / len(a_tokens)
        return 2 * p * r / (p + r)

    # Align a prediction back to context using sliding-window token F1.
    def best_fuzzy_span(pred: str, context_full: str, threshold: float):
        pred_tokens = tokenize_words(pred)
        if not pred_tokens:
            return None, 0.0

        ctx_tokens, spans = tokenize_with_spans(context_full)
        if not ctx_tokens:
            return None, 0.0

        k = len(pred_tokens)
        min_len = max(1, k - 2)
        max_len = min(24, k + 2)

        best_score = 0.0
        best_ij = None
        n = len(ctx_tokens)

        for i in range(n):
            for L in range(min_len, max_len + 1):
                j = i + L
                if j > n:
                    break
                score = token_f1(pred_tokens, ctx_tokens[i:j])
                if score > best_score:
                    best_score = score
                    best_ij = (i, j)

        if best_ij is None or best_score < threshold:
            return None, best_score

        i, j = best_ij
        start = spans[i][0]
        end = spans[j - 1][1]
        span = (context_full[start:end] or "").strip()
        return (span if span else None), best_score
    

    #Build a ranked list of extractive candidate spans from the selected context.
    def build_candidates(question: str, ctx: str, max_cands: int = 24):
        ql = (question or "").lower().strip()

        expects_year = any(p in ql for p in (
            "what year","which year","in what year","in which year","from which year","from what year"
        ))
        expects_num = (
            ql.startswith(("how many","how much","when","how long"))
            or any(k in ql for k in ("population","number of","amount of","total","percent","percentage","rate","ratio","average","age","distance","height","length","weight"))
        )
        expects_acronym = any(k in ql for k in (
            "complexity","complexity class","space","time","class","hierarchy","constrained","big o","notation","asymptotic","reduction"
        ))

        q_nums_in_q = {re.sub(r"\D","",n) for n in re.findall(r"\b\d[\d,\.]*\b", question or "")}
        q_set = {t for t in tokenize_words(question) if t not in STOP and (len(t) >= 3 or t.isdigit())}

        cands = set()

        # years / dates 
        month_re = r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
        for m in re.finditer(rf"\b\d{{1,2}}\s+{month_re}\s+\d{{4}}\b", ctx, flags=re.IGNORECASE):
            cands.add(m.group(0))
        for m in re.finditer(r"\b(1[5-9]\d{2}|20\d{2})\b", ctx):
            cands.add(m.group(0))

        #  numbers 
        for m in re.finditer(r"\b\d+(?:,\d{3})+(?:\.\d+)?\b", ctx):
            cands.add(m.group(0))
        if expects_num and not expects_year:
            for m in re.finditer(r"\b(" + "|".join(sorted(NUMBER_WORDS)) + r")\b", ctx, flags=re.IGNORECASE):
                cands.add(m.group(0))
            for m in re.finditer(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b", ctx):
                cands.add(m.group(0))

        #  acronyms / proper nouns 
        for m in re.finditer(r"\b(?:[A-Z]\.){2,}|[A-Z]{2,12}(?:-[A-Z0-9]{1,12})*\b", ctx):
            cands.add(m.group(0).replace(".",""))
        for m in re.finditer(r"\b[A-Z][A-Za-z]+(?:[-'][A-Za-z]+)?(?:\s+[A-Z][A-Za-z]+(?:[-'][A-Za-z]+)?){0,6}\b", ctx):
            cands.add(m.group(0).strip())

        #  ngrams with overlap 
        matches = list(TOKEN_RE.finditer(ctx))
        for i in range(len(matches)):
            for L in range(1, 11):
                j = i + L
                if j > len(matches):
                    break
                span = ctx[matches[i].start():matches[j-1].end()].strip(" \t\r\n\"'“”‘’.,;:()[]{}")
                if not span:
                    continue
                if len(span) > 140 or len(span.split()) > 16:
                    continue

                span_low = [m.group(0).lower().replace(".", "") for m in matches[i:j]]
                if all(w in STOP for w in span_low):
                    continue

                span_content = set(t for t in span_low if (t.isdigit() or len(t) >= 3))

                if q_set and not (span_content & q_set):
                    if expects_descriptor(question) and L == 1 and len(span_low[0]) >= 3 and span_low[0] not in STOP:
                        pass
                    elif not (L <= 3 and (any(ch.isdigit() for ch in span) or span[0].isupper())):
                        continue

                if expects_year:
                    sp = span.strip()
                    if re.fullmatch(r"\d+(?:,\d{3})*(?:\.\d+)?", sp):
                        cnum = re.sub(r"\D","", sp)
                        if not re.fullmatch(r"(1[5-9]\d{2}|20\d{2})", cnum):
                            continue

                cands.add(span)

        #  focus sentence relaxed candidates 
        focus = best_focus_sentence(ctx, question)
        focus_cands = build_focus_candidates(question, focus, max_len_words=6) if focus else []

        def cand_score(c: str) -> float:
            c_set = {t for t in tokenize_words(c) if t not in STOP and (len(t) >= 3 or t.isdigit())}
            ov = len(c_set & q_set)
            score = ov / ((len(c_set) ** 0.5) + 1e-6) if c_set else 0.0

            if expects_acronym and re.fullmatch(r"[A-Z]{2,12}(?:-[A-Z0-9]{1,12})*", c):
                score += 4.0

            if expects_num and (re.search(r"\d", c) or normalize_for_match(c) in NUMBER_WORDS):
                score += 3.0
            if expects_num and re.fullmatch(r"\d+(?:,\d{3})+(?:\.\d+)?", c):
                score += 2.0

            if expects_year:
                cnum = re.sub(r"\D","", c)
                if re.fullmatch(r"(1[5-9]\d{2}|20\d{2})", cnum):
                    score += 6.0
                else:
                    score -= 6.0
                if cnum in q_nums_in_q and not re.fullmatch(r"(1[5-9]\d{2}|20\d{2})", cnum):
                    score -= 10.0

            qlow = (question or "").lower()
            mathy = any(w in qlow for w in ("integer","integers","multiplying","squaring","algorithm","complexity","turing","machine"))
            if re.fullmatch(r"[A-Z]", c) and (not mathy):
                score -= 6.0
            return score

        global_sorted = sorted(cands, key=cand_score, reverse=True)

        final = []
        seen = set()

        max_global = max(0, max_cands - 10)  # 10 focus candidates 
        for c in global_sorted:
            key = normalize_for_match(c)
            if not key or key in seen:
                continue
            seen.add(key)
            final.append(c)
            if len(final) >= max_global:
                break

        for c in focus_cands:
            key = normalize_for_match(c)
            if not key or key in seen:
                continue
            seen.add(key)
            final.append(c)
            if len(final) >= max_cands:
                break

        if len(final) < max_cands:
            for c in global_sorted:
                key = normalize_for_match(c)
                if not key or key in seen:
                    continue
                seen.add(key)
                final.append(c)
                if len(final) >= max_cands:
                    break

        return final

    def should_use_choice(question: str) -> bool:
        return False


    #  prompting with FEW-SHOT
    SYSTEM_TEXT = (
    "You are a SQuAD2.0 EXTRACTIVE QA system. Use ONLY the provided context.\n"
    "Return ONLY the answer span copied verbatim from the context.\n"
    "If the answer is not present, output exactly: NO ANSWER\n"
    "If the question asks for a TYPE/CATEGORY (e.g., 'what kind/type', or 'What are X,Y,Z?'),\n"
    "answer with the category noun phrase from the context (e.g., 'counties'), NOT the list.\n\n"
    "Example:\n"
    "Context: Its counties of Los Angeles, Orange, San Diego...\n"
    "Question: What are Los Angeles, Orange, San Diego...?\n"
    "Answer: counties\n"
    )

    SYSTEM_TEXT_CHOICE = (
        "You are a SQuAD2.0 extractive QA system.\n"
        "Choose the best option.\n"
        "Reply with ONE NUMBER ONLY:\n"
        "0 = NO ANSWER\n"
        "1..N = the chosen candidate index\n"
    )
    #Ask the LLM to choose a candidate index (or 0 for NO ANSWER).
    def run_choice_prompt(question: str, ctx_sel: str, candidates: list[str]) -> str:
        cand_block = "\n".join([f"{i+1}. {c}" for i, c in enumerate(candidates)])

      
        ctx_short = (ctx_sel or "")[-1400:]

        messages = [
            {"role": "system", "content": SYSTEM_TEXT_CHOICE},
            {"role": "user", "content":
                f"Question:\n{question}\n\n"
                f"Context:\n{ctx_short}\n\n"
                f"CANDIDATES:\n{cand_block}\n\nAnswer:"}
        ]
        prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

        inputs = tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
            padding=False
        )

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=4,         
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )

        gen_ids = outputs[0][inputs["input_ids"].shape[-1]:]
        ans = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        ans = ans.splitlines()[0].strip()

        resp = ans.strip()
        resp_norm = normalize_for_match(resp)

        # NO ANSWER מפור
        if resp_norm in (normalize_for_match(NO_ANSWER_MARKER), "no answer"):
            return NO_ANSWER_MARKER

        for c in candidates:
            if normalize_for_match(c) == resp_norm:
                return c

        m = re.search(r"\b(\d{1,3})\b", resp)
        if not m:
            return NO_ANSWER_MARKER
        k = int(m.group(1))
        if k == 0:
            return NO_ANSWER_MARKER
        if 1 <= k <= len(candidates):
            return candidates[k - 1]
        return NO_ANSWER_MARKER

    #Ask the LLM for an extractive answer span from `context`.
    def run_one_prompt(question: str, context: str, force_copy: bool) -> str:
        context = (context or "")
        question = (question or "")

        extra = ""
        if force_copy:
            extra = (
                "\nIMPORTANT:\n"
                "- You MUST NOT guess.\n"
                "- If you cannot find an exact answer span in the context, output NO ANSWER.\n"
                "- Your Answer MUST be copied verbatim from the context.\n"
            )

        messages = [
            {"role": "system", "content": SYSTEM_TEXT + extra},
            {"role": "user", "content":
                f"Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"

            }
        ]

        prompt_text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )

        inputs = tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=1024,   
            padding=False
        )

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=32,   
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )

        gen_ids = outputs[0][inputs["input_ids"].shape[-1]:]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        if not text:
            return NO_ANSWER_MARKER

        m = re.search(r"(?im)^\s*answer\s*:\s*(.+?)\s*$", text)
        if m:
            ans = m.group(1).strip()
        else:
            #  fallback
            first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
            ans = re.sub(r"(?i)^\s*answer\s*:\s*", "", first).strip()

        ans = re.split(r"(?i)\bevidence\s*:\s*", ans)[0].strip()

        ans = norm(ans)
        if not ans:
            return NO_ANSWER_MARKER

        if ans.upper() == "NO ANSWER" or "no answer" in ans.lower():
            return NO_ANSWER_MARKER

        if len(ans.split()) > 64:
            return NO_ANSWER_MARKER

        return ans

    #Detect answer strings that look like copied fragments from the question.
    def is_echo_like(question: str, ans: str) -> bool:
        a_tokens = tokenize_words(ans)
        if not a_tokens:
            return False

        q_n = normalize_for_match(question)
        a_n = normalize_for_match(ans)
        if a_n and a_n in q_n:
            return True

        q_tokens = tokenize_words(question)
        q_set = set(q_tokens)
        a_set = set(a_tokens)

        if len(a_set) <= 10:
            overlap_ratio = len(a_set & q_set) / max(1, len(a_set))
            if overlap_ratio >= 0.80:
                return True

        # 4-gram 
        if len(a_tokens) >= 4:
            q_join = " ".join(q_tokens)
            for i in range(len(a_tokens) - 3):
                gram = " ".join(a_tokens[i:i+4])
                if gram in q_join:
                    return True

        return False

    #detect questions that typically expect entity-like answers
    def is_entity_question(question: str) -> bool:
        ql = (question or "").lower().strip()

        if ql.startswith(("who", "where", "which")):
            return True
        if ("what is the name" in ql) or ql.startswith("what name"):
            return True

        # "what <event/entity> ..." patterns
        if ql.startswith("what "):
            if re.search(r"\bwhat\s+\w+\s+earthquake\b", ql) or re.search(r"\bwhat\s+earthquake\b", ql):
                return True
            if re.search(r"\bwhat\s+(problem|region|district|machine|alphabet|standard|theorem|model)\b", ql):
                return True

        return False

    #Normalize LLM answer text prior to alignment.
    def clean_llm_answer_for_align(ans: str) -> str:
        ans = (ans or "").strip()

        # Remove common prefixes
        ans = re.sub(r'(?i)^\s*(the\s+answer\s+is\s*:?\s*)', '', ans).strip()
        ans = re.sub(r'(?i)^\s*answer\s*:\s*', '', ans).strip()

        # Strip quotes
        ans = ans.strip().strip('"').strip("'").strip()

        # Remove leading article (helps "A non-deterministic ..." vs context)
        ans = re.sub(r'(?i)^(a|an|the)\s+', '', ans).strip()

        return ans

    #  Main Decision Function 
    # model_answer() orchestrates the full pipeline:
    # (1) rule-based quick wins
    # (2) extractive QA stage with score thresholds
    # (3) conservative early abstention for low-confidence cases
    # (4) optional candidate-choice stage (if enabled)
    # (5) Llama constrained fallback + alignment + guardrails.
    
    def model_answer(question: str, context_full: str) -> str:
        question = question or ""
        context_full = context_full or ""

        # helpers

    

        def best_support_sentence(text: str, span: str) -> str:
            sp = (span or "").lower()
            if not sp:
                return ""
            sents = all_sentences(text or "")
            hits = [s for s in sents if sp in s.lower()]
            if not hits:
                return ""
            q_set = {t for t in tokenize_words(question) if t not in STOP and len(t) >= 3}

            def score(sent: str):
                s_set = {t for t in tokenize_words(sent) if t not in STOP and len(t) >= 3}
                return (len(q_set & s_set), -len(sent))

            hits.sort(key=score, reverse=True)
            return hits[0]

        def lexical_confident_accept(span: str, ctx_sel: str) -> bool:
            """
            Accept even if QA score is low *when* the answer is well-supported lexically.
            This is what saves HasAns that roberta gives score~0.0 for but still extracts correctly.
            """
            sent = best_support_sentence(ctx_sel, span) or best_support_sentence(context_full, span)
            if not sent:
                return False

            q_set = {t for t in tokenize_words(question) if t not in STOP and len(t) >= 3}
            s_set = {t for t in tokenize_words(sent) if t not in STOP and len(t) >= 3}

            ov = len(q_set & s_set)

            # require at least 2 content overlaps (or 1 for very short “type/kind” answers)
            span_toks = tokenize_words(span)
            if len(span_toks) <= 4:
                return ov >= 1
            return ov >= 2


        rb = rule_based_answer(question, context_full)

                # if rule-based found something, return it immediately (after alignment)
        if rb:
            aligned_rb = extract_exact_span_from_context(rb, context_full)
            if aligned_rb is None:
                aligned_rb, _ = best_fuzzy_span(rb, context_full, threshold=0.60)

            if aligned_rb is not None:
                aligned_rb = postprocess_span(question, context_full, aligned_rb)
                if (not is_echo_like(question, aligned_rb)) and (not should_abstain(question, context_full, context_full, aligned_rb)):
                    return aligned_rb


        # "What are X,Y,Z?" => category before "of X"
        ent = guess_entity_from_question(question)
        if ent:
            label = extract_label_before_of(ent, context_full)
            if label:
                return label

        #  Extractive QA first 
        qa_ans, qa_score, ctx_sel = qa_extractive_answer(question, context_full)  # uses ctx_sel internally
        ent_q = is_entity_question(question)

        # thresholds
        thr_accept = QA_ACCEPT_SCORE_ENTITY if ent_q else QA_ACCEPT_SCORE_OTHER
        thr_noans  = QA_EARLY_NOANS_ENTITY  if ent_q else QA_EARLY_NOANS_OTHER

        # early NOANS only if (low score) AND (can't align) AND (not lexically supported)
        early_noans = False
        aligned_q = None

        if qa_ans:
            aligned_q = extract_exact_span_from_context(qa_ans, context_full)
            if aligned_q is None:
                aligned_q, _ = best_fuzzy_span(qa_ans, context_full, threshold=0.60)
            if aligned_q is not None:
                aligned_q = postprocess_span(question, context_full, aligned_q)

        #  EARLY NO ANSWER 
        if (qa_score <= thr_noans) and (not ent_q):
            if not qa_ans:
                return NO_ANSWER_MARKER

            if (aligned_q is None) or (not lexical_confident_accept(aligned_q, ctx_sel)):
                return NO_ANSWER_MARKER


        if early_noans:
            return NO_ANSWER_MARKER

        # If QA produced something alignable: decide accept
        if aligned_q:
            # never bypass should_abstain — it protects NoAns
            if qa_score >= thr_accept:
                if (not is_echo_like(question, aligned_q)) and (not should_abstain(question, context_full, ctx_sel, aligned_q)):
                    return aligned_q


            # High-confidence override (BUT still must pass should_abstain)
            if qa_score >= 0.90 and (not is_echo_like(question, aligned_q)) and (not should_abstain(question, context_full, ctx_sel, aligned_q)):
                return aligned_q

            # Low-score rescue for HasAns: if lexically very supported and guards allow it
            if lexical_confident_accept(aligned_q, ctx_sel) and (not is_echo_like(question, aligned_q)) and (not should_abstain(question, context_full, ctx_sel, aligned_q)):
                return aligned_q

        #  Fallback pipeline
        if not (ctx_sel or "").strip():
            ctx_sel = select_relevant_context(question, context_full, top_k=10, max_chars=2800)

        # (1) choice step
        if should_use_choice(question):
            candidates = build_candidates(question, ctx_sel, max_cands=24)
            if rb and rb not in candidates:
                candidates = [rb] + candidates
                candidates = candidates[:24]



            if candidates:
                ans = run_choice_prompt(question, ctx_sel, candidates)

                if ans != NO_ANSWER_MARKER:
                    aligned = extract_exact_span_from_context(ans, context_full)
                    if aligned is None:
                        aligned, _ = best_fuzzy_span(ans, context_full, threshold=0.60)

                    if aligned is not None:
                        aligned = postprocess_span(question, context_full, aligned)

                        if (not is_echo_like(question, aligned)) and (not should_abstain(question, context_full, ctx_sel, aligned)):
                            return aligned


        #  llama span fallback
        ans1 = run_one_prompt(question, ctx_sel, force_copy=True)


        if ans1 == NO_ANSWER_MARKER:

            return NO_ANSWER_MARKER

        ans1_clean = clean_llm_answer_for_align(ans1)


        if ans1 == NO_ANSWER_MARKER:
            return NO_ANSWER_MARKER

        exact = extract_exact_span_from_context(ans1_clean, context_full)
        if exact is not None:
            exact = postprocess_span(question, context_full, exact)

            if is_echo_like(question, exact):
                return NO_ANSWER_MARKER

            if should_abstain(question, context_full, ctx_sel, exact):
                return NO_ANSWER_MARKER

            return exact

        # fuzzy fallback
        ans_tokens = tokenize_words(ans1_clean)
        local_thresh = FINAL_SPAN_THRESHOLD
        if len(ans_tokens) <= 2:
            local_thresh = max(local_thresh, 0.76)
        elif len(ans_tokens) <= 4:
            local_thresh = max(local_thresh, 0.69)

        fuzzy, _ = best_fuzzy_span(ans1_clean, context_full, threshold=local_thresh)
        if fuzzy is not None:
            fuzzy = postprocess_span(question, context_full, fuzzy)

            if is_echo_like(question, fuzzy):
                return NO_ANSWER_MARKER

            if should_abstain(question, context_full, ctx_sel, fuzzy):
                return NO_ANSWER_MARKER

            return fuzzy

        return NO_ANSWER_MARKER


    #  loop 
    final_answers = []

    total = len(df)

    for i, (_, row) in enumerate(df.iterrows(), start=1):
        context = row.get("context", "")
        question = row.get("question", "")
        final_answers.append(model_answer(question, context))

        if i % 20 == 0:
            print(f"processed {i}/{total}")

    df["final answer"] = final_answers

    out_filename = data_filename.replace(".csv", "-results.csv")

    df.to_csv(out_filename, index=False)

    print(f"final answers recorded into {out_filename}")
    return out_filename

if __name__ == '__main__':
    start_time = time.time()

    with open('config.json', 'r') as json_file:
        config = json.load(json_file)

    data = pd.read_csv(config['data'])
    sample = data.sample(n=config['sample_for_solution'])  # for grading will be replaced with 'sample_for_grading'
    sample_filename = config['data'].replace('.csv', '-sample.csv')
    sample.to_csv(sample_filename, index=False)

    out_filename = squad_qa(sample_filename)  # todo: the function you implement

    eval_out = evaluate_results(out_filename, final_answer_column='final answer')
    eval_out_list = [str((k, round(v, 3))) for (k, v) in eval_out.items()]
    print('\n'.join(eval_out_list))

    elapsed_time = time.time() - start_time
    print(f"time: {elapsed_time: .2f} sec")
