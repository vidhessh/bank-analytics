"""AI assistant: plain-English question -> one safe SQL query -> answer in simple words.

Steps
  1. The LLM (Google Gemini) writes ONE SELECT query for the question.
  2. We check the query is safe (single SELECT, no dangerous words).
  3. We run it in a read-only transaction with a timeout and a row limit.
  4. The LLM explains the result in simple words.

The Gemini key (GEMINI_API_KEY) is loaded from the project-root .env file or the environment.
"""
import os
import re
import time
from decimal import Decimal

import requests
from dotenv import load_dotenv

# Load environment variables from the project-root .env file.
load_dotenv()

from database import run_readonly_query

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# Fast Flash-class model. Override with GEMINI_MODEL in .env if you want another one.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
# Used automatically (in this order) only if the model above is not available for your key.
GEMINI_FALLBACK_MODELS = ["gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash"]
_working_model = None  # remembers which model answered, so fallbacks are tried only once

EXAMPLE_QUESTIONS = [
    "Which region has the highest share of bad loans?",
    "What is the average loan amount by loan status?",
    "How many gold cards were issued?",
    "Which month had the highest transaction volume?",
    "Do accounts with only an owner default less than accounts with authorised users?",
]

# What the model knows about the database. Keep it short and exact.
SCHEMA = """
PostgreSQL database built from the Berka Czech banking dataset. Operational account, card, loan and transaction dates have been shifted forward by 27 years (2020-2025); underlying historical records and amounts are unchanged. Money is stored in Czech koruna (Kc).

TABLES
district(district_id, name, region, population, urban_ratio, avg_salary, unemployment_95,
         unemployment_96, entrepreneurs_per_1000, crimes_95, crimes_96, num_cities,
         municipalities_lt_500, municipalities_500_1999, municipalities_2000_9999,
         municipalities_gt_10000)
account(account_id, district_id, frequency, date)      -- date = account opening date
client(client_id, district_id, birth_date, gender)
disp(disp_id, client_id, account_id, type)             -- links a client to an account
card(card_id, disp_id, type, issued)
loan(loan_id, account_id, date, amount, duration, payments, status)
orders(order_id, account_id, bank_to, account_to, amount, k_symbol)   -- standing orders
trans(trans_id, account_id, date, type, operation, amount, balance, k_symbol, bank, account)

JOINS
loan.account_id = account.account_id          account.district_id = district.district_id
disp.account_id = account.account_id          disp.client_id = client.client_id
card.disp_id = disp.disp_id                   trans.account_id = account.account_id
client.district_id = district.district_id     orders.account_id = account.account_id

VALUES (exact text)
account.frequency: 'Monthly', 'Weekly', 'After transaction'
client.gender: 'F', 'M'
disp.type: 'OWNER', 'DISPONENT' (DISPONENT = authorised user)
card.type: 'junior', 'classic', 'gold'
loan.status: 'A' finished and paid, 'B' finished NOT paid, 'C' running OK, 'D' running in debt
trans.type: 'Credit', 'Withdrawal', 'Cash withdrawal'
trans.operation: 'Cash deposit', 'Cash withdrawal', 'Card withdrawal', 'Transfer in', 'Transfer out' (can be NULL)
trans.k_symbol: 'Insurance', 'Statement fee', 'Interest credited', 'Penalty interest',
                'Household payment', 'Pension', 'Loan payment' (often NULL)
orders.k_symbol: 'Insurance', 'Household payment', 'Loan payment', 'Leasing'

DEFINITIONS
A BAD loan has status 'B' or 'D'. A GOOD loan has status 'A' or 'C'.
Bad-loan rate = bad loans / all loans.
Transaction volume = SUM(trans.amount). Shifted operational dates run from 2020-01-01 to 2025-12-31. Client birth dates are not shifted.
"""

SQL_RULES = """You write PostgreSQL queries for the database below.
Rules:
- Return ONE SELECT query and nothing else: no explanation, no markdown, no semicolon, no comments.
- Use only the tables and columns listed. The standing-orders table is called orders.
- Use the exact text values listed. Use ROUND() for percentages and averages.
- Money is stored in Czech koruna. ALWAYS show money as US dollars: divide by 30 and round,
  for example ROUND(AVG(amount) / 30.0) AS avg_amount_usd. End money column names with _usd.
  Counts and percentages need no conversion.
- For lists, add ORDER BY and LIMIT 20 unless the question asks for everything.
- If the question cannot be answered from this data, return exactly: CANNOT_ANSWER

Example question: What is the average loan amount by status?
Example query:
SELECT status, ROUND(AVG(amount) / 30.0) AS avg_amount_usd FROM loan GROUP BY status ORDER BY status

Example question: Which region has the highest share of bad loans?
Example query:
SELECT d.region, COUNT(*) AS loans,
       ROUND(100.0 * COUNT(*) FILTER (WHERE l.status IN ('B','D')) / COUNT(*), 1) AS bad_loan_pct
FROM loan l JOIN account a ON a.account_id = l.account_id
JOIN district d ON d.district_id = a.district_id
GROUP BY d.region ORDER BY bad_loan_pct DESC LIMIT 1
"""

# Words that must never appear in a query
FORBIDDEN = [
    "insert", "update", "delete", "drop", "alter", "create", "truncate", "grant", "revoke",
    "copy", "call", "execute", "into", "set", "reset", "vacuum", "analyze", "commit",
    "rollback", "begin", "lock", "listen", "notify", "dblink", "information_schema",
]


def _thinking_config(model):
    """Keep reasoning short so answers stay fast (SQL writing needs very little thinking)."""
    if model.startswith("gemini-2.5"):
        return {"thinkingBudget": 0}
    return {"thinkingLevel": "minimal"}


_session = requests.Session()  # reuses the HTTPS connection, so later calls skip the slow handshake


def _post_gemini(model, key, payload):
    started = time.time()
    response = _session.post(
        GEMINI_URL.format(model=model),
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        json=payload,
        timeout=(10, 30),  # 10s to connect, 30s to wait for the answer
    )
    if os.getenv("GEMINI_DEBUG"):
        print(f"[gemini] {model} -> HTTP {response.status_code} in {time.time() - started:.1f}s", flush=True)
    return response


def _gemini_text(data):
    """Pull the answer text out of a Gemini response (ignores internal 'thought' parts)."""
    candidates = data.get("candidates") or []
    if not candidates:
        reason = (data.get("promptFeedback") or {}).get("blockReason")
        raise RuntimeError("The AI service returned no answer" + (f" (blocked: {reason})." if reason else "."))
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    if not text:
        raise RuntimeError(f"The AI service returned an empty answer (reason: {candidates[0].get('finishReason', 'unknown')}).")
    return text


_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
_SKIP_WORDS = ("lite", "image", "tts", "live", "audio", "embedding", "robotics", "computer", "native", "learnlm", "omni")


def _discover_models(key):
    """Ask Google which models this key can use; return Flash models for text, newest stable first."""
    try:
        r = _session.get(_MODELS_URL, headers={"x-goog-api-key": key}, params={"pageSize": 200}, timeout=(10, 20))
        if r.status_code != 200:
            return []
        found = []
        for m in r.json().get("models", []):
            name = m.get("name", "").replace("models/", "", 1)
            if "generateContent" not in m.get("supportedGenerationMethods", []):
                continue
            if "flash" not in name or any(w in name for w in _SKIP_WORDS):
                continue
            match = re.search(r"gemini-(\d+(?:\.\d+)?)-flash", name)
            version = float(match.group(1)) if match else 0.0
            stable = not any(w in name for w in ("preview", "exp", "thinking"))
            found.append((stable, version, name))
        return [name for _, _, name in sorted(found, reverse=True)]
    except Exception:
        return []


def _retry_seconds(response):
    """How many seconds Google says to wait after a 429 (0 if unknown)."""
    try:
        for d in response.json().get("error", {}).get("details", []):
            if "retryDelay" in d:
                return int(float(str(d["retryDelay"]).rstrip("s")))
    except Exception:
        pass
    return 0


def _quota_hint(response):
    """Short human-readable reason from Google's 429 reply (which limit was hit, how long to wait)."""
    try:
        err = response.json().get("error", {})
        msg = err.get("message", "").split("\n")[0][:160]
        delay = next((d.get("retryDelay") for d in err.get("details", []) if "retryDelay" in d), "")
        return f"({msg}{'; retry in ' + delay if delay else ''})"
    except Exception:
        return ""


def call_gemini(system_text, user_text, max_tokens=1500):
    """Send one request to Google Gemini and return the text of the answer."""
    global _working_model
    # The key is loaded from .env (or the process environment); never hardcode it here.
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to the project-root .env file.")

    configured = os.getenv("GEMINI_MODEL", GEMINI_MODEL)
    queue = [m for m in dict.fromkeys([_working_model, configured, *GEMINI_FALLBACK_MODELS]) if m]
    tried, errors, discovered, rate_limited = set(), [], False, False
    max_wait = long_waits = 0

    while queue:
        model = queue.pop(0)
        if model in tried:
            continue
        tried.add(model)
        payload = {
            "systemInstruction": {"parts": [{"text": system_text}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": {
                "temperature": 0,
                # Gemini counts its short thinking tokens inside this limit, so leave headroom.
                "maxOutputTokens": max_tokens + 1000,
                "thinkingConfig": _thinking_config(model),
            },
        }
        try:
            response = _post_gemini(model, key, payload)
            if response.status_code == 400 and "thinking" in response.text.lower() and "thinkingConfig" in payload["generationConfig"]:
                payload["generationConfig"].pop("thinkingConfig")  # this model does not accept the setting
                response = _post_gemini(model, key, payload)
        except requests.exceptions.RequestException as e:  # timeout / network problem
            errors.append(f"{model}: {type(e).__name__}")
        else:
            code = response.status_code
            if code == 429:  # quota is counted per model, so another model may still have room
                rate_limited = True
                wait = _retry_seconds(response)
                max_wait = max(max_wait, wait)
                errors.append(f"{model}: rate limit {_quota_hint(response)}")
                if wait > 3600:  # a wait of hours means the DAILY quota is gone
                    long_waits += 1
                    if long_waits >= 2:  # stop early instead of trying every model
                        queue.clear()
                        discovered = True
                code = None
            if code in (401, 403):
                raise RuntimeError("Google rejected the API key. Check GEMINI_API_KEY in the .env file / app secrets "
                                   "and that the Gemini API is enabled for it. Details: " + response.text[:200])
            if code is None:
                pass
            elif code in (404, 500, 502, 503, 504):  # unavailable or overloaded: try the next model
                errors.append(f"{model}: HTTP {code} {response.text[:120]!r}")
            else:
                response.raise_for_status()
                text = _gemini_text(response.json())
                _working_model = model
                return text

        if not queue and not discovered:  # nothing left: ask Google which models this key can really use
            discovered = True
            queue = [m for m in _discover_models(key) if m not in tried][:4]
            if not queue:
                errors.append("model list could not be fetched")

    if rate_limited:
        if max_wait > 3600:
            raise RuntimeError(f"The Gemini daily free quota is used up; it resets in about {max_wait / 3600:.0f} hours. "
                               "To keep using it now, enable billing in Google AI Studio. "
                               "Details: " + " | ".join(errors))
        raise RuntimeError("The AI service is rate-limited (Google quota). Wait a minute and try again. "
                           "Details: " + " | ".join(errors))
    raise RuntimeError("No Gemini model could be used. " + " | ".join(errors))


def clean_sql(text):
    """Remove markdown fences, a trailing semicolon and stray closing brackets."""
    text = re.sub(r"```(?:sql)?", "", text, flags=re.IGNORECASE).strip()
    text = text.rstrip(";").strip()
    # the model sometimes adds one ")" too many at the end
    while text.endswith(")") and text.count(")") > text.count("("):
        text = text[:-1].rstrip()
    return text


def check_sql(sql):
    """Return (True, '') if the query looks safe, otherwise (False, reason)."""
    low = sql.lower()
    if not low:
        return False, "The query is empty."
    if ";" in low:
        return False, "Only one statement is allowed."
    if "--" in low or "/*" in low:
        return False, "Comments are not allowed."
    if not (low.startswith("select") or low.startswith("with")):
        return False, "Only SELECT queries are allowed."
    for word in FORBIDDEN:
        if re.search(rf"\b{word}\b", low):
            return False, f"The word '{word}' is not allowed."
    if re.search(r"\b(pg_\w+|lo_\w+)", low):
        return False, "System functions are not allowed."
    return True, ""


def to_float(df):
    """Turn Decimal values (money) into normal numbers so tables and charts work."""
    for col in df.columns:
        values = df[col].dropna()
        if len(values) and isinstance(values.iloc[0], Decimal):
            df[col] = df[col].astype(float)
    return df


def explain(question, sql, df):
    """Ask the LLM to explain the result in simple words."""
    system_text = (
        "You explain database results to a non-technical person using clear, correctly spaced text. "
        "Use only the numbers and labels present in the query result; never invent, duplicate, or repeat a value. "
        "Money amounts are in US dollars: always include the $ symbol and comma separators, with two decimal places. "
        "When reporting more than one metric, put each metric on its own bullet line with a clear label, "
        "for example: '- **Transaction amount:** $7,483,750.00' and '- **Loan amount:** $89,397.00'. "
        "Keep place names and year labels exactly as returned. Use normal spaces between every word. "
        "The underlying records are historical Berka data with operational dates shifted forward by 27 years. "
        "Do not describe shifted dates as genuine modern bank activity or guess beyond the result."
    )
    user_text = f"Question: {question}\n\nSQL used:\n{sql}\n\nResult ({len(df)} rows):\n{df.head(20).to_string(index=False)}"
    return call_gemini(system_text, user_text, max_tokens=800)


def ask(question):
    """Answer one question. Always returns a dict with: sql, data, answer, error."""
    out = {"question": question, "sql": None, "data": None, "answer": None, "error": None}
    question = (question or "").strip()
    if not question:
        out["error"] = "Please type a question."
        return out
    if len(question) > 300:
        out["error"] = "Please keep the question under 300 characters."
        return out

    try:
        sql = clean_sql(call_gemini(SQL_RULES + SCHEMA, question))
        out["sql"] = sql

        if sql.upper().startswith("CANNOT_ANSWER"):
            out["sql"] = None
            out["answer"] = "I can't answer that from this bank data. Try asking about loans, accounts, clients, cards, districts or transactions."
            return out

        ok, reason = check_sql(sql)
        if not ok:
            out["error"] = f"The query was blocked: {reason}"
            return out

        try:
            df = run_readonly_query(sql)
        except Exception as first_error:
            # give the model ONE chance to fix its own mistake
            fix_request = (f"Question: {question}\n\nYour query:\n{sql}\n\n"
                           f"It failed with this error:\n{first_error}\n\nReturn a corrected query.")
            sql = clean_sql(call_gemini(SQL_RULES + SCHEMA, fix_request))
            out["sql"] = sql
            ok, reason = check_sql(sql)
            if not ok:
                out["error"] = f"The query was blocked: {reason}"
                return out
            df = run_readonly_query(sql)

        df = to_float(df)
        out["data"] = df
        if df.empty:
            out["answer"] = "The query ran but returned no rows."
        else:
            out["answer"] = explain(question, sql, df)
    except Exception as e:
        out["error"] = f"Something went wrong: {e}"
    return out


if __name__ == "__main__":
    import sys
    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else EXAMPLE_QUESTIONS
    for q in questions:
        result = ask(q)
        print("\nQ:", q)
        print("SQL:", result["sql"])
        print("A:", result["answer"] or result["error"])
