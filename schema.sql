-- Banking Analytics Platform: schema for the Berka (PKDD'99 Financial) dataset.
-- Re-runnable: drops and recreates all eight tables.
-- Usage: psql -h /tmp -d bank_db -f schema.sql

DROP TABLE IF EXISTS trans    CASCADE;
DROP TABLE IF EXISTS orders   CASCADE;
DROP TABLE IF EXISTS loan     CASCADE;
DROP TABLE IF EXISTS card     CASCADE;
DROP TABLE IF EXISTS disp     CASCADE;
DROP TABLE IF EXISTS client   CASCADE;
DROP TABLE IF EXISTS account  CASCADE;
DROP TABLE IF EXISTS district CASCADE;

-- 77 Czech districts with demographic and economic data (original columns A1..A16)
CREATE TABLE district (
    district_id              INTEGER PRIMARY KEY,   -- A1
    name                     TEXT NOT NULL,         -- A2
    region                   TEXT NOT NULL,         -- A3
    population               INTEGER,               -- A4  inhabitants
    municipalities_lt_500    INTEGER,               -- A5  municipalities with < 499 inhabitants
    municipalities_500_1999  INTEGER,               -- A6
    municipalities_2000_9999 INTEGER,               -- A7
    municipalities_gt_10000  INTEGER,               -- A8
    num_cities               INTEGER,               -- A9
    urban_ratio              NUMERIC(5,1),          -- A10 % of urban inhabitants
    avg_salary               INTEGER,               -- A11 average salary (Kc)
    unemployment_95          NUMERIC(5,2),          -- A12 unemployment rate 1995 (1 missing)
    unemployment_96          NUMERIC(5,2),          -- A13 unemployment rate 1996
    entrepreneurs_per_1000   INTEGER,               -- A14
    crimes_95                INTEGER,               -- A15 crimes committed 1995 (1 missing)
    crimes_96                INTEGER                -- A16 crimes committed 1996
);

CREATE TABLE account (
    account_id  INTEGER PRIMARY KEY,
    district_id INTEGER NOT NULL REFERENCES district(district_id),
    frequency   TEXT NOT NULL,   -- Monthly / Weekly / After transaction
    date        DATE NOT NULL    -- account creation date
);

CREATE TABLE client (
    client_id   INTEGER PRIMARY KEY,
    district_id INTEGER NOT NULL REFERENCES district(district_id),
    birth_date  DATE NOT NULL,   -- decoded from birth_number
    gender      CHAR(1) NOT NULL CHECK (gender IN ('F','M'))  -- decoded from birth_number
);

-- Link between a client and an account: OWNER or DISPONENT (authorised user)
CREATE TABLE disp (
    disp_id    INTEGER PRIMARY KEY,
    client_id  INTEGER NOT NULL REFERENCES client(client_id),
    account_id INTEGER NOT NULL REFERENCES account(account_id),
    type       TEXT NOT NULL CHECK (type IN ('OWNER','DISPONENT'))
);

CREATE TABLE card (
    card_id INTEGER PRIMARY KEY,
    disp_id INTEGER NOT NULL REFERENCES disp(disp_id),
    type    TEXT NOT NULL,       -- junior / classic / gold
    issued  DATE NOT NULL
);

-- status: A finished OK, B finished not paid, C running OK, D running in debt
-- Bad loan = status B or D.
CREATE TABLE loan (
    loan_id    INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES account(account_id),
    date       DATE NOT NULL,
    amount     NUMERIC(14,2) NOT NULL,
    duration   INTEGER NOT NULL,         -- months
    payments   NUMERIC(14,2) NOT NULL,   -- monthly payment
    status     CHAR(1) NOT NULL CHECK (status IN ('A','B','C','D'))
);

-- Standing (permanent) payment orders
CREATE TABLE orders (
    order_id   INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES account(account_id),
    bank_to    TEXT NOT NULL,            -- partner bank code (anonymised)
    account_to TEXT NOT NULL,            -- partner account number
    amount     NUMERIC(14,2) NOT NULL,
    k_symbol   TEXT                      -- Insurance / Household payment / Loan payment / Leasing
);

CREATE TABLE trans (
    trans_id   INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES account(account_id),
    date       DATE NOT NULL,
    type       TEXT NOT NULL,            -- Credit / Withdrawal / Cash withdrawal
    operation  TEXT,                     -- NULL for interest and fee rows
    amount     NUMERIC(14,2) NOT NULL,
    balance    NUMERIC(14,2) NOT NULL,   -- balance after the transaction (can be negative)
    k_symbol   TEXT,
    bank       TEXT,
    account    TEXT
);

-- Indexes
CREATE INDEX idx_trans_account_date ON trans (account_id, date);
CREATE INDEX idx_trans_date         ON trans (date);
CREATE INDEX idx_loan_account       ON loan (account_id);
CREATE INDEX idx_disp_account       ON disp (account_id);
CREATE INDEX idx_disp_client        ON disp (client_id);
CREATE INDEX idx_account_district   ON account (district_id);
CREATE INDEX idx_client_district    ON client (district_id);
CREATE INDEX idx_orders_account     ON orders (account_id);
CREATE INDEX idx_card_disp          ON card (disp_id);
