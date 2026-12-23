-- Build the analysis tables with DuckDB SQL.
-- Placeholders in curly braces are filled in by src/build_panel.py from src/config.py.

-- 1. FSA x month panel: counts, adult population that month (src/parse_population.py) and annualised
--    rates per 1,000 adults (15+). The size filter uses the 2021 census count.
CREATE OR REPLACE TABLE fsa_month AS
WITH osb AS (
    SELECT
        fsa,
        make_date(year, month, 1)            AS month_start,
        coalesce(consumer_bankruptcies, 0)   AS consumer_bankruptcies,
        coalesce(consumer_proposals, 0)      AS consumer_proposals,
        coalesce(business_bankruptcies, 0) + coalesce(business_proposals, 0) AS business_total
    FROM read_parquet('{osb}')
),
-- The OSB files may leave out an FSA in a month with no filings, so build a full
-- FSA x month grid and treat a missing row as zero filings.
months AS (SELECT DISTINCT month_start FROM osb),
fsas   AS (SELECT DISTINCT fsa FROM osb),
grid   AS (SELECT fsas.fsa, months.month_start FROM fsas CROSS JOIN months)
SELECT
    g.fsa,
    g.month_start,
    coalesce(o.consumer_bankruptcies, 0)                                   AS consumer_bankruptcies,
    coalesce(o.consumer_proposals, 0)                                      AS consumer_proposals,
    coalesce(o.consumer_bankruptcies, 0) + coalesce(o.consumer_proposals, 0) AS consumer_total,
    coalesce(o.business_total, 0)                                          AS business_total,
    c.province,
    p.pop_15plus,
    1000.0 * 12 * (coalesce(o.consumer_bankruptcies, 0) + coalesce(o.consumer_proposals, 0))
        / p.pop_15plus                                                     AS consumer_rate_ann,  -- per 1,000 adults, annualised
    r.policy_rate
FROM grid g
LEFT JOIN osb o USING (fsa, month_start)
JOIN read_parquet('{census}') c ON c.fsa = g.fsa
JOIN read_parquet('{pop}') p ON p.fsa = g.fsa AND p.month_start = g.month_start
LEFT JOIN read_csv_auto('{rates}') r ON r.date = g.month_start
WHERE c.pop_15plus >= {min_pop};

-- 2. Window definitions: baseline year vs the latest 12 months available
CREATE OR REPLACE TABLE windows AS
SELECT
    make_date({baseline}, 1, 1)                          AS base_start,
    make_date({baseline}, 12, 1)                         AS base_end,
    max(month_start) - INTERVAL 11 MONTH                 AS latest_start,
    max(month_start)                                     AS latest_end
FROM fsa_month;

-- 3. One row per FSA: insolvency rate in each window and the change between them
CREATE OR REPLACE TABLE fsa_change AS
WITH w AS (SELECT * FROM windows),
agg AS (
    SELECT
        f.fsa,
        any_value(f.province)   AS province,
        avg(CASE WHEN f.month_start BETWEEN w.base_start AND w.base_end THEN pop_15plus END)           AS pop_base,
        avg(CASE WHEN f.month_start BETWEEN w.latest_start AND w.latest_end THEN pop_15plus END)       AS pop_15plus,
        sum(CASE WHEN f.month_start BETWEEN w.base_start AND w.base_end THEN consumer_total END)       AS n_base,
        sum(CASE WHEN f.month_start BETWEEN w.latest_start AND w.latest_end THEN consumer_total END)   AS n_latest,
        sum(CASE WHEN f.month_start BETWEEN w.base_start AND w.base_end THEN consumer_proposals END)   AS prop_base,
        sum(CASE WHEN f.month_start BETWEEN w.latest_start AND w.latest_end THEN consumer_proposals END) AS prop_latest,
        count(CASE WHEN f.month_start BETWEEN w.base_start AND w.base_end THEN 1 END)                  AS months_base,
        count(CASE WHEN f.month_start BETWEEN w.latest_start AND w.latest_end THEN 1 END)              AS months_latest
    FROM fsa_month f, w
    GROUP BY f.fsa
)
SELECT
    a.*,
    1000.0 * n_base   / pop_base                           AS rate_base,
    1000.0 * n_latest / pop_15plus                         AS rate_latest,
    1000.0 * n_latest / pop_15plus - 1000.0 * n_base / pop_base AS rate_change,
    -- log ratio with +0.5 smoothing so FSAs with few filings don't produce infinite changes
    ln((n_latest + 0.5) / (n_base + 0.5))                  AS log_ratio,
    prop_latest / nullif(n_latest, 0)                      AS proposal_share_latest,
    prop_base / nullif(n_base, 0)                          AS proposal_share_base
FROM agg a
WHERE months_base = 12 AND months_latest = 12;

-- 4. Province rates: every filing in the province (no size filter) over the official July 1 estimate
CREATE OR REPLACE TABLE province_month AS
WITH o AS (
    SELECT c.province, make_date(year, month, 1) AS month_start,
           sum(coalesce(consumer_bankruptcies, 0)) AS bankruptcies, sum(coalesce(consumer_proposals, 0)) AS proposals
    FROM read_parquet('{osb}') JOIN (SELECT * FROM (VALUES {letters}) AS t(letter, province)) c ON c.letter = left(fsa, 1)
    GROUP BY ALL
)
SELECT o.*, p.pop_15plus
FROM o JOIN read_parquet('{pop_province}') p USING (province, month_start)
ORDER BY province, month_start;

-- 5. National monthly series (for the trend chart)
CREATE OR REPLACE TABLE national_month AS
SELECT
    month_start,
    sum(bankruptcies + proposals)                                   AS consumer_total,
    sum(proposals)                                                  AS consumer_proposals,
    1000.0 * 12 * sum(bankruptcies + proposals) / sum(pop_15plus)   AS consumer_rate_ann,
    any_value(r.policy_rate)                                        AS policy_rate
FROM province_month
LEFT JOIN read_csv_auto('{rates}') r ON r.date = month_start
GROUP BY month_start
ORDER BY month_start;
