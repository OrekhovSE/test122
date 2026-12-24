docker compose exec -T postgres sh -c \
'exec psql -X -v ON_ERROR_STOP=1 -P pager=off -U "$POSTGRES_USER" -d "$POSTGRES_DB"' <<'SQL'
WITH dates AS (
    SELECT
        DATE '2026-12-01' AS date_from,
        DATE '2026-12-24' AS date_to
),
period AS (
    SELECT
        date_from::timestamp
            AT TIME ZONE 'Asia/Vladivostok' AS start_at,
        (date_to + 1)::timestamp
            AT TIME ZONE 'Asia/Vladivostok' AS end_at
    FROM dates
),
events AS (
    SELECT
        h.created_at,
        h.raw_text,
        h.normalized_text,
        TRUE AS returned_number
    FROM recognition_history h
    CROSS JOIN period p
    WHERE h.endpoint = 'RecognizeContainerNumber'
      AND h.status = 'DONE'
      AND h.created_at >= p.start_at
      AND h.created_at < p.end_at

    UNION ALL

    SELECT
        f.created_at,
        f.raw_text,
        f.normalized_text,
        FALSE AS returned_number
    FROM recognition_failures f
    CROSS JOIN period p
    WHERE f.endpoint = 'RecognizeContainerNumber'
      AND f.created_at >= p.start_at
      AND f.created_at < p.end_at
),
prepared AS (
    SELECT
        (created_at AT TIME ZONE 'Asia/Vladivostok')::date AS day,
        returned_number,
        UPPER(BTRIM(COALESCE(raw_text, '')))
            NOT IN ('', 'NOT_FOUND', 'NOTFOUND') AS has_text,
        REGEXP_REPLACE(
            UPPER(COALESCE(normalized_text, '')),
            '[^A-Z0-9]', '', 'g'
        ) AS code
    FROM events
),
checked AS (
    SELECT *,
        CASE
            WHEN returned_number
             AND code ~ '^[A-Z]{3}[UJZ][0-9]{7}$'
            THEN (
                SELECT MOD(MOD(SUM(
                    CASE
                        WHEN SUBSTR(code, i, 1) BETWEEN '0' AND '9'
                        THEN ASCII(SUBSTR(code, i, 1)) - 48
                        ELSE ASCII(SUBSTR(code, i, 1)) - 55
                           + (ASCII(SUBSTR(code, i, 1)) - 56) / 10
                    END * (1 << (i - 1))
                ), 11), 10)
                FROM GENERATE_SERIES(1, 10) AS n(i)
            ) = ASCII(SUBSTR(code, 11, 1)) - 48
            ELSE FALSE
        END AS iso_valid
    FROM prepared
)
SELECT
    CASE
        WHEN GROUPING(day) = 1 THEN 'ИТОГО'
        ELSE TO_CHAR(day, 'YYYY-MM-DD')
    END AS "Дата",
    COUNT(*) AS "Всего",
    COUNT(*) FILTER (WHERE has_text) AS "Что-то прочитано",
    COUNT(*) FILTER (WHERE returned_number) AS "Получен номер",
    COUNT(*) FILTER (WHERE iso_valid) AS "Прошли ISO",
    COUNT(*) FILTER (
        WHERE returned_number AND NOT iso_valid
    ) AS "Получен номер, не прошёл ISO",
    COUNT(*) FILTER (
        WHERE NOT returned_number
    ) AS "Без номера",
    COALESCE(ROUND(
        100.0 * COUNT(*) FILTER (WHERE iso_valid)
        / NULLIF(COUNT(*), 0), 2
    ), 0) AS "Успешность ISO, %"
FROM checked
GROUP BY GROUPING SETS ((), (day))
ORDER BY GROUPING(day) DESC, day;
SQL
