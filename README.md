docker compose exec -T postgres sh -c \
'exec psql -X -v ON_ERROR_STOP=1 -P pager=off -U "$POSTGRES_USER" -d "$POSTGRES_DB"' <<'SQL'
WITH period AS (
    SELECT
        TIMESTAMPTZ '2026-12-01 00:00:00+10' AS start_at,
        TIMESTAMPTZ '2026-12-02 00:00:00+10' AS end_at
),
events AS (
    SELECT id, created_at, filename
    FROM recognition_history
    WHERE endpoint = 'RecognizeContainerNumber'
      AND status = 'DONE'

    UNION ALL

    SELECT id, created_at, filename
    FROM recognition_failures
    WHERE endpoint = 'RecognizeContainerNumber'
)
SELECT
    e.created_at AT TIME ZONE 'Asia/Vladivostok' AS "Время",
    e.filename AS "Имя фотографии"
FROM events e
CROSS JOIN period p
WHERE e.created_at >= p.start_at
  AND e.created_at < p.end_at
ORDER BY e.created_at, e.id;
SQL
