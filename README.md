docker compose exec -T postgres sh -c \
'exec psql -X -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"' <<'SQL'
WITH selected AS (
    SELECT id
    FROM recognition_failures
    WHERE endpoint IN (
        'RecognizeContainerNumber',
        'RecognizeContainerCropNumber'
    )
    ORDER BY created_at DESC, id DESC
    LIMIT 1000
),
deleted AS (
    DELETE FROM recognition_failures
    WHERE id IN (SELECT id FROM selected)
    RETURNING id
)
SELECT COUNT(*) AS "Удалено сбоев"
FROM deleted;
SQL
