SELECT n.nspname, p.proname
FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace
WHERE p.proname ILIKE '%transfer%' OR p.proname ILIKE '%stat%'
ORDER BY 2;
SELECT schemaname, viewname FROM pg_views
WHERE viewname ILIKE '%transfer%' OR viewname ILIKE '%gpu%' ORDER BY 2;
