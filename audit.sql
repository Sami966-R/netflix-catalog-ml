SELECT strftime('%Y', date_added) AS year_added,
       SUM(type = 'Movie') AS movies,
       SUM(type = 'TV Show') AS shows,
       COUNT(*) AS titles
FROM catalog
GROUP BY year_added
ORDER BY year_added DESC;
