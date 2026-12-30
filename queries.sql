SELECT purpose, COUNT(*) AS loans, ROUND(AVG("default")*100,1) AS default_pct FROM loans GROUP BY purpose ORDER BY default_pct DESC;
SELECT status, COUNT(*) AS loans, ROUND(AVG("default")*100,1) AS default_pct FROM loans GROUP BY status ORDER BY default_pct DESC;
SELECT "default", COUNT(*) AS loans, ROUND(AVG(amount),0) AS avg_amount, ROUND(AVG(duration),1) AS avg_months FROM loans GROUP BY "default";
