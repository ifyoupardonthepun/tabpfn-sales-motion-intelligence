-- Point-in-time historical features. Import the fictional opportunities.csv and
-- activities.csv into tables named opportunities and activities before running.
-- No future activities or final outcomes are used.
SELECT
    o.opportunity_id,
    o.decision_date,
    o.product_family,
    o.industry,
    o.region,
    o.amount_usd,
    COUNT(a.activity_id) AS prior_activity_count,
    SUM(CASE WHEN a.activity_type = 'Workshop' THEN 1 ELSE 0 END) AS prior_workshop_count,
    SUM(CASE WHEN a.activity_type = 'Architecture' THEN 1 ELSE 0 END) AS prior_architecture_count,
    SUM(CASE WHEN a.activity_type = 'MVP' THEN 1 ELSE 0 END) AS prior_mvp_count,
    SUM(CASE WHEN a.activity_type = 'Custom Demo' THEN 1 ELSE 0 END) AS prior_custom_demo_count,
    SUM(CASE WHEN a.activity_type = 'Proof of Value' THEN 1 ELSE 0 END) AS prior_proof_of_value_count,
    MAX(a.activity_date) AS last_activity_date
FROM opportunities o
LEFT JOIN activities a
    ON a.opportunity_id = o.opportunity_id
    AND a.activity_date < o.decision_date
GROUP BY o.opportunity_id, o.decision_date, o.product_family, o.industry,
         o.region, o.amount_usd;
