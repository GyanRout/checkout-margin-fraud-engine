# Executive Decision Brief: Checkout Conversion, Margin & Fraud Triage

**Audience:** VP of Product, Finance & Risk  
**Scope:** 6-month simulated D2C checkout telemetry (~250,000 checkout attempts; synthetic benchmark for portfolio/decision-science validation)  
**Recommendation:** **HOLD** A/B rollout (fix Android SRM first) · **PATCH** Week 11 UPI latency · **GUARDRAIL** sitewide promos · **DEPLOY** cost-calibrated 3-tier fraud policy

---

## 1. Key Findings & Recommended Actions

1. **Checkout Conversion RCA — Patch `UPI` + `v4.12.0` (Week 11)**
   - **Finding:** A p99 latency spike on `UPI` orders running `v4.12.0` in Week 11 coincided with an ~18% relative drop in `paid` conversion.
   - **Action:** Coordinate with Payments/Mobile to roll back or hotfix gateway timeout/retry handling on `v4.12.0` and alert on `p99_latency_ms` by `(gateway, app_version)`.

2. **Checkout A/B Test — BLOCK Rollout Until SRM Is Resolved**
   - **Finding:** Treatment Android checkouts show an ~3.5% drop-off relative to expected 50/50 allocation (Sample Ratio Mismatch), alongside a Week 1 novelty lift and cumulative peeking risk.
   - **Action:** Do not ship the variant on conversion lift alone. Audit SDK/event ingestion on Android, re-run with pre-registered stopping rules, and evaluate net contribution margin rather than raw checkout clicks.

3. **Promo Cannibalization — Cap Blanket Discounts (Weeks 8–9)**
   - **Finding:** The 10% sitewide banner in Week 8 lifted gross top-line volume while compressing net contribution margin (`net_revenue - cogs - shipping_cost`) and pulling demand forward into a Week 9 dip.
   - **Action:** Shift from blanket sitewide banners to targeted cohort/margin-floor incentives and judge campaigns on post-promo 2-week cumulative contribution margin.

4. **Fraud & Chargeback Triage — Move Off `0.50` to Cost-Calibrated Tiers**
   - **Finding:** Chargebacks (~1.2% base rate, concentrated in high-value first-time orders, odd hours, Tier-3 mismatches, and 15-minute velocity bursts) carry asymmetric rupee loss. Ranking with calibrated `LightGBM` beats `LogisticRegression` on PR-AUC and Brier score, and optimizing thresholds against expected rupee loss beats the naive `0.50` cutoff.
   - **Action:** Deploy a 3-tier policy (`AUTO_APPROVE`, `MANUAL_REVIEW`, `BLOCK_STEPUP` via OTP/step-up auth), re-tuning thresholds whenever chargeback fees, review-queue SLAs, or margin haircuts shift.

---

## 2. Production Guardrails & Limitations

- **Label delay:** Real chargebacks arrive weeks to months after `order_ts`; use embargoed chronological splits and monitor censored cohorts before re-calibrating.
- **Feedback loops:** Hard-blocking high-risk orders censors ground truth; maintain a small randomized holdout/shadow-review slice to measure true post-intervention fraud and abandonment.
- **Drift & telemetry hygiene:** Track feature PSI (latency, velocity, `app_version`), re-verify session-to-user identity stitching, and keep all synthetic-data disclosures intact in `README.md`.