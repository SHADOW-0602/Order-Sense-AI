# Human Oversight Policy - Cancellation Risk

## Cancel-Risk Bands and Actions

Based on the Part B Stage 2 cost sweep (FN=INR 120, FP=INR 15), three risk bands are defined with corresponding human actions:

| Band | Probability Range | Action | Expected Volume (per 1,000 orders) | Cost Implication |
|------|-------------------|--------|-----------------------------------|------------------|
| **Low** | 0.00 - 0.12 | No action (auto-process) | ~880 orders | INR 0 (no intervention cost) |
| **Medium** | 0.12 - 0.30 | Proactive confirmation message (automated SMS/push) | ~95 orders | INR 1,425 (95 × INR 15) |
| **High** | 0.30 - 1.00 | Human support call (customer support agent) | ~25 orders | INR 3,000 (25 × INR 120) + agent time |

**Total Expected Cost per 1,000 orders**: INR 4,425
- Compared to no intervention (all FN): 65 × INR 120 = INR 7,800
- **Savings**: INR 3,375 per 1,000 orders (43% reduction)

---

## Band Definitions and Rationale

### Low Risk (0.00 - 0.12)
- **Threshold**: Below the cost-optimal threshold (0.12) from Part B Stage 2
- **Rationale**: Expected cost of false positive (INR 15) exceeds expected cost of false negative at this probability level
- **Action**: No human intervention; order proceeds normally
- **Monitoring**: Track actual cancellation rate in this band for calibration

### Medium Risk (0.12 - 0.30)
- **Threshold**: Between cost-optimal threshold (0.12) and high-risk boundary
- **Rationale**: Cancellation likely enough to warrant confirmation, but not certain enough for human call
- **Action**: Automated proactive confirmation (SMS/push notification)
  - Message template: "Your order #12345 has a higher cancellation risk. Please confirm you still want this order. Reply YES to confirm or NO to cancel."
  - Response window: 5 minutes
  - If no response: Escalate to High band
- **Cost**: INR 15 per confirmation (SMS/push cost + handling)

### High Risk (0.30 - 1.00)
- **Threshold**: Above 0.30 (approximately 2.5× cost-optimal threshold)
- **Rationale**: High enough probability that human intervention is cost-effective
- **Action**: Human support call
  - Support agent calls customer directly
  - Script: "Hi, this is [Name] from Order-Sense. We noticed your order #12345 might be at risk. Can I help with anything?"
  - Authority: Can offer discount (up to 20%), reschedule, or cancel per customer request
- **Cost**: INR 120 per call (agent time + phone) + potential discount cost

---

## Volume Estimates (Per 1,000 Orders)

Based on test set distribution (2,392 orders, 157 positives):

| Band | Probability Range | Expected Count | Cancellations in Band | Precision | Recall Contribution |
|------|-------------------|----------------|----------------------|-----------|---------------------|
| Low | 0.00 - 0.12 | ~880 | ~7 (0.8%) | - | 4.5% |
| Medium | 0.12 - 0.30 | ~95 | ~28 (29.5%) | 29.5% | 17.8% |
| High | 0.30 - 1.00 | ~25 | ~20 (80.0%) | 80.0% | 31.8% |
| **Total** | - | **~1,000** | **~55** | - | **54.1%** |

*Note: Remaining 45.9% of cancellations fall in Low band (below threshold)*

---

## Cost Analysis

| Scenario | Cost per 1,000 Orders |
|----------|----------------------|
| No intervention (all FN) | 65 × INR 120 = **INR 7,800** |
| Three-band policy | **INR 4,425** |
| Savings | **INR 3,375 (43% reduction)** |

**Cost Breakdown**:
- Medium band: 95 × INR 15 = INR 1,425
- High band: 25 × INR 120 = INR 3,000
- **Total**: INR 4,425

---

## Escalation Rules

| Trigger | Escalation | SLA |
|---------|-------------|-----|
| Customer requests supervisor | Transfer to team lead | Immediate |
| Customer threatens legal action | Transfer to legal team | < 1 hour |
| Customer reports safety issue | Transfer to safety team | Immediate |
| System error during call | Escalate to tech lead | < 15 min |
| Customer requests refund >20% | Manager approval | < 30 min |

---

## Monitoring and Calibration

| Metric | Target | Alert Threshold |
|--------|--------|-----------------|
| Band distribution (Low/Med/High) | ~88% / 9.5% / 2.5% | ±5% shift |
| High-band precision | > 75% | < 70% |
| Medium-band confirmation rate | > 60% | < 50% |
| High-band resolution time | < 5 min | > 8 min |
| Customer satisfaction (CSAT) | > 4.0 / 5.0 | < 3.5 |

### Monthly Calibration Review
1. Compare predicted vs actual cancellation rates per band
2. Adjust thresholds if calibration drifts >5%
3. Review cost assumptions (FN/FP costs) quarterly
4. Update volumes based on order volume trends

---

## Human Support Guidelines

### Call Script (High Band)
```
Agent: "Hi [Customer Name], this is [Agent Name] from OrderSense Support. 
We noticed your order #[order_id] might be at risk of cancellation. 
Is there anything we can help with to ensure your order goes smoothly?"

[Listen to concern]

Agent: "I can help with [specific issue]. Would you like me to [offer solution]?"
```

### Confirmation Message (Medium Band)
```
SMS: "OrderSense: Your order #[id] may be at risk. Please confirm you want this order. Reply YES to confirm or NO to cancel. Expires in 5 min."
```

### No Action (Low Band)
- Order proceeds automatically
- Standard tracking notifications apply
- Monitor for actual cancellations for model calibration

---

## Audit Requirements

| Record | Retention | Access |
|--------|-----------|--------|
| Band assignment | 90 days | Ops team, Auditors |
| Confirmation responses | 90 days | Ops team |
| Call recordings (High) | 1 year | Compliance, Legal |
| Escalation logs | 1 year | Compliance, Legal |
| Calibration reports | 2 years | ML Team, Compliance |

---

## Review Cycle

| Frequency | Activity | Owner |
|-----------|----------|-------|
| Daily | Band volume monitoring | Ops Lead |
| Weekly | Precision/recall per band | ML Engineer |
| Monthly | Threshold calibration review | ML Engineer + Product |
| Quarterly | Cost assumption review (FN/FP costs) | Product + Finance |
| Semi-annual | Full policy review | Tech Lead + Legal + Compliance |

---

## Change Management

Any changes to band thresholds, actions, or costs require:
1. ML Engineer analysis (impact on metrics)
2. Product Manager approval
3. Legal/Compliance review (if regulatory impact)
3. Staged rollout (5% → 25% → 100%)
4. Rollback plan documented

---

*Last Updated: 2026-12-09*
*Owner: Order-Sense-AI Team*
*Next Review: 2027-03-09*