# AI Solution Design Report
## Healthcare Fraud Detection using NLP and Anomaly Detection

---

## Task 1: Business Domain — Healthcare

**Selected Domain:** Healthcare (Medical Insurance Claims)

The healthcare industry loses an estimated **$300+ billion annually** to fraudulent insurance claims globally. This includes billing for services not rendered, upcoding (billing for more expensive services than provided), duplicate claims, and identity fraud. Detecting fraud early reduces financial losses for insurers, hospitals, and ultimately patients.

---

## Task 2: Business Problem Definition

### What Problem is Being Solved?
Fraudulent medical claims are submitted to insurance companies by healthcare providers (or patients) to receive illegitimate reimbursements. These claims may involve:
- **Phantom billing**: Charging for procedures never performed
- **Upcoding**: Billing for a higher-cost procedure than was actually performed
- **Unbundling**: Splitting a single procedure into multiple claims to increase payout
- **Duplicate claims**: Submitting the same claim multiple times
- **Identity fraud**: Using stolen patient or provider credentials

### Who Are the Stakeholders?
| Stakeholder | Role |
|---|---|
| Insurance Adjusters | Primary users who review flagged claims |
| Fraud Investigators | Act on AI-flagged suspicious cases |
| Healthcare Providers | Submitters of claims (potential fraudsters or victims) |
| Patients | Whose identity/insurance may be misused |
| Insurance Company Leadership | Monitor cost savings and risk |
| Compliance & Legal Teams | Ensure regulatory and legal alignment |
| Data Science / ML Teams | Build and maintain the AI system |

### Current Manual / Traditional Process
1. Claims are submitted electronically or on paper
2. Rule-based systems flag obvious violations (e.g., duplicate claim IDs)
3. Human adjusters manually review a random sample (~5–10%) of claims
4. Suspicious claims are escalated to Special Investigations Units (SIU)
5. Investigations involve phone calls, site visits, and document verification
6. A decision is made weeks or months later — often too late to prevent payment

### Limitations of the Current Process
| Limitation | Impact |
|---|---|
| Only 5–10% of claims are reviewed | 90%+ of fraud goes undetected |
| Rule-based systems are rigid | Cannot adapt to new fraud patterns |
| Manual review is slow (days to weeks) | Payments already released before fraud is caught |
| No text/NLP analysis of clinical notes | Rich signal in free-text goes unused |
| High false positives in rules | Adjuster fatigue and burnout |
| No explainability | Investigators don't know *why* a claim was flagged |

---

## Task 3: AI Task Type

### Selected AI Task Types: **Anomaly Detection + Text Classification (NLP)**

**Primary Task:** Anomaly Detection on structured billing/claims data  
**Secondary Task:** Text Classification (NLP) on free-text clinical notes and claim descriptions

### Why This Combination?

| Task | Reason |
|---|---|
| **Anomaly Detection** | Fraud is rare and evolving — labelled fraud data is scarce. Anomaly detection finds unusual patterns without requiring complete ground truth labels |
| **Text Classification** | Clinical notes, diagnosis descriptions, and procedure justifications contain linguistic signals of fraud (inconsistencies, vague language, copied text) |
| **Hybrid approach** | Structured data (billing amounts, dates, codes) + unstructured text (notes) together give a more complete fraud signal than either alone |

**Why not pure Classification?**  
While binary classification (fraud/not fraud) is possible, it suffers from severe class imbalance (fraud is <1% of claims) and struggles to detect novel fraud patterns not seen in training data. Anomaly detection handles novelty naturally.

---

## Task 4: Data Requirement Plan

### Types of Data Required

#### Structured Data (Tabular)
| Feature | Description | Type |
|---|---|---|
| `claim_id` | Unique claim identifier | Categorical |
| `patient_id` | Anonymised patient ID | Categorical |
| `provider_id` | Healthcare provider ID | Categorical |
| `claim_date` | Date of claim submission | DateTime |
| `service_date` | Date service was rendered | DateTime |
| `icd_code` | Diagnosis code (ICD-10) | Categorical |
| `cpt_code` | Procedure code | Categorical |
| `billed_amount` | Amount billed by provider | Numerical |
| `approved_amount` | Amount approved historically | Numerical |
| `num_procedures` | Number of procedures billed | Numerical |
| `patient_age` | Patient age | Numerical |
| `patient_gender` | Patient gender | Categorical |
| `provider_specialty` | Doctor/clinic specialty | Categorical |
| `days_since_last_claim` | Claim frequency signal | Numerical |
| `claim_count_30d` | Claims from same provider in 30 days | Numerical |
| `fraud_label` | Known fraud (1) or not (0) — partial | Binary (target) |

#### Unstructured Data (Text)
| Feature | Description |
|---|---|
| `clinical_notes` | Free-text notes from physician |
| `claim_description` | Written reason for claim |
| `diagnosis_narrative` | Textual diagnosis summary |

### Data Collection Methods
- **Internal**: Insurance company's claims management system (CMS)
- **External**: CMS Medicare/Medicaid public datasets (LEIE — List of Excluded Individuals/Entities)
- **Synthetic augmentation**: SMOTE for structured fraud samples; paraphrasing models for text augmentation

### Data Quality Risks
| Risk | Mitigation |
|---|---|
| Class imbalance (fraud < 1%) | SMOTE, cost-sensitive learning, anomaly detection |
| Missing values in clinical notes | Imputation + flagging as missing |
| ICD/CPT code errors | Standardize against official code lists |
| Duplicate records | Deduplication pipeline before training |
| Concept drift (new fraud patterns) | Monthly model retraining + drift monitoring |
| Biased historical labels | Audit labels for demographic skew |
| Privacy / HIPAA compliance | Anonymization, tokenization, access controls |

---

## Task 5: Model Recommendation

### Recommended Architecture: Hybrid Two-Tower Model

#### Tower 1: Structured Data — Autoencoder + Isolation Forest
**Model:** Deep Autoencoder (neural network that learns to compress and reconstruct normal claim patterns)

```
Input (30 features) → Dense(128) → Dense(64) → Dense(32) [Bottleneck]
                    → Dense(64) → Dense(128) → Output (reconstructed)
Anomaly Score = Reconstruction Error
```

- **Why Autoencoder?** Learns what "normal" claims look like; fraudulent claims have high reconstruction error
- **Why Isolation Forest as ensemble?** Provides a second anomaly score; combining both reduces false positives
- **Training:** On legitimate claims only (unsupervised); validated with known fraud labels

#### Tower 2: Unstructured Text — BERT-based Classifier
**Model:** `bert-base-uncased` fine-tuned for binary classification (suspicious / not suspicious text)

```
Clinical Notes / Claim Text
        ↓
  BERT Tokenizer
        ↓
  BERT Encoder (12 layers, 768 hidden)
        ↓
  [CLS] token → Dense(256) → Dropout(0.3) → Dense(2)
        ↓
  Softmax → P(suspicious)
```

- **Why BERT?** Captures contextual meaning in clinical language; pre-trained on medical corpora (e.g., BioBERT variant)
- **Transfer Learning:** Fine-tune on labelled suspicious/normal claim text (even a few thousand examples is sufficient)

#### Fusion Layer: Risk Score Aggregation
```
Autoencoder Score (0–1) ──┐
Isolation Forest Score ───┤→ Weighted Ensemble → Final Fraud Risk Score (0–1)
BERT Suspicion Score ─────┘
```
- Final score > 0.7 → Flag for human review
- Final score > 0.9 → Auto-escalate to SIU

### Model Summary Table
| Component | Model | Purpose |
|---|---|---|
| Structured anomaly | Autoencoder | Detect billing pattern anomalies |
| Structured ensemble | Isolation Forest | Secondary anomaly scorer |
| Text analysis | BioBERT classifier | Flag suspicious clinical notes |
| Fusion | Weighted average | Combined fraud risk score |
| Explainability | SHAP values | Explain why a claim was flagged |

---

## Task 6: Evaluation Plan

### Technical Metrics
| Metric | Why It Matters | Target |
|---|---|---|
| **Recall (Sensitivity)** | Catching actual fraud is priority | ≥ 85% |
| **Precision** | Avoid flooding investigators with false positives | ≥ 80% |
| **F1-Score** | Harmonic balance of precision and recall | ≥ 82% |
| **AUC-ROC** | Overall discrimination ability | ≥ 0.90 |
| **False Positive Rate** | Legitimate claims wrongly flagged | ≤ 10% |
| **Reconstruction Error** | Autoencoder anomaly threshold calibration | Track distribution |

### Business Metrics
| Metric | Measurement |
|---|---|
| Fraud Dollars Recovered | $ value of confirmed fraud cases detected by AI |
| Cost per Investigation | Reduce from manual baseline |
| Claims Reviewed per Analyst per Day | Target 10x improvement |
| Time-to-Flag | From submission to fraud flag (target: < 1 hour) |
| Analyst Acceptance Rate | % of AI flags confirmed by investigators |

### Possible Failure Cases
| Failure | Description | Mitigation |
|---|---|---|
| False Negatives | Fraud missed by model | Ensemble approach + human sampling |
| False Positives | Legitimate providers flagged | Feedback loop; adjustable threshold |
| New Fraud Patterns | Model never seen this fraud type | Periodic retraining + anomaly detection |
| Biased Predictions | Certain demographics over-flagged | Fairness audit quarterly |
| Model Drift | Data distribution shifts over time | Drift detection (PSI, KS test) |

### Human Review and Validation Process
1. **Tier 1 (AI-only):** Score < 0.5 → Auto-approve
2. **Tier 2 (AI + Adjuster):** Score 0.5–0.7 → Adjuster reviews with AI explanation
3. **Tier 3 (SIU Investigation):** Score > 0.7 → Full investigation initiated
4. **Feedback loop:** Investigator outcomes feed back into model retraining monthly

---

## Task 7: Responsible AI Considerations

### 1. Bias in Data
**Risk:** Historical fraud labels may reflect biases in which providers or patient groups were investigated more, leading to over-flagging of certain demographics (e.g., small independent providers vs. large hospital chains).

**Mitigation:**
- Audit fraud labels for demographic and geographic skew
- Measure Equal Opportunity and Demographic Parity metrics across patient age, gender, and provider type
- Use fairness-aware reweighting during training

### 2. Incorrect Predictions
**Risk:** A false positive (wrongly flagging a legitimate claim) can delay patient care, damage provider reputation, and destroy trust in the system.

**Mitigation:**
- Maintain human review for all flagged cases — no automated denial based solely on AI score
- Set conservative thresholds, accepting lower precision to protect legitimate providers
- Provide clear explanations (SHAP) so investigators can override quickly

### 3. Privacy Concerns
**Risk:** Medical claims contain highly sensitive PII (Personal Health Information) protected by HIPAA (US) / DPDP Act (India) and similar regulations.

**Mitigation:**
- Anonymize all patient identifiers before model training
- Encrypt data in transit and at rest (AES-256)
- Role-based access control — only authorised staff can see raw claim data
- Audit logs for all model inference requests

### 4. Over-reliance on AI
**Risk:** Adjusters may "rubber-stamp" AI decisions without critical review, reducing human accountability.

**Mitigation:**
- Mandatory training for all AI system users on limitations
- Dashboard designed to show AI as a *recommendation*, not a verdict
- Periodic blind audits where human investigators review without AI scores

### 5. Impact on Users (Providers and Patients)
**Risk:** Providers incorrectly flagged may face payment delays, audits, or reputational damage. Patients may face treatment delays.

**Mitigation:**
- Clear appeals process for providers flagged by AI
- SLA: AI-flagged cases resolved within 5 business days
- Patient communication plan if claim delays occur

### 6. Need for Human Oversight
**Risk:** Fully automated systems without human oversight can perpetuate errors at scale.

**Mitigation:**
- Human-in-the-loop is mandatory for all flagged cases
- Monthly model performance review by Data Science + Compliance team
- Annual third-party AI ethics audit
- Model cards and data sheets published internally for transparency

---

## Task 8: Final Solution Summary

---

### One-Page Solution Summary

| | |
|---|---|
| **Domain** | Healthcare — Medical Insurance Claims |
| **Problem** | Fraudulent claims cost billions annually; manual detection covers <10% of claims with slow, inconsistent results |
| **AI Solution** | Hybrid pipeline: BioBERT (NLP on clinical notes) + Autoencoder/Isolation Forest (anomaly detection on billing data), fused into a single fraud risk score |
| **Required Data** | Structured: claim ID, ICD/CPT codes, billed amounts, provider/patient metadata. Unstructured: clinical notes, claim descriptions |
| **Model Architecture** | BioBERT fine-tuned classifier + Deep Autoencoder + Isolation Forest ensemble with SHAP explainability |
| **Expected Business Impact** | 10x increase in claims reviewed; 85%+ fraud recall; estimated $50M+ annual savings for a mid-size insurer; fraud flag turnaround < 1 hour |
| **Key Risks** | Data bias, false positives delaying care, privacy violations, model drift |
| **Mitigation Plan** | Human-in-the-loop for all flags; fairness audits; HIPAA-compliant anonymization; monthly retraining; provider appeals process |
| **Deployment** | REST API microservice; dashboard for adjusters; real-time scoring pipeline |

---

### Solution Architecture Overview

```
┌──────────────────────────────────────────────────────────────────┐
│                    CLAIM SUBMISSION                              │
│         (Structured Billing Data + Clinical Text)               │
└─────────────────────┬────────────────────────────────────────────┘
                      │
          ┌───────────┴────────────┐
          │                        │
┌─────────▼──────────┐   ┌────────▼───────────┐
│  STRUCTURED DATA   │   │  UNSTRUCTURED TEXT  │
│  PIPELINE          │   │  PIPELINE           │
│                    │   │                     │
│  Feature Eng.      │   │  BERT Tokenizer     │
│  Normalization     │   │  BioBERT Encoder    │
│  Autoencoder       │   │  Classifier Head    │
│  Isolation Forest  │   │                     │
│  Anomaly Score     │   │  Suspicion Score    │
└─────────┬──────────┘   └────────┬────────────┘
          │                        │
          └───────────┬────────────┘
                      │
            ┌─────────▼──────────┐
            │   FUSION LAYER     │
            │  Weighted Ensemble │
            │  Final Risk Score  │
            └─────────┬──────────┘
                      │
          ┌───────────┼───────────┐
          │           │           │
    Score<0.5    Score 0.5–0.7  Score>0.7
          │           │           │
    Auto-Approve  Adjuster    SIU Escalation
                  Review +
                  SHAP Report
```

---

*Report prepared for: AI Business Analyst Assignment — Part 4*  
*Domain: Healthcare | AI Tasks: Anomaly Detection + NLP Text Classification*
