---
name: mediacal-patient-data-generation
description: Generate realistic, clinically-coherent Vietnamese medical patient examination records in JSON format for the medical RAG (Retrieval Augmented Generation) system. This skill ensures each patient dataset maintains temporal consistency, disease progression logic, and proper schema compliance for downstream ingestion and analysis.
---

## When to Use

- **Creating test datasets** for medical RAG system validation
- **Generating diverse patient cases** for clinical workflow demos
- **Building training data** with realistic disease progressions
- **Seeding databases** for vector search and graph storage integration
- **Prototyping patient-specific scenarios** (e.g., diabetes + hypertension tracking over years)

## How to Use This Skill

### Step 1: Define Patient Cohort
Identify the number of patients (typically 1–20) and the clinical conditions to represent. Each patient should have **unique primary pathology** to maximize clinical diversity.

Example cohort:
- 10 patients representing 10 different chronic conditions
- Each patient has 2–10 examinations spanning 2–7 years
- Mix of comorbidities and treatment progression stages

### Step 2: Establish Timeline
For each patient:
1. Set **first examination date** (earliest)
2. Set **last examination date** (most recent)
3. Distribute examinations chronologically with realistic gaps (weeks to months)
4. Ensure **temporal coherence**: disease progression, medication changes, lab trend direction

### Step 3: Generate JSON Per Patient
Create one `.json` file per patient using the schema below. Follow all formatting rules and consistency requirements.

### Step 4: Validate Output
Verify:
- ✓ All arrays contain required child records (image_analyse, test, drugs)
- ✓ No duplicate ref_codes across patient files
- ✓ Lab values follow realistic trends (improving if treated, worsening if progressing)
- ✓ Medications align with diagnoses
- ✓ Dates ordered newest-to-oldest within each file

---

## Core Schema Reference

### Root Object Structure
Each JSON file is an **array of examination objects**, sorted newest-to-oldest:

```json
[
  {
    "bmi": "number (2 decimal places) — calculated or empty if weight/height missing",
    "note": "string — doctor's notes, may be empty",
    "patient_ref_code": "string — patient ID (consistent across all exams)",
    "examination_ref_code": "string — format: HSKBNT{YYYYMMDDHHmmssSSS}, unique",
    "address": "Dr.Binh_TeleClinic",
    "date_of_examination": "YYYY-MM-DD",
    "cause_of_examination": "LDKB1 | LDKB2 | LDKB3 | LDKB4 | LDKB5 | empty",
    "pathological": "string — patient symptoms (natural sentence), may be empty",
    "medical_history": "string — medical history details, empty for first visit",
    "diagnose": "string — Vietnamese clinical diagnosis",
    "summary": "string — examination results summary with highlighted findings",
    "blood_pressure": "systolic/diastolic (e.g., 125/80 mmHg)",
    "heart_rate": "bpm (e.g., 78)",
    "temperature": "°C (e.g., 36.8), may be empty (~40% of cases)",
    "breathing_rate": "per minute, often empty (~70% of cases)",
    "weight": "kg (e.g., 65.0), use '0' if not measured",
    "height": "cm (e.g., 165), use '0' if not measured",
    "examined_by": "Doctor code (e.g., BS010YY)",
    "examined_by_name": "Doctor name with credentials (e.g., BSCKII. Nguyễn Văn A)",
    "site_code": "01",
    "image_analyse": [...],
    "test": [...],
    "drugs": [...]
  }
]
```

### cause_of_examination Codes

| Code | Meaning |
|------|---------|
| LDKB1 | General health check-up |
| LDKB2 | Follow-up visit |
| LDKB3 | Requested examination |
| LDKB4 | Emergency |
| LDKB5 | Specialist visit |
| (empty) | Not specified |

### image_analyse[] — Imaging/Analysis Records

Each element represents one imaging study:

```json
{
  "image_analyse_ref_code": "format: CDHA{YYYYMMDDHHmmssSSS}",
  "examination_ref_code": "FK to examination_ref_code",
  "date_of_examination": "YYYY-MM-DD (usually ±1-3 days from exam date)",
  "action_code": "SA | XQ | NSTMH | NS | CT | MRI | ECG | Fibroscan",
  "action_name": "Display name for action_code (see mapping below)",
  "request": "Specific exam (e.g., 'Siêu âm ổ bụng tổng quát')",
  "summary": "Detailed findings with bullets and conclusion",
  "image_links": []
}
```

**Valid action_code Mappings:**
- `SA` → `Phiếu siêu âm` (Ultrasound)
- `XQ` → `Phiếu Xquang` (X-ray)
- `NSTMH` → `Nội soi tai mũi họng` (ENT endoscopy)
- `NS` → `Nội soi dạ dày` (Gastroscopy)
- `CT` → `Phiếu CT` (CT scan)
- `MRI` → `Phiếu MRI` (MRI scan)
- `ECG` → `Điện tâm đồ` (Electrocardiogram)
- `Fibroscan` → `Fibroscan` (Liver elastography)

**Summary Guidelines:**
- Abdominal ultrasound: describe each organ (liver, gallbladder, pancreas, spleen, kidneys, bladder)
- Chest X-ray: describe heart silhouette, lung fields, pleural spaces, mediastinum
- Normal findings: "chưa phát hiện thấy bất thường" or "trong giới hạn bình thường"
- Abnormal findings must correlate with diagnosis

### test[] — Laboratory Test Groups

Each element is a test panel:

```json
{
  "test_code": "format: {PREFIX}_XN{YYYYMMDDHHmmssSSS}",
  "examination_code": "FK",
  "test_ref_code": "same as test_code",
  "examination_ref_code": "FK",
  "action_code": "test panel name (e.g., 'Xét nghiệm sinh hóa')",
  "action_name": "same as action_code",
  "test_items": [...]
}
```

**Prefixes by Panel Type:**
- `XNSH` — Biochemistry
- `XNDL` — Immunology / Quantitative
- `XNDT` — Qualitative
- `XNNT` — Urinalysis
- `XNHH` — Hematology
- `XNK` — Other

### test_items[] — Individual Test Results

```json
{
  "test_item_ref_code": "format: {TEST_NAME}_{UUID}",
  "test_ref_code": "FK",
  "action_code": "test parameter name",
  "action_name": "same as action_code",
  "results": "numeric or text (DƯƠNG TÍNH | ÂM TÍNH)",
  "unit": "measurement unit",
  "normal_value": "reference range (empty for qualitative)"
}
```

**Common Lab Parameters (Biochemistry):**

| Parameter | Unit | Normal Range | Notes |
|-----------|------|--------------|-------|
| Glucose | mmol/L | 3.9–6.4 | High in diabetes, should trend down if controlled |
| HbA1c (FDA) | % | 4.0–6.5 | Diabetes control indicator (3-month average) |
| Cholesterol | mmol/L | 2.9–5.2 | High in lipid disorder |
| Triglyceride | mmol/L | < 2.3 | Often elevated with metabolic syndrome |
| HDL-Cholesterol | mmol/L | 0.9–2.0 | Should be higher |
| LDL-Cholesterol | mmol/L | 0.5–3.4 | Should be lower with statin treatment |
| AST | U/L | 4.0–45.0 | Liver enzyme, elevated in hepatitis/cirrhosis |
| ALT | U/L | 5.0–41.0 | Liver enzyme, more specific than AST |
| GGT | U/L | 0.0–50.0 | Cholestasis marker |
| Creatinine | µmol/L | 44.0–120.0 | Kidney function |
| Ure (BUN) | mmol/L | 2.5–8.3 | Kidney function |
| Acid Uric | µmol/L | 120–420 | High in gout |
| TSH | mIU/L | 0.27–4.20 | Thyroid screening |
| FT4 | pmol/L | 12.0–22.0 | Free thyroxine |
| Anti-TPO | IU/mL | < 34 | Hashimoto antibody |
| Hemoglobin | g/dL | M: 13–17 / F: 12–16 | Anemia indicator |
| Ferritin | ng/mL | M: 30–400 / F: 13–150 | Iron stores |
| CRP | mg/L | < 5.0 | Inflammation marker |
| RF | IU/mL | < 14 | Rheumatoid factor |
| Anti-CCP | U/mL | < 17 | RA-specific antibody |

**Qualitative Tests:**

| Test | Unit | Normal |
|------|------|--------|
| HBsAg (rapid) | test | ÂM TÍNH |
| HCV Ab (rapid) | test | ÂM TÍNH |
| HP (Helicobacter pylori) | test | ÂM TÍNH |
| HIV Ab (rapid) | test | ÂM TÍNH |

### drugs[] — Prescriptions

```json
{
  "drug_ref_code": "format: DTBH{YYYYMMDDHHmmssSSS}",
  "examination_ref_code": "FK",
  "notes": "special instructions for prescription",
  "drug_items": [
    {
      "drug_item_ref_code": "UUID format",
      "drug_ref_code": "FK",
      "unit_code": "Viên | Lọ | Gói | Ống",
      "unit_name": "same as unit_code",
      "supplies_code": "drug code (e.g., BH001)",
      "supplies_name": "Vietnamese trade name",
      "quantity": "total quantity (decimal)",
      "uses": "usage instructions (e.g., 'Uống 1 viên 2 lần/ngày sau ăn')"
    }
  ]
}
```

**Common Medications by Condition:**

| Condition | Drug Names | Unit | Typical Dose |
|-----------|------------|------|--------------|
| **Diabetes Type 2** | Metformin, Glimepiride, Gliclazide | Viên | 500mg–2000mg/day |
| | Insulin glargine | Ống | 10–40 IU/day |
| **Hypertension** | Amlodipine, Losartan, Valsartan | Viên | 5–10mg/day |
| | Bisoprolol, Atenolol | Viên | 5–10mg/day |
| **Dyslipidemia** | Rosuvastatin, Atorvastatin | Viên | 10–40mg/day |
| **Gout** | Allopurinol, Febuxostat | Viên | 100–300mg/day |
| | Colchicine | Viên | 0.5–1mg/day |
| **Hypothyroidism** | Levothyroxine (Euthyrox) | Viên | 25–200µg/day |
| **Gastric ulcer/HP** | Omeprazole | Viên | 20mg x2/day |
| | Clarithromycin, Amoxicillin | Viên | per HP protocol |
| | Bismuth subsalicylate | Viên | per HP protocol |
| **COPD** | Tiotropium (Spiriva), Formoterol | Máy | daily |
| | Budesonide/Formoterol (Symbicort) | Máy | per protocol |
| | Salbutamol (Ventolin) | Máy | as needed |
| **RA** | Methotrexate, Sulfasalazine | Viên | per rheum protocol |
| | Prednisone (short course) | Viên | 5–20mg/day |
| **Anemia** | Ferrous sulfate | Viên | 200–325mg/day |

---

## Realism Rules

### Vital Signs by Condition
- **Diabetes + Hypertension**: BP 140–160/90–100, HR 70–90
- **Normal**: BP 110–130/70–85, HR 60–80
- **COPD exacerbation**: RR 22–28, HR 90–110
- **Acute infection**: Temp 37.5–39.0°C

### Lab Trend Coherence
- **Well-controlled disease**: metrics trend toward normal range over time
- **Progressing disease**: metrics worsen; new diagnoses appear; complications mentioned in summary
- **Post-medication start**: expect improvement within 3–6 months
- **Medication non-compliance**: lab values remain high or worsen

### Drug-Diagnosis Alignment
Prescriptions must match diagnoses. Example:
- Diagnosis: "Đái tháo đường type 2 kiểm soát kém" (P Glucose 8.5)
- Drugs: Metformin, Insulin, possibly add Glimepiride next visit

### Empty Field Frequencies
Realistic missing data distribution:
- `temperature`: ~40% of routine follow-ups
- `breathing_rate`: ~70% (rarely measured in non-respiratory cases)
- `cause_of_examination`: ~20% (often implicit from context)
- `pathological`: ~30% (empty at routine checkups)
- `weight`/`height` = "0": ~15% (quick specialist visits)

### ref_code Format & Uniqueness
- `examination_ref_code`: `HSKBNT20260115092345123` (millisecond precision)
- `image_analyse_ref_code`: `CDHA20260115093012456`
- `test_code`: `XNSH_XN20260115092345123` (prefix + XN + timestamp)
- `drug_ref_code`: `DTBH20260115141530789`
- `test_item_ref_code`: `XN001_550E8400-E29B-41D4-A716-446655440000` (code_UUID)

**No duplicates across entire dataset.**

---

## Clinical Coherence Checklist

For **each patient**:

- [ ] **Temporal logic**: Examinations sorted newest-to-oldest, dates 2–8 weeks apart
- [ ] **Disease progression**: If untreated → worsens; if treated → improves or stabilizes
- [ ] **Lab trends**: 3+ exams show direction (↓ if controlled, ↑ if progressing)
- [ ] **Complication emergence**: Secondary diagnoses appear over time (e.g., kidney disease in long-standing diabetes)
- [ ] **Drug alignment**: Medications always match current diagnoses
- [ ] **Imaging rationale**: Imaging studies explain or support diagnosis
- [ ] **Vital sign consistency**: BP/HR align with condition severity
- [ ] **No anachronisms**: If patient on Metformin for 5 years, don't record undiagnosed diabetes in recent exams
- [ ] **Missing data realistic**: Empty fields distributed ~20–40% (not randomly all filled)

---

## Example: 2-Exam Diabetes Patient

```json
[
  {
    "bmi": "27.5",
    "note": "Bệnh nhân kiểm soát glucose tốt, tiếp tục theo dõi",
    "patient_ref_code": "DR190002301",
    "examination_ref_code": "HSKBNT20260115092345123",
    "address": "Dr.Binh_TeleClinic",
    "date_of_examination": "2026-01-15",
    "cause_of_examination": "LDKB2",
    "pathological": "Không có triệu chứng, cơn đau đầu nhẹ thỉnh thoảng",
    "medical_history": "Đái tháo đường type 2 từ 2019, tăng huyết áp",
    "diagnose": "Đái tháo đường type 2 kiểm soát tốt, tăng huyết áp kiểm soát tốt",
    "summary": "Bệnh nhân 68 tuổi tái khám định kỳ. BP 130/82, HR 72. XNSH: Glucose 6.1, HbA1c 6.2%, AST/ALT bình thường, Creatinine 95. CĐHA: Siêu âm ổ bụng không bất thường.",
    "blood_pressure": "130/82",
    "heart_rate": "72",
    "temperature": "",
    "breathing_rate": "",
    "weight": "68.0",
    "height": "165",
    "examined_by": "BS010YY",
    "examined_by_name": "BSCKII. Nguyễn Văn A",
    "site_code": "01",
    "image_analyse": [
      {
        "image_analyse_ref_code": "CDHA20260115093012456",
        "examination_ref_code": "HSKBNT20260115092345123",
        "date_of_examination": "2026-01-15",
        "action_code": "SA",
        "action_name": "Phiếu siêu âm",
        "request": "Siêu âm ổ bụng tổng quát",
        "summary": "• Gan: mô thường, không xơ hóa, không u\n• Túi mật: bình thường, không sỏi\n• Tụy: bình thường\n• Lách: bình thường\n• Thận phải: bình thường, không sỏi\n• Thận trái: bình thường, không sỏi\nKết luận: Siêu âm ổ bụng trong giới hạn bình thường",
        "image_links": []
      }
    ],
    "test": [
      {
        "test_code": "XNSH_XN20260115092345123",
        "examination_code": "HSKBNT20260115092345123",
        "test_ref_code": "XNSH_XN20260115092345123",
        "examination_ref_code": "HSKBNT20260115092345123",
        "action_code": "Xét nghiệm sinh hóa",
        "action_name": "Xét nghiệm sinh hóa",
        "test_items": [
          {
            "test_item_ref_code": "XN001_550E8400-E29B-41D4-A716-446655440000",
            "test_ref_code": "XNSH_XN20260115092345123",
            "action_code": "Glucose",
            "action_name": "Glucose",
            "results": "6.1",
            "unit": "mmol/L",
            "normal_value": "3.9 - 6.4"
          },
          {
            "test_item_ref_code": "XN002_660F8401-E29B-41D4-A716-446655440001",
            "test_ref_code": "XNSH_XN20260115092345123",
            "action_code": "HbA1c (FDA)",
            "action_name": "HbA1c (FDA)",
            "results": "6.2",
            "unit": "%",
            "normal_value": "4.0 - 6.5"
          },
          {
            "test_item_ref_code": "XN003_770G8402-E29B-41D4-A716-446655440002",
            "test_ref_code": "XNSH_XN20260115092345123",
            "action_code": "Creatinine",
            "action_name": "Creatinine",
            "results": "95",
            "unit": "µmol/L",
            "normal_value": "44.0 - 120.0"
          }
        ]
      }
    ],
    "drugs": [
      {
        "drug_ref_code": "DTBH20260115141530789",
        "examination_ref_code": "HSKBNT20260115092345123",
        "notes": "Tiếp tục sử dụng, kiểm tra glucose tại nhà hàng tuần",
        "drug_items": [
          {
            "drug_item_ref_code": "550E8400-E29B-41D4-A716-446655440000",
            "drug_ref_code": "DTBH20260115141530789",
            "unit_code": "Viên",
            "unit_name": "Viên",
            "supplies_code": "BH001",
            "supplies_name": "Metformin 500mg",
            "quantity": "60.0",
            "uses": "Uống 1 viên 2 lần/ngày sau ăn sáng và tối"
          },
          {
            "drug_item_ref_code": "660E8401-E29B-41D4-A716-446655440001",
            "drug_ref_code": "DTBH20260115141530789",
            "unit_code": "Viên",
            "unit_name": "Viên",
            "supplies_code": "BH002",
            "supplies_name": "Amlodipine 5mg",
            "quantity": "30.0",
            "uses": "Uống 1 viên 1 lần/ngày vào buổi tối"
          }
        ]
      }
    ]
  },
  {
    "bmi": "28.2",
    "note": "Bệnh nhân kiểm soát glucose trung bình, cần tăng liều Metformin",
    "patient_ref_code": "DR190002301",
    "examination_ref_code": "HSKBNT20251110081523456",
    "address": "Dr.Binh_TeleClinic",
    "date_of_examination": "2025-11-10",
    "cause_of_examination": "LDKB2",
    "pathological": "Bệnh nhân khàn giọng, mệt mỏi",
    "medical_history": "Đái tháo đường type 2 từ 2019, tăng huyết áp",
    "diagnose": "Đái tháo đường type 2 kiểm soát trung bình, tăng huyết áp kiểm soát tốt",
    "summary": "Bệnh nhân 68 tuổi tái khám. BP 135/84, HR 76. XNSH: Glucose 7.8, HbA1c 7.1%, AST 38, ALT 35. Đề nghị tăng liều Metformin, tái khám 6 tuần.",
    "blood_pressure": "135/84",
    "heart_rate": "76",
    "temperature": "",
    "breathing_rate": "",
    "weight": "69.5",
    "height": "165",
    "examined_by": "BS010YY",
    "examined_by_name": "BSCKII. Nguyễn Văn A",
    "site_code": "01",
    "image_analyse": [],
    "test": [
      {
        "test_code": "XNSH_XN20251110081523456",
        "examination_code": "HSKBNT20251110081523456",
        "test_ref_code": "XNSH_XN20251110081523456",
        "examination_ref_code": "HSKBNT20251110081523456",
        "action_code": "Xét nghiệm sinh hóa",
        "action_name": "Xét nghiệm sinh hóa",
        "test_items": [
          {
            "test_item_ref_code": "XN004_880H8403-E29B-41D4-A716-446655440003",
            "test_ref_code": "XNSH_XN20251110081523456",
            "action_code": "Glucose",
            "action_name": "Glucose",
            "results": "7.8",
            "unit": "mmol/L",
            "normal_value": "3.9 - 6.4"
          },
          {
            "test_item_ref_code": "XN005_990I8404-E29B-41D4-A716-446655440004",
            "test_ref_code": "XNSH_XN20251110081523456",
            "action_code": "HbA1c (FDA)",
            "action_name": "HbA1c (FDA)",
            "results": "7.1",
            "unit": "%",
            "normal_value": "4.0 - 6.5"
          }
        ]
      }
    ],
    "drugs": [
      {
        "drug_ref_code": "DTBH20251110142145890",
        "examination_ref_code": "HSKBNT20251110081523456",
        "notes": "Tăng liều Metformin, tái khám 6 tuần",
        "drug_items": [
          {
            "drug_item_ref_code": "770E8402-E29B-41D4-A716-446655440002",
            "drug_ref_code": "DTBH20251110142145890",
            "unit_code": "Viên",
            "unit_name": "Viên",
            "supplies_code": "BH001",
            "supplies_name": "Metformin 500mg",
            "quantity": "90.0",
            "uses": "Uống 1 viên 3 lần/ngày sau ăn (tăng liều)"
          }
        ]
      }
    ]
  }
]
```

---

## Quick Start Commands

### Generate All Patients
1. Use the patient cohort definition above (10 primary conditions, 2–10 exams each)
2. Create one `.json` file per patient
3. File naming: `{patient_ref_code}.json` (e.g., `DR190002301.json`)
4. Location: `examinations/` directory
5. Validate: All ref_codes unique, no schema violations

### Validation Checklist
- [ ] Each examination sorted newest-to-oldest
- [ ] All timestamps unique (millisecond precision in ref_codes)
- [ ] Lab values trend logically over time
- [ ] Medications match diagnoses
- [ ] Normal fields ~30% empty (realistic)
- [ ] Imaging/tests/drugs present for each exam

---

## Integration Points

### With Langflow Components
- **JSON Examination Loader**: Reads generated JSON files
- **Clinical Chunk Builder**: Ingests examination records
- **Qdrant Upsert**: Stores embeddings from chunks
- **Neo4j Upsert**: Builds patient-centric relationship graphs

### With FastAPI RAG Service
- **Ingestion API**: `/ingest` accepts JSON patient arrays
- **Patient Chat**: Retrieves context from generated exam history
- **Doctor Chat**: RAG-augments with clinical evidence from exams

### With Vector/Graph Search
- Generated data structures support:
  - Semantic similarity search (Qdrant)
  - Patient relationship queries (Neo4j)
  - Temporal event chains
  - Evidence traceability

---

## Tips & Tricks

1. **Reuse examination templates**: Once you create one diabetes patient, use the same vital sign ranges for similar cases
2. **Batch ref_code generation**: Pre-generate timestamps in sequence to avoid collisions
3. **Test data validation**: Run through schema validators before loading into system
4. **Realistic comorbidities**: Diabetes→kidney impairment, lipid disorder→diabetes, gout→kidney stones
5. **Drug progression**: Early visits = monotherapy; later visits = combination therapy as needed
6. **Lab value anchors**: Start with abnormal values for new diagnoses; trend toward normal if treated

---

## Related Documentation

- **Schema Details**: See [data-model.md](../../specs/001-medical-graphrag-search/data-model.md)
- **System Overview**: See [spec.md](../../specs/001-medical-graphrag-search/spec.md)
- **Ingestion Pipeline**: See [services/api/app/ingestion](../../services/api/app/ingestion)

---

## Maintaining This Skill

When updating:
- Keep example lab ranges in sync with Vietnamese healthcare standards
- Add new drug–diagnosis pairs as clinical features expand
- Document any changes to ref_code format in this file
- Test generated data against latest Langflow component versions
