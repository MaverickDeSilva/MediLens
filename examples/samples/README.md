# Sample reports for trying MediLens

These documents are **fictional**. The laboratory, clinic, hospital, people and
results are made up for testing and demonstrating MediLens, and each one says so
on its face. They are not real medical records.

Upload any of them with **Upload a report** (or `python -m medilens.cli analyse <file>`).
Regenerate them with `python scripts/make_sample_reports.py --out examples/samples`.

| File | What it is | What MediLens should show |
|---|---|---|
| `01_blood_count_normal.pdf` | Full blood count, all normal | 15 results, all within range |
| `02_dengue_fever.pdf` | Blood count on day 3 of fever, plus dengue tests (2 pages) | Low white cells, neutrophils and platelets; high lymphocytes and haematocrit; **Important:** dengue NS1 antigen positive; IgM and IgG negative |
| `03_diabetes_cholesterol.pdf` | Fasting sugar, HbA1c and lipid profile | Sugar and HbA1c in the diabetes range; high total cholesterol, LDL and triglycerides; low HDL. Ranges written as `< 200` and `> 40` |
| `04_kidney_liver.pdf` | Kidney function, electrolytes, liver tests | Raised creatinine, urea, uric acid, potassium; eGFR "moderately to severely reduced"; raised ALT, AST and GGT |
| `05_thyroid_vitamins.pdf` | Thyroid, vitamins and iron | High TSH; vitamin D "deficient"; low B12, ferritin and haemoglobin |
| `06_urgent_values.pdf` | Results far outside the usual range | The urgent banner: very high potassium and glucose, very low haemoglobin |
| `07_prescription.pdf` | Typed prescription | 6 medicines with `1-0-1`, `OD`, `TDS`, `nocte`, `SOS`, `pc` explained; a warning that ibuprofen with aspirin raises stomach bleeding risk |
| `08_discharge_letter.pdf` | Discharge summary written in sentences | Read as a letter: explains the medicines and tests it names (paracetamol, ORS, ibuprofen, aspirin, dengue NS1, platelets, haematocrit) and reads no numbers from sentences |
| `09_blood_count_scan.png` | Page 1 of the dengue report as a scanned image | The text-reading model (MediOCR) reads all 10 values, with a reminder to check them |
| `10_blood_count_phone_photo.jpg` | The same page photographed on a desk, slightly tilted, uneven light | All 10 values read by MediOCR |
| `11_blood_count_tilted_photo.jpg` | The same page photographed at a steeper angle | MediLens warns that the image is hard to read and reads **no** values: it leaves out what it can't read rather than guess |

After uploading, try the **Ask** tab, for example: "What does a low Platelet Count mean?",
"What does a positive Dengue NS1 Antigen result mean?" or "What is Atorvastatin used for?".
