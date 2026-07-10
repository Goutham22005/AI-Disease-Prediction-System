"""
medical_explainer.py — Analyze extracted medical report text

Strategy:
  1. Parse common medical parameters from raw OCR text using regex patterns
  2. Compare each value against a built-in normal-range database
  3. Generate plain-language explanations and health suggestions
  4. Return a structured JSON-serializable result

No external API keys required — fully offline rule-based system.
"""
import re
from typing import Optional

# ── STATUS LEVELS ─────────────────────────────────────────────────────────────
LOW    = "Low"
NORMAL = "Normal"
HIGH   = "High"
BORDERLINE = "Borderline"

STATUS_COLORS = {
    LOW:       "danger",
    HIGH:      "danger",
    BORDERLINE:"warning",
    NORMAL:    "success",
}

# ── MEDICAL PARAMETERS DATABASE ───────────────────────────────────────────────
# Each entry:
#   pattern    : regex to find "Name: value unit" in OCR text
#   name       : display name
#   unit       : expected unit
#   low / high : normal range boundaries (or None if one-sided)
#   explanations: {LOW: ..., NORMAL: ..., HIGH: ...}
#   suggestions : {LOW: ..., NORMAL: ..., HIGH: ...}

PARAMETERS = [

    # ── COMPLETE BLOOD COUNT ──────────────────────────────────────────────────
    {
        "key": "hemoglobin",
        "name": "Hemoglobin",
        "unit": "g/dL",
        "pattern": r"hemoglobin[\s:]+([0-9]+\.?[0-9]*)\s*(g/?dl|g/l)?",
        "male_range": (13.0, 17.5),
        "female_range": (11.5, 15.5),
        "default_range": (12.0, 17.5),
        "explanations": {
            LOW:    "Your hemoglobin is below normal. This indicates anemia — your blood is carrying less oxygen than it should. You may feel tired, dizzy, or short of breath.",
            NORMAL: "Your hemoglobin level is within the healthy range. Your blood is carrying oxygen efficiently.",
            HIGH:   "Your hemoglobin is higher than normal. This can occur with dehydration, lung disease, or living at high altitude. Rarely it may indicate a blood cell disorder.",
        },
        "suggestions": {
            LOW:    "Eat iron-rich foods (spinach, red meat, lentils). Consider vitamin B12 and folate. Consult a doctor if symptoms persist.",
            NORMAL: "Maintain a balanced diet with iron-rich foods. Keep up regular health check-ups.",
            HIGH:   "Stay well hydrated. Avoid smoking. Consult a doctor to rule out underlying causes.",
        },
    },

    {
        "key": "rbc",
        "name": "RBC (Red Blood Cells)",
        "unit": "million/µL",
        "pattern": r"r\.?b\.?c\.?[\s:]*count?[\s:]+([0-9]+\.?[0-9]*)|red\s+blood\s+cell[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (4.5, 5.9),
        "explanations": {
            LOW:    "Your red blood cell count is low. This can be a sign of anemia, bone marrow issues, nutritional deficiencies, or blood loss.",
            NORMAL: "Your RBC count is healthy. Your blood is producing an adequate number of red blood cells.",
            HIGH:   "Your RBC count is elevated. This can result from dehydration, smoking, or rarely a condition called polycythemia.",
        },
        "suggestions": {
            LOW:    "Increase intake of iron, B12, and folate. Discuss further blood tests with your doctor.",
            NORMAL: "Continue your healthy lifestyle and routine check-ups.",
            HIGH:   "Drink more water. Quit smoking if applicable. Medical evaluation is recommended.",
        },
    },

    {
        "key": "wbc",
        "name": "WBC (White Blood Cells)",
        "unit": "thousand/µL",
        "pattern": r"w\.?b\.?c\.?[\s:]*count?[\s:]+([0-9]+\.?[0-9]*)|white\s+blood\s+cell[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (4.0, 11.0),
        "explanations": {
            LOW:    "Your white blood cell count is low (leukopenia). This may weaken your immune system, making you more vulnerable to infections.",
            NORMAL: "Your WBC count is normal — your immune system appears to be functioning well.",
            HIGH:   "Your WBC count is elevated (leukocytosis). This is often a response to infection, inflammation, or stress. Rarely, it can indicate a blood disorder.",
        },
        "suggestions": {
            LOW:    "Avoid crowded places when sick. Inform your doctor — they may need to investigate the cause.",
            NORMAL: "Maintain good hygiene and healthy habits to support your immune system.",
            HIGH:   "Rest, stay hydrated. If you have fever or other symptoms, see a doctor soon.",
        },
    },

    {
        "key": "platelets",
        "name": "Platelets",
        "unit": "thousand/µL",
        "pattern": r"platelet[\s:]*count?[\s:]+([0-9]+\.?[0-9]*)|plt[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (150.0, 400.0),
        "explanations": {
            LOW:    "Your platelet count is low (thrombocytopenia). This can cause difficulty in blood clotting, leading to easy bruising or prolonged bleeding.",
            NORMAL: "Your platelet count is within the healthy range. Your blood can clot normally.",
            HIGH:   "Your platelet count is high (thrombocytosis). This can increase the risk of blood clots. It often occurs with infection, inflammation, or iron deficiency.",
        },
        "suggestions": {
            LOW:    "Avoid blood-thinning medications (like aspirin) without a doctor's guidance. Report any unusual bleeding to your doctor.",
            NORMAL: "No immediate action needed. Routine monitoring is sufficient.",
            HIGH:   "Stay hydrated. Your doctor may want to investigate the underlying cause.",
        },
    },

    {
        "key": "hematocrit",
        "name": "Hematocrit (HCT/PCV)",
        "unit": "%",
        "pattern": r"hematocrit[\s:]+([0-9]+\.?[0-9]*)|h\.?c\.?t\.?[\s:]+([0-9]+\.?[0-9]*)|p\.?c\.?v\.?[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (36.0, 52.0),
        "explanations": {
            LOW:    "Your hematocrit (proportion of blood cells in blood) is low, often linked to anemia or blood loss.",
            NORMAL: "Your hematocrit level is normal, indicating a healthy proportion of red blood cells.",
            HIGH:   "Your hematocrit is elevated, which may indicate dehydration or polycythemia.",
        },
        "suggestions": {
            LOW:    "Address underlying anemia. Increase iron and B-vitamin intake through diet or supplements.",
            NORMAL: "Continue healthy hydration and diet habits.",
            HIGH:   "Increase fluid intake. Seek medical evaluation if symptoms are present.",
        },
    },

    # ── BLOOD GLUCOSE ─────────────────────────────────────────────────────────
    {
        "key": "fasting_glucose",
        "name": "Fasting Blood Glucose",
        "unit": "mg/dL",
        "pattern": r"fast(?:ing)?\s+(?:blood\s+)?(?:glucose|sugar)[\s:]+([0-9]+\.?[0-9]*)|f\.?b\.?s\.?[\s:]+([0-9]+\.?[0-9]*)|f\.?b\.?g\.?[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (70.0, 99.0),
        "borderline_high": 125.0,
        "explanations": {
            LOW:    "Your fasting blood sugar is below normal (hypoglycemia). This means your blood sugar level is too low, which can cause dizziness, confusion, and weakness.",
            NORMAL: "Your fasting blood glucose is in the healthy range — no signs of diabetes.",
            BORDERLINE: "Your fasting blood sugar is in the pre-diabetic range (100–125 mg/dL). This is a warning sign that your blood sugar regulation needs attention.",
            HIGH:   "Your fasting blood sugar is above 125 mg/dL, which may indicate diabetes. This requires medical evaluation.",
        },
        "suggestions": {
            LOW:    "Eat regular meals — don't skip breakfast. Carry a fast-acting sugar source. Confirm with your doctor.",
            NORMAL: "Maintain a healthy diet, limit sugar, and stay physically active.",
            BORDERLINE: "Reduce sugar and refined carbohydrates. Increase physical activity. Retest in 3 months. Consult a doctor.",
            HIGH:   "Consult a doctor immediately for diabetes evaluation and management plan.",
        },
    },

    {
        "key": "hba1c",
        "name": "HbA1c (Glycated Hemoglobin)",
        "unit": "%",
        "pattern": r"hba1c[\s:]+([0-9]+\.?[0-9]*)|glycat(?:ed|ated)\s+hemoglobin[\s:]+([0-9]+\.?[0-9]*)|a1c[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (4.0, 5.6),
        "borderline_high": 6.4,
        "explanations": {
            LOW:    "Your HbA1c is unusually low. This is rare and may suggest hypoglycemia or a blood disorder.",
            NORMAL: "Your HbA1c is excellent — your average blood sugar over the past 3 months has been well-controlled.",
            BORDERLINE: "Your HbA1c (5.7–6.4%) is in the pre-diabetic range. Your average blood sugar has been slightly high.",
            HIGH:   "Your HbA1c is 6.5% or above, indicating diabetes. This reflects sustained elevated blood sugar over 3 months.",
        },
        "suggestions": {
            LOW:    "Discuss with your doctor — this is uncommon and should be investigated.",
            NORMAL: "Keep up your healthy diet and exercise routine.",
            BORDERLINE: "Adopt a low-sugar diet, exercise 30 min/day, and consult your doctor for a management plan.",
            HIGH:   "Consult your doctor immediately. Regular monitoring, medication if needed, and lifestyle changes are essential.",
        },
    },

    # ── LIPID PROFILE ─────────────────────────────────────────────────────────
    {
        "key": "total_cholesterol",
        "name": "Total Cholesterol",
        "unit": "mg/dL",
        "pattern": r"total\s+cholesterol[\s:]+([0-9]+\.?[0-9]*)|cholesterol[\s,]*total[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (0.0, 199.0),
        "borderline_high": 239.0,
        "explanations": {
            LOW:    "Your cholesterol is very low. While unusual, extremely low cholesterol may sometimes be associated with liver problems or malabsorption.",
            NORMAL: "Your total cholesterol is in the desirable range (below 200 mg/dL). Good cardiovascular health.",
            BORDERLINE: "Your cholesterol is borderline high (200–239 mg/dL). This increases cardiovascular risk.",
            HIGH:   "Your cholesterol is high (240+ mg/dL). This significantly increases your risk of heart disease and stroke.",
        },
        "suggestions": {
            LOW:    "Discuss with your doctor if this reading is unexpectedly low.",
            NORMAL: "Maintain your dietary choices and physical activity levels.",
            BORDERLINE: "Reduce saturated fats, increase fiber and omega-3 intake. Retest in 6 months.",
            HIGH:   "Consult a doctor about cholesterol-lowering medication and a heart-healthy diet and exercise plan.",
        },
    },

    {
        "key": "ldl",
        "name": "LDL Cholesterol (Bad)",
        "unit": "mg/dL",
        "pattern": r"ldl[\s\-]*(?:cholesterol)?[\s:]+([0-9]+\.?[0-9]*)|low[\s\-]+density[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (0.0, 99.0),
        "borderline_high": 159.0,
        "explanations": {
            LOW:    "Your LDL is very low. This is generally beneficial for heart health.",
            NORMAL: "Your LDL ('bad') cholesterol is in a healthy range — good for your heart.",
            BORDERLINE: "Your LDL is borderline high (100–159 mg/dL). It can build up in arteries over time.",
            HIGH:   "Your LDL is high (160+ mg/dL). High LDL cholesterol contributes to plaque buildup in arteries, raising heart attack and stroke risk.",
        },
        "suggestions": {
            LOW:    "No specific action needed. Maintain a balanced diet.",
            NORMAL: "Continue avoiding saturated and trans fats, and stay active.",
            BORDERLINE: "Increase fiber (oats, fruits, legumes). Reduce red meat and fried foods.",
            HIGH:   "Consult a doctor. Statin medication, dietary changes, and exercise may be recommended.",
        },
    },

    {
        "key": "hdl",
        "name": "HDL Cholesterol (Good)",
        "unit": "mg/dL",
        "pattern": r"hdl[\s\-]*(?:cholesterol)?[\s:]+([0-9]+\.?[0-9]*)|high[\s\-]+density[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (60.0, 999.0),  # higher is better
        "low_threshold": 40.0,
        "explanations": {
            LOW:    "Your HDL ('good') cholesterol is low. HDL helps remove excess cholesterol from arteries — low levels increase heart disease risk.",
            NORMAL: "Your HDL cholesterol is at a healthy level, which helps protect against heart disease.",
            HIGH:   "Your HDL is very high — this is generally positive for heart health.",
        },
        "suggestions": {
            LOW:    "Exercise regularly (aerobics, cycling). Quit smoking. Increase healthy fat intake (avocado, olive oil, nuts).",
            NORMAL: "Keep exercising and eating healthy fats to maintain your HDL levels.",
            HIGH:   "Great work! Maintain your current lifestyle.",
        },
    },

    {
        "key": "triglycerides",
        "name": "Triglycerides",
        "unit": "mg/dL",
        "pattern": r"triglyceride[s]?[\s:]+([0-9]+\.?[0-9]*)|trig[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (0.0, 149.0),
        "borderline_high": 199.0,
        "explanations": {
            LOW:    "Your triglyceride level is very low — generally not a concern.",
            NORMAL: "Your triglycerides are within the healthy range.",
            BORDERLINE: "Your triglycerides are borderline high (150–199 mg/dL), which can raise your risk of heart disease.",
            HIGH:   "Your triglycerides are high (200+ mg/dL). High levels are associated with increased risk of pancreatitis, heart disease, and stroke.",
        },
        "suggestions": {
            LOW:    "No action required.",
            NORMAL: "Maintain your current diet and exercise habits.",
            BORDERLINE: "Reduce sugar, alcohol, and refined carbohydrates. Increase omega-3 intake (fish, flaxseeds).",
            HIGH:   "Eliminate sugary drinks and alcohol. Increase physical activity. Consult a doctor.",
        },
    },

    # ── LIVER FUNCTION ────────────────────────────────────────────────────────
    {
        "key": "sgpt",
        "name": "SGPT / ALT (Liver Enzyme)",
        "unit": "U/L",
        "pattern": r"s\.?g\.?p\.?t\.?[\s:]+([0-9]+\.?[0-9]*)|alt[\s:]+([0-9]+\.?[0-9]*)|alanine\s+aminotransferase[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (7.0, 56.0),
        "explanations": {
            LOW:    "Your ALT is unusually low — this is generally not concerning.",
            NORMAL: "Your ALT (liver enzyme) is within the normal range. Your liver appears healthy.",
            HIGH:   "Your ALT is elevated, which can indicate liver damage, fatty liver disease, hepatitis, or medication side effects.",
        },
        "suggestions": {
            LOW:    "No action required.",
            NORMAL: "Maintain a healthy lifestyle — avoid excessive alcohol and processed foods.",
            HIGH:   "Reduce alcohol consumption. Avoid self-medicating and fatty foods. Consult your doctor for a liver function evaluation.",
        },
    },

    {
        "key": "sgot",
        "name": "SGOT / AST (Liver Enzyme)",
        "unit": "U/L",
        "pattern": r"s\.?g\.?o\.?t\.?[\s:]+([0-9]+\.?[0-9]*)|ast[\s:]+([0-9]+\.?[0-9]*)|aspartate\s+aminotransferase[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (10.0, 40.0),
        "explanations": {
            LOW:    "Your AST is very low — generally not a medical concern.",
            NORMAL: "Your AST level is normal, suggesting your liver and heart muscle are not under stress.",
            HIGH:   "Your AST is elevated. This enzyme is found in the liver and heart — high levels may indicate liver disease, heart issues, or muscle damage.",
        },
        "suggestions": {
            LOW:    "No action required.",
            NORMAL: "Continue avoiding excessive alcohol and maintaining a healthy weight.",
            HIGH:   "Seek a medical evaluation to determine the source of elevation (liver, heart, or muscle).",
        },
    },

    {
        "key": "bilirubin",
        "name": "Total Bilirubin",
        "unit": "mg/dL",
        "pattern": r"total\s+bilirubin[\s:]+([0-9]+\.?[0-9]*)|bilirubin[\s:]*total[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (0.1, 1.2),
        "explanations": {
            LOW:    "Bilirubin below 0.1 mg/dL is unusual but rarely indicates a problem.",
            NORMAL: "Your bilirubin level is normal. Your liver is processing red blood cell waste effectively.",
            HIGH:   "Your bilirubin is elevated, which can cause jaundice (yellowing of skin/eyes). This may indicate liver disease, bile duct blockage, or hemolysis.",
        },
        "suggestions": {
            LOW:    "No concern typically. Mention it to your doctor at your next visit.",
            NORMAL: "Maintain a healthy liver by limiting alcohol and processed foods.",
            HIGH:   "Consult a doctor promptly. Elevated bilirubin can have serious underlying causes.",
        },
    },

    # ── KIDNEY FUNCTION ───────────────────────────────────────────────────────
    {
        "key": "creatinine",
        "name": "Creatinine",
        "unit": "mg/dL",
        "pattern": r"creatinine[\s:]+([0-9]+\.?[0-9]*)|s\.?\s*creatinine[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (0.6, 1.2),
        "explanations": {
            LOW:    "Your creatinine is slightly low, often seen in people with low muscle mass or pregnancy. Usually not a concern.",
            NORMAL: "Your creatinine is within the healthy range — your kidneys are filtering waste effectively.",
            HIGH:   "Your creatinine is elevated. This may indicate reduced kidney function. The kidneys filter creatinine, so high levels suggest they may not be working optimally.",
        },
        "suggestions": {
            LOW:    "Increase protein intake modestly. Discuss with your doctor if you are concerned.",
            NORMAL: "Stay well hydrated. Avoid excessive NSAIDs (ibuprofen) which can stress kidneys.",
            HIGH:   "Increase water intake. Avoid nephrotoxic drugs. Consult a nephrologist for kidney function evaluation.",
        },
    },

    {
        "key": "urea",
        "name": "Blood Urea / BUN",
        "unit": "mg/dL",
        "pattern": r"(?:blood\s+)?urea[\s:]+([0-9]+\.?[0-9]*)|b\.?u\.?n\.?[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (7.0, 20.0),
        "explanations": {
            LOW:    "Your urea/BUN is low. This can occur with low protein diet, over-hydration, or liver disease.",
            NORMAL: "Your blood urea nitrogen is normal — your kidneys are processing protein waste well.",
            HIGH:   "Your urea/BUN is elevated. This can indicate dehydration, high protein intake, or reduced kidney function.",
        },
        "suggestions": {
            LOW:    "Ensure adequate protein intake. Consult your doctor if liver disease is suspected.",
            NORMAL: "Stay hydrated and maintain a balanced protein intake.",
            HIGH:   "Drink more water and reduce high-protein foods temporarily. See a doctor if levels persist.",
        },
    },

    # ── THYROID ───────────────────────────────────────────────────────────────
    {
        "key": "tsh",
        "name": "TSH (Thyroid Stimulating Hormone)",
        "unit": "mIU/L",
        "pattern": r"t\.?s\.?h\.?[\s:]+([0-9]+\.?[0-9]*)|thyroid\s+stimulating\s+hormone[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (0.4, 4.0),
        "explanations": {
            LOW:    "Your TSH is low (below 0.4), which means your thyroid gland may be overactive (hyperthyroidism). An overactive thyroid speeds up body functions.",
            NORMAL: "Your TSH is within the normal range — your thyroid function appears normal.",
            HIGH:   "Your TSH is high (above 4.0), suggesting your thyroid may be underactive (hypothyroidism). An underactive thyroid slows down body processes.",
        },
        "suggestions": {
            LOW:    "Avoid excessive iodine, caffeine, and stress. Consult an endocrinologist for evaluation.",
            NORMAL: "No action required. Routine monitoring if you have a family history of thyroid disease.",
            HIGH:   "Consult an endocrinologist. Thyroid hormone replacement therapy may be needed.",
        },
    },

    # ── VITAMINS & MINERALS ───────────────────────────────────────────────────
    {
        "key": "vitamin_d",
        "name": "Vitamin D (25-OH)",
        "unit": "ng/mL",
        "pattern": r"vitamin\s*d[\s:]+([0-9]+\.?[0-9]*)|25[\s\-]*(?:oh|hydroxy)[\s\-]*vitamin\s*d[\s:]+([0-9]+\.?[0-9]*)|vit\.?\s*d[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (30.0, 100.0),
        "explanations": {
            LOW:    "Your Vitamin D level is deficient (below 30 ng/mL). Vitamin D is essential for bone health, immunity, and mood regulation.",
            NORMAL: "Your Vitamin D level is sufficient — your bones and immune system are well-supported.",
            HIGH:   "Your Vitamin D level is very high (above 100 ng/mL). Vitamin D toxicity (from supplements) can cause nausea, weakness, and kidney damage.",
        },
        "suggestions": {
            LOW:    "Spend 15–20 min in sunlight daily. Eat fatty fish, eggs, or fortified foods. Ask your doctor about Vitamin D3 supplements.",
            NORMAL: "Maintain sunlight exposure and a Vitamin D-rich diet.",
            HIGH:   "Stop excessive Vitamin D supplementation immediately. Consult your doctor.",
        },
    },

    {
        "key": "vitamin_b12",
        "name": "Vitamin B12",
        "unit": "pg/mL",
        "pattern": r"vitamin\s*b[\s\-]*12[\s:]+([0-9]+\.?[0-9]*)|b[\s\-]*12[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (200.0, 900.0),
        "explanations": {
            LOW:    "Your Vitamin B12 is low. Deficiency can lead to fatigue, weakness, nerve damage, and anemia. It's especially common in vegetarians and vegans.",
            NORMAL: "Your B12 level is normal — your nerves and blood cells are receiving adequate support.",
            HIGH:   "Your B12 is above the typical range. While B12 toxicity is rare, very high levels may indicate liver disease or certain blood disorders.",
        },
        "suggestions": {
            LOW:    "Increase intake of meat, fish, eggs, and dairy. Vegetarians should consider B12 supplements. Consult a doctor for injections if severely deficient.",
            NORMAL: "Maintain a balanced diet with B12-rich foods.",
            HIGH:   "Consult your doctor to rule out underlying conditions if this is unexpected.",
        },
    },

    {
        "key": "serum_iron",
        "name": "Serum Iron",
        "unit": "µg/dL",
        "pattern": r"serum\s+iron[\s:]+([0-9]+\.?[0-9]*)|s\.?\s*iron[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (60.0, 170.0),
        "explanations": {
            LOW:    "Your serum iron is low, suggesting iron deficiency. Iron is crucial for making hemoglobin and carrying oxygen in the blood.",
            NORMAL: "Your serum iron is in the healthy range.",
            HIGH:   "Your serum iron is elevated. This can indicate hemochromatosis (iron overload) or liver disease.",
        },
        "suggestions": {
            LOW:    "Eat more iron-rich foods (red meat, beans, spinach). Take with Vitamin C to improve absorption. Avoid tea with meals.",
            NORMAL: "Continue a balanced diet including iron-rich foods.",
            HIGH:   "Reduce red meat and iron supplements. Consult a doctor — iron overload can damage organs.",
        },
    },

    # ── URINE ANALYSIS ────────────────────────────────────────────────────────
    {
        "key": "urine_protein",
        "name": "Urine Protein",
        "unit": "mg/dL",
        "pattern": r"urine\s+protein[\s:]+([0-9]+\.?[0-9]*)|proteinuria[\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (0.0, 14.0),
        "explanations": {
            LOW:    "Urine protein within or below traces — this is healthy.",
            NORMAL: "Your urine protein level is normal. Your kidneys are retaining protein effectively.",
            HIGH:   "Elevated urine protein (proteinuria) suggests your kidneys may be leaking protein — this can be a sign of kidney disease, diabetes, or high blood pressure.",
        },
        "suggestions": {
            LOW:    "No action needed.",
            NORMAL: "Maintain kidney health with adequate hydration and controlled blood pressure.",
            HIGH:   "Consult a nephrologist. Control blood pressure, blood sugar, and protein intake.",
        },
    },

    # ── ELECTROLYTES ──────────────────────────────────────────────────────────
    {
        "key": "sodium",
        "name": "Sodium (Na⁺)",
        "unit": "mEq/L",
        "pattern": r"sodium[\s:]+([0-9]+\.?[0-9]*)|na[\+\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (136.0, 145.0),
        "explanations": {
            LOW:    "Your sodium is low (hyponatremia). This can cause nausea, headache, confusion, or in severe cases seizures.",
            NORMAL: "Your sodium level is normal — your body's fluid and electrolyte balance appears healthy.",
            HIGH:   "Your sodium is high (hypernatremia), often from dehydration. Symptoms include thirst, confusion, and muscle stiffness.",
        },
        "suggestions": {
            LOW:    "Increase salt intake moderately. Reduce excessive water intake. Seek medical attention if symptomatic.",
            NORMAL: "Maintain normal hydration and a balanced diet.",
            HIGH:   "Drink more water. Reduce sodium-rich food. See a doctor if symptoms persist.",
        },
    },

    {
        "key": "potassium",
        "name": "Potassium (K⁺)",
        "unit": "mEq/L",
        "pattern": r"potassium[\s:]+([0-9]+\.?[0-9]*)|k[\+\s:]+([0-9]+\.?[0-9]*)",
        "default_range": (3.5, 5.0),
        "explanations": {
            LOW:    "Your potassium is low (hypokalemia). Low potassium can cause muscle cramps, weakness, irregular heartbeat, and fatigue.",
            NORMAL: "Your potassium level is healthy — your heart and muscles should function normally.",
            HIGH:   "Your potassium is high (hyperkalemia). This can cause dangerous heart rhythm problems. It may be due to kidney disease or medications.",
        },
        "suggestions": {
            LOW:    "Eat potassium-rich foods: bananas, potatoes, spinach, avocados. Avoid diuretics without medical advice.",
            NORMAL: "Continue a diet rich in fruits and vegetables.",
            HIGH:   "Avoid high-potassium foods and potassium supplements. Seek urgent medical attention — hyperkalemia can be dangerous.",
        },
    },
]


# ── PARSER ─────────────────────────────────────────────────────────────────────

def _find_all_groups(match) -> Optional[float]:
    """Return the first non-None group from a regex match as float."""
    if not match:
        return None
    for g in match.groups():
        if g is not None:
            try:
                return float(g)
            except ValueError:
                continue
    return None


def determine_status(value: float, param: dict) -> str:
    """Classify value as LOW / BORDERLINE / NORMAL / HIGH."""
    low_ok, high_ok = param["default_range"]

    # Special case: HDL (higher is better)
    if param.get("low_threshold") is not None:
        if value < param["low_threshold"]:
            return LOW
        return NORMAL

    borderline = param.get("borderline_high")

    if value < low_ok:
        return LOW
    elif value <= high_ok:
        return NORMAL
    elif borderline is not None and value <= borderline:
        return BORDERLINE
    else:
        return HIGH


def analyze_text(raw_text: str) -> list[dict]:
    """
    Extract and analyze medical parameters from OCR text.
    Returns a list of result dicts.
    """
    text = raw_text.lower()
    results = []

    for param in PARAMETERS:
        match = re.search(param["pattern"], text, re.IGNORECASE)
        value = _find_all_groups(match)

        if value is None:
            continue  # parameter not found in this report

        status = determine_status(value, param)
        low_ok, high_ok = param["default_range"]
        normal_range = f"{low_ok}–{high_ok}"

        explanation = param["explanations"].get(status, "No explanation available.")
        suggestion  = param["suggestions"].get(status, "Consult your doctor.")

        results.append({
            "key":          param["key"],
            "name":         param["name"],
            "unit":         param["unit"],
            "value":        value,
            "status":       status,
            "color":        STATUS_COLORS.get(status, "secondary"),
            "normal_range": normal_range,
            "explanation":  explanation,
            "suggestion":   suggestion,
        })

    return results


def generate_summary(results: list[dict]) -> dict:
    """Generate an overall report summary from individual results."""
    if not results:
        return {
            "total": 0,
            "normal": 0,
            "abnormal": 0,
            "overall": "No Parameters Found",
            "overall_color": "warning",
            "message": "We could not extract any recognized medical values from this report. Please ensure the upload is a clear blood test or lab report.",
        }

    total    = len(results)
    normal   = sum(1 for r in results if r["status"] == NORMAL)
    abnormal = total - normal
    critical = [r for r in results if r["status"] in (LOW, HIGH) and r["color"] == "danger"]

    if abnormal == 0:
        overall = "All Clear ✅"
        color   = "success"
        msg     = "All extracted parameters appear within their normal ranges. Keep maintaining your healthy lifestyle!"
    elif len(critical) == 0:
        overall = "Borderline ⚠️"
        color   = "warning"
        msg     = f"{abnormal} parameter(s) are slightly outside normal range. Monitor closely and follow the suggestions below."
    elif len(critical) <= 2:
        overall = "Attention Required ⚠️"
        color   = "warning"
        msg     = f"{len(critical)} parameter(s) need attention. Please consult a doctor to discuss these results."
    else:
        overall = "Medical Consultation Recommended 🏥"
        color   = "danger"
        msg     = f"{len(critical)} parameter(s) are significantly outside the normal range. We strongly recommend consulting a doctor soon."

    return {
        "total":         total,
        "normal":        normal,
        "abnormal":      abnormal,
        "overall":       overall,
        "overall_color": color,
        "message":       msg,
    }
