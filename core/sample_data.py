"""Curated multi-domain 500+ row messy synthetic dataset generator with 4-5 interconnected tables per domain.

Generates realistic datasets with duplicates, true nulls, sentinel null strings,
leading/trailing whitespaces, mixed casing, currency/string formats, and 4-5 joinable relational tables.
Domains: Healthcare, Finance & Banking, Sports Analytics, E-Commerce & Retail.
"""

import os
import random
from typing import Dict, Tuple
import numpy as np
import pandas as pd


# =====================================================================
# 1. HEALTHCARE DOMAIN (5 Interconnected Tables)
# =====================================================================
def generate_healthcare_dataset(n_rows: int = 520, seed: int = 42) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Generate Healthcare primary (~520 rows) and 4 secondary relational tables."""
    random.seed(seed)
    np.random.seed(seed)

    first_names = [
        "James", "Mary", "John", "Patricia", "Robert", "Jennifer", "Michael", "Linda",
        "William", "Elizabeth", "David", "Barbara", "Richard", "Susan", "Joseph", "Jessica",
        "Thomas", "Sarah", "Charles", "Karen", "Christopher", "Nancy", "Daniel", "Lisa",
        "Matthew", "Betty", "Anthony", "Margaret", "Mark", "Sandra", "Donald", "Ashley",
        "Steven", "Kimberly", "Paul", "Emily", "Andrew", "Donna", "Joshua", "Michelle"
    ]
    last_names = [
        "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis",
        "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson",
        "Thomas", "Taylor", "Moore", "Jackson", "Martin", "Lee", "Perez", "Thompson",
        "White", "Harris", "Sanchez", "Clark", "Ramirez", "Lewis", "Robinson", "Walker"
    ]
    sentinel_nulls = ["N/A", "None", "-", "--", "?", "missing", "unknown", ""]

    primary_records = []
    unique_ids = list(range(1001, 1001 + n_rows - 30))  # ~30 duplicate IDs

    for i in range(n_rows):
        if i >= len(unique_ids):
            dup_idx = random.randint(0, 25)
            primary_records.append(dict(primary_records[dup_idx]))
            continue

        p_id = unique_ids[i]
        fname = random.choice(first_names)
        lname = random.choice(last_names)

        # Messy name with casing and whitespace
        casing_choice = random.random()
        if casing_choice < 0.25:
            full_name = f"  {fname.lower()} {lname.lower()} "
        elif casing_choice < 0.45:
            full_name = f"{fname.upper()} {lname.upper()}"
        elif casing_choice < 0.55:
            full_name = f"   {fname} {lname}  "
        elif casing_choice < 0.60:
            full_name = random.choice(sentinel_nulls[:3])
        else:
            full_name = f"{fname} {lname}"

        # Weight (kg) with nulls & units
        if random.random() < 0.12:
            weight = random.choice(sentinel_nulls)
        elif random.random() < 0.05:
            weight = None
        else:
            w_val = round(random.uniform(48.0, 115.0), 1)
            weight = f"{w_val} kg" if random.random() < 0.15 else str(w_val)

        # Height (m) with nulls
        if random.random() < 0.10:
            height = random.choice(sentinel_nulls)
        elif random.random() < 0.04:
            height = None
        else:
            height = str(round(random.uniform(1.50, 1.98), 2))

        # Systolic & Diastolic BP
        systolic = random.choice(sentinel_nulls) if random.random() < 0.08 else str(random.randint(95, 175))
        diastolic = random.choice(sentinel_nulls) if random.random() < 0.08 else str(random.randint(60, 110))

        # Admission Date (mixed formats)
        year = random.choice([2021, 2022, 2023, 2024])
        month = random.randint(1, 12)
        day = random.randint(1, 28)
        if random.random() < 0.07:
            adm_date = random.choice(sentinel_nulls)
        elif random.random() < 0.4:
            adm_date = f"{year}-{month:02d}-{day:02d}"
        elif random.random() < 0.7:
            adm_date = f"{month:02d}/{day:02d}/{year}"
        else:
            adm_date = f"{year}/{month:02d}/{day:02d}"

        # Insurance Status
        status = random.choice(sentinel_nulls) if random.random() < 0.08 else random.choice(["active", "ACTIVE", "pending", "INACTIVE", "Pending", "Active"])

        primary_records.append({
            "Patient ID #": p_id,
            " Patient Full Name ": full_name,
            "Patient Weight (kg)": weight,
            "Patient Height (m)": height,
            "Systolic BP": systolic,
            "Diastolic BP": diastolic,
            "Admission Date": adm_date,
            "Insurance Status": status
        })

    primary_df = pd.DataFrame(primary_records)
    all_pids = sorted(list(set(primary_df["Patient ID #"].tolist())))

    # Table 2: diagnoses (Clinical Diagnoses & Wards)
    diagnosis_map = {
        "E11.9": "Type 2 Diabetes Mellitus",
        "I10": "Essential Primary Hypertension",
        "J45.9": "Bronchial Asthma Unspecified",
        "K21.9": "Gastro-Esophageal Reflux Disease",
        "Z00.0": "General Medical Examination",
        "E66.01": "Morbid Severe Obesity",
        "M54.5": "Chronic Low Back Pain",
        "F41.1": "Generalized Anxiety Disorder"
    }
    wards = ["Cardiology", "Endocrinology", "General Medicine", "Pulmonology", "Orthopedics", "Emergency"]
    diag_records = []
    for pid in all_pids:
        d_code = random.choice(list(diagnosis_map.keys()))
        diag_records.append({
            "Patient ID #": pid,
            "Diagnosis Code": d_code,
            "Diagnosis Description": diagnosis_map[d_code],
            "Severity Level": random.choice(["Mild", "Moderate", "Severe", "Critical", "Routine"]),
            "Admission Ward": random.choice(wards)
        })
    df_diagnoses = pd.DataFrame(diag_records)

    # Table 3: lab_results (Biomarkers & Lab Tests)
    lab_records = []
    for pid in all_pids:
        lab_records.append({
            "Patient ID #": pid,
            "Cholesterol (mg/dL)": round(random.uniform(140.0, 290.0), 1) if random.random() > 0.08 else np.nan,
            "Blood Sugar (mg/dL)": round(random.uniform(70.0, 240.0), 1) if random.random() > 0.06 else np.nan,
            "Hemoglobin (g/dL)": round(random.uniform(11.5, 17.5), 1),
            "Lab Test Date": f"2023-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
            "Lab Result Status": random.choice(["Normal", "Borderline", "Elevated", "Critical"])
        })
    df_labs = pd.DataFrame(lab_records)

    # Table 4: medications (Prescriptions & Dosing)
    med_list = ["Metformin", "Lisinopril", "Atorvastatin", "Albuterol", "Omeprazole", "Levothyroxine", "Amlodipine"]
    med_records = []
    for pid in all_pids:
        med_records.append({
            "Patient ID #": pid,
            "Prescribed Medication": random.choice(med_list),
            "Daily Dosage (mg)": random.choice([10, 20, 25, 50, 100, 500, 850]),
            "Prescription Date": f"2023-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
            "Refill Count Remaining": random.randint(0, 5)
        })
    df_meds = pd.DataFrame(med_records)

    # Table 5: billing_claims (Insurance & Financials)
    providers = ["Blue Cross", "UnitedHealthcare", "Aetna", "Cigna", "Humana", "Medicare", "Medicaid"]
    bill_records = []
    for pid in all_pids:
        billed = round(random.uniform(450.0, 12500.0), 2)
        covered_pct = random.uniform(0.60, 0.95)
        covered = round(billed * covered_pct, 2)
        copay = round(billed - covered, 2)
        bill_records.append({
            "Patient ID #": pid,
            "Insurance Provider": random.choice(providers),
            "Total Billed ($)": f"${billed:,.2f}",
            "Insurance Covered ($)": f"${covered:,.2f}",
            "Patient Copay ($)": f"${copay:,.2f}",
            "Claim Status": random.choice(["Approved", "Approved", "Pending", "Under Review", "Paid"])
        })
    df_billing = pd.DataFrame(bill_records)

    secondary_tables = {
        "diagnoses": df_diagnoses,
        "lab_results": df_labs,
        "medications": df_meds,
        "billing_claims": df_billing
    }

    return primary_df, secondary_tables


# =====================================================================
# 2. FINANCE & BANKING DOMAIN (5 Interconnected Tables)
# =====================================================================
def generate_finance_dataset(n_rows: int = 520, seed: int = 42) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Generate Finance & Banking primary (~520 rows) and 4 secondary relational tables."""
    random.seed(seed)
    np.random.seed(seed)

    company_names = [
        "Acme Corp", "Global Tech", "Apex LLC", "Beta Inc", "Delta Ltd", "Zenith Financial",
        "Summit Capital", "Vanguard Solutions", "Pinnacle Group", "Horizon Logistics",
        "Quantum Energy", "Nova Retail", "Beacon Media", "Starlight Holdings", "Sterling Enterprises",
        "Atlas Partners", "Nexus Systems", "Omni Health", "Trident Marine", "Solaris Tech"
    ]
    sentinel_nulls = ["N/A", "None", "-", "--", "?", "missing", "unknown", ""]

    primary_records = []
    unique_accts = list(range(20001, 20001 + n_rows - 30))

    for i in range(n_rows):
        if i >= len(unique_accts):
            dup_idx = random.randint(0, 25)
            primary_records.append(dict(primary_records[dup_idx]))
            continue

        acct_no = unique_accts[i]
        c_name = random.choice(company_names)

        casing_choice = random.random()
        if casing_choice < 0.25:
            customer_name = f"  {c_name.lower()}  "
        elif casing_choice < 0.45:
            customer_name = c_name.upper()
        elif casing_choice < 0.55:
            customer_name = f" {c_name} "
        elif casing_choice < 0.60:
            customer_name = random.choice(sentinel_nulls[:3])
        else:
            customer_name = c_name

        # Monthly Income with $ and commas
        if random.random() < 0.10:
            income = random.choice(sentinel_nulls)
        elif random.random() < 0.04:
            income = None
        else:
            inc_val = round(random.uniform(3500.0, 28000.0), 2)
            income = f"${inc_val:,.2f}" if random.random() < 0.85 else str(inc_val)

        # Total Debt ($)
        if random.random() < 0.12:
            debt = random.choice(sentinel_nulls)
        elif random.random() < 0.04:
            debt = None
        else:
            debt_val = round(random.uniform(500.0, 18500.0), 2)
            debt = f"${debt_val:,.2f}" if random.random() < 0.85 else str(debt_val)

        # Credit Limit ($)
        limit = random.choice(sentinel_nulls) if random.random() < 0.08 else f"${random.choice([5000, 10000, 15000, 20000, 30000, 50000, 75000]):,.2f}"

        # Current Balance ($)
        balance = random.choice(sentinel_nulls) if random.random() < 0.09 else f"${round(random.uniform(0.0, 12000.0), 2):,.2f}"

        # Account Open Date
        year = random.choice([2018, 2019, 2020, 2021, 2022, 2023])
        month = random.randint(1, 12)
        day = random.randint(1, 28)
        if random.random() < 0.08:
            open_date = random.choice(sentinel_nulls)
        elif random.random() < 0.5:
            open_date = f"{year}-{month:02d}-{day:02d}"
        else:
            open_date = f"{month:02d}/{day:02d}/{year}"

        # Account Type
        acct_type = random.choice(sentinel_nulls) if random.random() < 0.07 else random.choice(["Checking", "CHECKING", "Savings", "SAVINGS", "Business", "Investment"])

        primary_records.append({
            "Account Number #": acct_no,
            " Customer Name ": customer_name,
            "Monthly Income ($)": income,
            "Total Debt ($)": debt,
            "Credit Limit ($)": limit,
            "Current Balance ($)": balance,
            "Account Open Date": open_date,
            "Account Type": acct_type
        })

    primary_df = pd.DataFrame(primary_records)
    all_accts = sorted(list(set(primary_df["Account Number #"].tolist())))

    # Table 2: credit_scores (Credit Scores & Bureau)
    agencies = ["Experian", "Equifax", "TransUnion"]
    sec_scores = []
    for aid in all_accts:
        score = random.randint(560, 840)
        sec_scores.append({
            "Account Number #": aid,
            "Credit Score": score,
            "Delinquency Flag": "Yes" if score < 620 else ("No" if score > 680 else random.choice(["Yes", "No"])),
            "Risk Category": "High Risk" if score < 620 else ("Prime" if score >= 750 else "Standard"),
            "Credit Rating Agency": random.choice(agencies)
        })
    df_scores = pd.DataFrame(sec_scores)

    # Table 3: recent_transactions (Account Activity)
    tx_categories = ["Payroll", "Vendor Payment", "Wire Transfer", "Equipment Purchase", "Software SaaS", "Utilities", "Dividend"]
    tx_channels = ["Online Banking", "Wire / ACH", "Mobile App", "Branch Office", "POS Debit"]
    sec_txs = []
    for aid in all_accts:
        tx_amt = round(random.uniform(25.0, 8500.0), 2)
        sec_txs.append({
            "Account Number #": aid,
            "Last Transaction Amount ($)": f"${tx_amt:,.2f}",
            "Transaction Category": random.choice(tx_categories),
            "Transaction Channel": random.choice(tx_channels),
            "Transaction Date": f"2023-{random.randint(1,12):02d}-{random.randint(1,28):02d}"
        })
    df_txs = pd.DataFrame(sec_txs)

    # Table 4: loan_products (Commercial / Personal Loans)
    loan_types = ["Working Capital", "Commercial Real Estate", "Equipment Financing", "Term Loan", "Line of Credit", "None"]
    sec_loans = []
    for aid in all_accts:
        l_type = random.choice(loan_types)
        principal = random.choice([25000, 50000, 100000, 250000, 500000]) if l_type != "None" else 0
        rate = round(random.uniform(4.5, 11.5), 2) if l_type != "None" else 0.0
        sec_loans.append({
            "Account Number #": aid,
            "Active Loan Type": l_type,
            "Principal Loan Amount ($)": f"${principal:,.2f}" if principal > 0 else "$0.00",
            "Interest Rate (%)": f"{rate}%" if rate > 0 else "0%",
            "Loan Term (Months)": random.choice([12, 24, 36, 60, 120]) if principal > 0 else 0,
            "Loan Status": "Active" if principal > 0 else "No Active Loan"
        })
    df_loans = pd.DataFrame(sec_loans)

    # Table 5: branch_advisors (Branch & Advisory Relationship)
    advisors = ["Sarah Jenkins", "Michael Chang", "David Miller", "Elena Rostova", "Marcus Vance", "Jennifer Wu"]
    regions = ["Northeast", "Midwest", "West Coast", "Southeast", "Southwest"]
    sec_branches = []
    for aid in all_accts:
        sec_branches.append({
            "Account Number #": aid,
            "Branch Code": f"BR-{random.randint(101, 140)}",
            "Financial Advisor": random.choice(advisors),
            "Branch Region": random.choice(regions),
            "Customer Priority Tier": random.choice(["Standard", "Gold", "Platinum", "Private Client"])
        })
    df_branches = pd.DataFrame(sec_branches)

    secondary_tables = {
        "credit_scores": df_scores,
        "recent_transactions": df_txs,
        "loan_products": df_loans,
        "branch_advisors": df_branches
    }

    return primary_df, secondary_tables


# =====================================================================
# 3. SPORTS ANALYTICS DOMAIN (5 Interconnected Tables)
# =====================================================================
def generate_sports_dataset(n_rows: int = 520, seed: int = 42) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Generate Sports Analytics primary (~520 rows) and 4 secondary relational tables."""
    random.seed(seed)
    np.random.seed(seed)

    player_first = [
        "Michael", "LeBron", "Stephen", "Kevin", "Giannis", "Luka", "Joel", "Nikola",
        "Jayson", "Devin", "Jimmy", "Damian", "Kawhi", "Paul", "Kyrie", "Anthony",
        "Donovan", "Trae", "Ja", "Zion", "Shai", "De'Aaron", "Bam", "Pascal"
    ]
    player_last = [
        "Jordan", "James", "Curry", "Durant", "Antetokounmpo", "Doncic", "Embiid", "Jokic",
        "Tatum", "Booker", "Butler", "Lillard", "Leonard", "George", "Irving", "Davis",
        "Mitchell", "Young", "Morant", "Williamson", "Gilgeous-Alexander", "Fox", "Adebayo", "Siakam"
    ]
    sentinel_nulls = ["N/A", "None", "-", "--", "?", "missing", "unknown", ""]

    primary_records = []
    unique_pids = list(range(5001, 5001 + n_rows - 30))

    for i in range(n_rows):
        if i >= len(unique_pids):
            dup_idx = random.randint(0, 25)
            primary_records.append(dict(primary_records[dup_idx]))
            continue

        pid = unique_pids[i]
        fname = random.choice(player_first)
        lname = random.choice(player_last)

        casing_choice = random.random()
        if casing_choice < 0.25:
            full_name = f"  {fname.lower()} {lname.lower()}  "
        elif casing_choice < 0.45:
            full_name = f"{fname.upper()} {lname.upper()}"
        elif casing_choice < 0.55:
            full_name = f" {fname} {lname} "
        elif casing_choice < 0.60:
            full_name = random.choice(sentinel_nulls[:3])
        else:
            full_name = f"{fname} {lname}"

        # Total Points
        points = random.choice(sentinel_nulls) if random.random() < 0.10 else (None if random.random() < 0.04 else str(random.randint(650, 2750)))

        # Minutes Played
        minutes = random.choice(sentinel_nulls) if random.random() < 0.10 else (None if random.random() < 0.04 else str(random.randint(950, 2950)))

        # Field Goals Made & Attempted
        fgm = random.choice(sentinel_nulls) if random.random() < 0.08 else str(random.randint(250, 980))
        fga = random.choice(sentinel_nulls) if random.random() < 0.08 else str(random.randint(600, 1950))
        games = random.choice(sentinel_nulls) if random.random() < 0.08 else str(random.randint(45, 82))

        # Draft Year
        year = random.choice([2014, 2016, 2018, 2019, 2020, 2021, 2022])
        draft_date = random.choice(sentinel_nulls) if random.random() < 0.08 else (f"{year}-06-25" if random.random() < 0.5 else str(year))

        # Position
        pos = random.choice(["PG", "pg", "SG", "sg", "SF", "sf", "PF", "pf", "C", "c", "None"])

        primary_records.append({
            "Player ID #": pid,
            " Player Full Name ": full_name,
            "Total Points": points,
            "Minutes Played": minutes,
            "Field Goals Made": fgm,
            "Field Goals Attempted": fga,
            "Games Played": games,
            "Draft Year": draft_date,
            "Position": pos
        })

    primary_df = pd.DataFrame(primary_records)
    all_pids = sorted(list(set(primary_df["Player ID #"].tolist())))
    teams = ["CHI", "LAL", "GSW", "PHX", "BOS", "MIA", "DAL", "MIL", "DEN", "NYK", "PHI"]

    # Table 2: player_salaries (Salaries & Contracts)
    sec_salaries = []
    for pid in all_pids:
        sal_val = random.choice([3500000, 8200000, 15000000, 28000000, 38000000, 48000000])
        contract_yrs = random.choice([1, 2, 3, 4, 5])
        sec_salaries.append({
            "Player ID #": pid,
            "Annual Salary ($)": f"${sal_val:,.2f}",
            "Team Code": random.choice(teams),
            "Contract Length (Yrs)": contract_yrs,
            "Guaranteed Amount ($)": f"${(sal_val * contract_yrs * 0.9):,.2f}"
        })
    df_salaries = pd.DataFrame(sec_salaries)

    # Table 3: advanced_metrics (Analytics PER, TS%, USG%, Win Shares)
    sec_metrics = []
    for pid in all_pids:
        sec_metrics.append({
            "Player ID #": pid,
            "Player Efficiency Rating (PER)": round(random.uniform(12.0, 31.5), 1),
            "True Shooting %": round(random.uniform(49.5, 68.2), 1),
            "Usage Rate %": round(random.uniform(18.0, 35.5), 1),
            "Win Shares": round(random.uniform(2.5, 14.8), 1)
        })
    df_metrics = pd.DataFrame(sec_metrics)

    # Table 4: shooting_splits (3PT, FT, Paint Points)
    sec_shooting = []
    for pid in all_pids:
        tpa = random.randint(50, 750)
        tpm = int(tpa * random.uniform(0.31, 0.42))
        sec_shooting.append({
            "Player ID #": pid,
            "3-Point Attempts": tpa,
            "3-Point Made": tpm,
            "Free Throw %": round(random.uniform(68.0, 92.5), 1),
            "Points In Paint": random.randint(200, 1100)
        })
    df_shooting = pd.DataFrame(sec_shooting)

    # Table 5: injury_tracking (Health & Availability)
    injury_statuses = ["Healthy / Active", "Day-to-Day", "Out (Ankle)", "Out (Knee)", "Questionable", "Cleared to Play"]
    sec_injuries = []
    for pid in all_pids:
        status = random.choice(injury_statuses)
        games_missed = random.randint(0, 22) if "Out" in status or "Day" in status else 0
        sec_injuries.append({
            "Player ID #": pid,
            "Injury Status": status,
            "Games Missed": games_missed,
            "Medical Clearance Date": f"2023-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
            "Return to Play Protocol": "Passed" if games_missed == 0 else "In Progress"
        })
    df_injuries = pd.DataFrame(sec_injuries)

    secondary_tables = {
        "player_salaries": df_salaries,
        "advanced_metrics": df_metrics,
        "shooting_splits": df_shooting,
        "injury_tracking": df_injuries
    }

    return primary_df, secondary_tables


# =====================================================================
# 4. E-COMMERCE & RETAIL DOMAIN (5 Interconnected Tables)
# =====================================================================
def generate_ecommerce_dataset(n_rows: int = 520, seed: int = 42) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Generate E-Commerce & Retail primary (~520 rows) and 4 secondary relational tables."""
    random.seed(seed)
    np.random.seed(seed)

    categories = ["Electronics", "Home & Kitchen", "Apparel", "Footwear", "Health & Beauty", "Sports & Outdoors"]
    sentinel_nulls = ["N/A", "None", "-", "--", "?", "missing", "unknown", ""]

    primary_records = []
    unique_orders = list(range(100001, 100001 + n_rows - 30))
    unique_customers = list(range(8001, 8001 + n_rows - 30))

    for i in range(n_rows):
        if i >= len(unique_orders):
            dup_idx = random.randint(0, 25)
            primary_records.append(dict(primary_records[dup_idx]))
            continue

        oid = unique_orders[i]
        cid = unique_customers[i]

        # Unit Price
        if random.random() < 0.10:
            price = random.choice(sentinel_nulls)
        elif random.random() < 0.04:
            price = None
        else:
            val = round(random.uniform(12.50, 850.0), 2)
            price = f"${val:,.2f}" if random.random() < 0.85 else str(val)

        qty = random.choice(sentinel_nulls) if random.random() < 0.08 else str(random.randint(1, 12))
        cat = random.choice(sentinel_nulls) if random.random() < 0.08 else random.choice(categories)

        # Order Date
        year = random.choice([2022, 2023, 2024])
        month = random.randint(1, 12)
        day = random.randint(1, 28)
        if random.random() < 0.08:
            ord_date = random.choice(sentinel_nulls)
        elif random.random() < 0.5:
            ord_date = f"{year}-{month:02d}-{day:02d}"
        else:
            ord_date = f"{month:02d}/{day:02d}/{year}"

        status = random.choice(["PAID", "paid", "PENDING", "pending", "REFUNDED", "N/A"])

        primary_records.append({
            "Order ID #": oid,
            "Customer ID #": cid,
            "Product Category": cat,
            "Unit Price ($)": price,
            "Quantity Purchased": qty,
            "Order Date": ord_date,
            "Payment Status": status
        })

    primary_df = pd.DataFrame(primary_records)
    all_oids = sorted(list(set(primary_df["Order ID #"].tolist())))
    all_cids = sorted(list(set(primary_df["Customer ID #"].tolist())))

    # Table 2: customer_profiles (Customer Details)
    c_first = ["Alex", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Sam", "Cameron", "Jamie", "Avery"]
    c_last = ["Vance", "Sterling", "Holloway", "Cross", "Bishop", "Mercer", "Sinclair", "Hayward", "Rhodes", "Monroe"]
    states = ["CA", "NY", "TX", "FL", "IL", "PA", "OH", "WA", "NC", "VA", "MA", "CO"]
    sec_customers = []
    for cid in all_cids:
        cf = random.choice(c_first)
        cl = random.choice(c_last)
        sec_customers.append({
            "Customer ID #": cid,
            "Customer Full Name": f"{cf} {cl}",
            "Customer Email": f"{cf.lower()}.{cl.lower()}{cid}@example.com",
            "Customer State": random.choice(states),
            "Registration Date": f"2021-{random.randint(1,12):02d}-{random.randint(1,28):02d}"
        })
    df_customers = pd.DataFrame(sec_customers)

    # Table 3: customer_loyalty (Rewards & Tiers)
    sec_loyalty = []
    for cid in all_cids:
        sec_loyalty.append({
            "Customer ID #": cid,
            "Loyalty Tier": random.choice(["Bronze", "Silver", "Gold", "Platinum", "VIP"]),
            "Lifetime Spend ($)": f"${random.randint(250, 16000):,.2f}",
            "Reward Points Balance": random.randint(50, 8500),
            "Member Since Year": random.choice([2019, 2020, 2021, 2022, 2023])
        })
    df_loyalty = pd.DataFrame(sec_loyalty)

    # Table 4: order_shipping (Shipping Logistics)
    carriers = ["FedEx", "UPS", "DHL Express", "USPS Priority", "Amazon Logistics"]
    speeds = ["Standard (3-5 Days)", "Next Day Air", "2-Day Express", "Economy Ground"]
    ship_statuses = ["Delivered", "In Transit", "Out for Delivery", "Delayed", "Returned"]
    sec_shipping = []
    for oid in all_oids:
        sec_shipping.append({
            "Order ID #": oid,
            "Shipping Carrier": random.choice(carriers),
            "Shipping Speed": random.choice(speeds),
            "Delivery Status": random.choice(ship_statuses),
            "Shipping Cost ($)": f"${round(random.uniform(4.99, 24.99), 2):.2f}"
        })
    df_shipping = pd.DataFrame(sec_shipping)

    # Table 5: product_inventory (Inventory & Sourcing)
    sec_inventory = []
    for oid in all_oids:
        sku_num = random.randint(101, 250)
        sec_inventory.append({
            "Order ID #": oid,
            "Product SKU": f"SKU-{sku_num:04d}",
            "Warehouse Location": random.choice(["WH-East (NJ)", "WH-West (CA)", "WH-Central (TX)", "WH-North (IL)"]),
            "Inventory In Stock": random.randint(10, 850),
            "Discount Applied (%)": f"{random.choice([0, 5, 10, 15, 20, 25])}%"
        })
    df_inventory = pd.DataFrame(sec_inventory)

    secondary_tables = {
        "customer_profiles": df_customers,
        "customer_loyalty": df_loyalty,
        "order_shipping": df_shipping,
        "product_inventory": df_inventory
    }

    return primary_df, secondary_tables


# =====================================================================
# Master Selector & CSV File Updater
# =====================================================================
def get_domain_demo_data(domain: str, n_rows: int = 520) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Master selector for domain datasets with 500+ rows and 4-5 joinable tables."""
    if domain == "Healthcare":
        return generate_healthcare_dataset(n_rows=n_rows)
    elif domain in ("Finance & Banking", "Finance"):
        return generate_finance_dataset(n_rows=n_rows)
    elif domain in ("Sports Analytics", "Sports"):
        return generate_sports_dataset(n_rows=n_rows)
    elif domain in ("E-Commerce & Retail", "Retail", "E-Commerce"):
        return generate_ecommerce_dataset(n_rows=n_rows)
    else:
        return generate_healthcare_dataset(n_rows=n_rows)


def update_sample_csv_file(target_path: str = "data/sample_dirty_data.csv", n_rows: int = 520):
    """Regenerate data/sample_dirty_data.csv with 500+ messy rows."""
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    df, _ = generate_healthcare_dataset(n_rows=n_rows)
    df.to_csv(target_path, index=False)
