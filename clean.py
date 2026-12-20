## 1. Load

import pandas as pd
import numpy as np

RAW_FILE = r'C:/Users/windows/Downloads/workora project/workora-data-analytics-task-1/workora-data-analytics-task-1/zephyrlink_task/zephyrlink_customers_raw.csv'
CLEAN_FILE = r'C:/Users/windows/Downloads/workora project/workora-data-analytics-task-1/workora-data-analytics-task-1/zephyrlink_task/zephyrlink_customers_raw.csv'
END = pd.Timestamp('2026-11-30')

raw = pd.read_csv(RAW_FILE, dtype=str, keep_default_na=False)
df = raw.copy()
print(df.shape)          # (4038, 18)

pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 30)
for col in df.columns:
    s = df[col]
    print(repr(col), '| blank:', (s.str.strip() == '').sum(), '| distinct:', s.nunique())
    
## 2. Rename + strip
NEW_NAMES = {
    'Customer ID': 'CustomerID', 'signup_date': 'SignupDate', 'City ': 'City', 'STATE': 'State',
    'gender': 'Gender', 'Age Band': 'AgeBand', 'plan': 'Plan', 'Contract Type': 'ContractType',
    'payment_method': 'PaymentMethod', 'Paperless Billing': 'PaperlessBilling',
    'Monthly Charges': 'MonthlyChargeINR', 'TotalCharges': 'TotalChargesINR',
    'tenure (months)': 'TenureMonths', 'Support Tickets (90d)': 'SupportTickets90d',
    'Avg Monthly Data GB': 'AvgMonthlyDataGB', 'Streaming Add-on': 'StreamingAddOn',
    'Churn': 'Churned', 'Churn Date': 'ChurnDate',
}
df = df.rename(columns=NEW_NAMES)
for col in df.columns:
    print(col, (df[col] != df[col].str.strip()).sum()) if (df[col] != df[col].str.strip()).any() else None
for col in df.columns:
    df[col] = df[col].str.strip()
df['CleaningNotes'] = ''

def note(mask, text):
    old = df.loc[mask, 'CleaningNotes']
    df.loc[mask, 'CleaningNotes'] = np.where(old == '', text, old + '; ' + text)
    
## 3. ContractType
print(df['ContractType'].value_counts())
CONTRACT = {
    'month-to-month': 'Month-to-month', 'month to month': 'Month-to-month', 'monthly': 'Month-to-month',
    'one year': 'One year', '1 year': 'One year',
    'two year': 'Two year', '2 yr': 'Two year',
}
df['ContractType'] = df['ContractType'].str.lower().map(CONTRACT)
print(df['ContractType'].value_counts(dropna=False))

## 4. Exact duplicates
n_raw = len(df)
cols = df.columns.drop('CleaningNotes')
n_exact = df.duplicated(subset=cols).sum()
df = df[~df.duplicated(subset=cols)].copy()
print('removed', n_exact, '| rows left', len(df))

## 5. Dates
FORMATS = ['%Y-%m-%d', '%d/%m/%Y', '%b %d, %Y', '%d-%m-%Y']
def parse_date(text):
    if isinstance(text, pd.Timestamp):
        return text
    text = str(text).strip()
    if text == '':
        return pd.NaT
    for fmt in FORMATS:
        try:
            return pd.to_datetime(text, format=fmt)
        except ValueError:
            pass
    return pd.NaT

for col in ['SignupDate', 'ChurnDate']:
    parsed = df[col].apply(parse_date)
    failed = parsed.isna() & (df[col].astype(str).str.strip() != '')
    print(col, 'not parsed:', failed.sum())
    df[col] = parsed
print('ChurnDate before SignupDate:', (df['ChurnDate'] < df['SignupDate']).sum())
print(df['SignupDate'].min(), df['SignupDate'].max())

## 6. Money
def to_rupees(series):
    text = (series.astype(str).str.replace('Rs.', '', regex=False)
                  .str.replace('INR', '', regex=False).str.strip())
    return pd.to_numeric(text, errors='coerce')

print('Rs:', df['MonthlyChargeINR'].str.contains('Rs.', regex=False).sum(),
      '| INR:', df['MonthlyChargeINR'].str.contains('INR', regex=False).sum(),
      '| NA:', (df['TotalChargesINR'] == 'NA').sum())
df['MonthlyChargeINR'] = to_rupees(df['MonthlyChargeINR'])
df['TotalChargesINR'] = to_rupees(df['TotalChargesINR'])
print(df[['MonthlyChargeINR', 'TotalChargesINR']].describe().round(0))

## 7. Text columns
YES_NO = {'Yes': 'Yes', 'No': 'No', 'Y': 'Yes', 'N': 'No', '1': 'Yes', '0': 'No'}
for col in ['Churned', 'StreamingAddOn', 'PaperlessBilling']:
    df[col] = df[col].map(YES_NO)
    print(col, df[col].value_counts(dropna=False).to_dict())

CITY = {'Bangalore': 'Bengaluru', 'Gurgaon': 'Gurugram', 'Calcutta': 'Kolkata', 'Cochin': 'Kochi',
        'Mangalore': 'Mangaluru', 'Mysore': 'Mysuru', 'Trivandrum': 'Thiruvananthapuram',
        'Vizag': 'Visakhapatnam'}
df['City'] = df['City'].str.title().replace(CITY)

STATE = {'MH': 'Maharashtra', 'GJ': 'Gujarat', 'KA': 'Karnataka', 'UP': 'Uttar Pradesh',
         'TN': 'Tamil Nadu', 'DL': 'Delhi', 'WB': 'West Bengal', 'TS': 'Telangana',
         'KL': 'Kerala', 'HR': 'Haryana'}
df['State'] = df['State'].replace(STATE)

PAYMENT = {'upi autopay': 'UPI AutoPay', 'credit card': 'Credit card', 'net banking': 'Net banking',
           'netbanking': 'Net banking', 'cash': 'Cash at store', 'cash at store': 'Cash at store'}
df['PaymentMethod'] = df['PaymentMethod'].str.lower().map(PAYMENT)

df['Gender'] = df['Gender'].replace({'F': 'Female', 'M': 'Male'}).replace('', np.nan)
df['AgeBand'] = df['AgeBand'].replace('', np.nan)

for col in ['City', 'State', 'Gender', 'PaymentMethod']:
    print(col, df[col].nunique(dropna=False), sorted(df[col].dropna().unique()))
print(df.groupby('City')['State'].nunique().max())

## 8. Range / logic fixes
for col in ['TenureMonths', 'SupportTickets90d', 'AvgMonthlyDataGB']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Tenure: whole months from SignupDate to ChurnDate (or to 30 Nov 2026)
start, last = df['SignupDate'], df['ChurnDate'].fillna(END)
whole_months = ((last.dt.year - start.dt.year) * 12 + (last.dt.month - start.dt.month)
                - (last.dt.day < start.dt.day).astype(int))
good = df['TenureMonths'].between(0, 47)
print('rule fits good rows:', (whole_months[good] == df.loc[good, 'TenureMonths']).mean())   # 1.0
fix = ~good
note(fix, 'TenureMonths impossible, recomputed from dates')
df.loc[fix, 'TenureMonths'] = whole_months[fix]
print('tenure fixed:', fix.sum())     # 5

PRICE = {'Basic 40': 499, 'Standard 100': 699, 'Standard 150 + OTT': 899,
         'Premium 300': 1099, 'Premium 500 + OTT': 1399, 'Ultra 1 Gbps': 1999}
def possible_charges(row):
    extra = 149 if row['StreamingAddOn'] == 'Yes' and 'OTT' not in row['Plan'] else 0
    offs = [0] if row['ContractType'] == 'Month-to-month' else [0, 50, 100]
    return sorted(PRICE[row['Plan']] - off + extra for off in offs)

# Charge 100x too big
too_big = df['MonthlyChargeINR'] > 2148
ok_100 = too_big & df.apply(lambda r: (r['MonthlyChargeINR'] / 100) in possible_charges(r), axis=1)
print('too big:', too_big.sum(), '| divisible by 100:', ok_100.sum())    # 4, 4
note(ok_100, 'MonthlyChargeINR was 100x too big, divided by 100')
df.loc[ok_100, 'MonthlyChargeINR'] /= 100

# 9999 GB placeholder
bad_gb = df['AvgMonthlyDataGB'] > 1400
print('bad GB:', bad_gb.sum())       # 3
note(bad_gb, 'AvgMonthlyDataGB 9999 placeholder, set blank')
df.loc[bad_gb, 'AvgMonthlyDataGB'] = np.nan

# Churned Yes but no ChurnDate
conflict = (df['Churned'] == 'Yes') & df['ChurnDate'].isna()
print(df.loc[conflict, ['CustomerID', 'SignupDate', 'TenureMonths']])
note(conflict, 'Churned was Yes with no ChurnDate; tenure runs to export date, set to No')
df.loc[conflict, 'Churned'] = 'No'

## 9. Repeated CustomerIDs
repeated = df[df['CustomerID'].duplicated(keep=False)]
drop_idx = []
for cid, g in repeated.groupby('CustomerID'):
    differs = [c for c in g.columns if c != 'CleaningNotes' and g[c].nunique(dropna=False) > 1]
    def fits(r):
        undiscounted = possible_charges({**r.to_dict(), 'ContractType': 'Month-to-month'})[0]
        discounted = r['MonthlyChargeINR'] < undiscounted
        return (r['ContractType'] != 'Month-to-month') if discounted else True
    ok = g[g.apply(fits, axis=1)]
    keep = ok.index[0] if len(ok) else g.index[0]
    drop_idx += [i for i in g.index if i != keep]
    print(cid, differs, '-> kept', g.loc[keep, 'ContractType'])
df = df.drop(index=drop_idx)
print(len(df), df['CustomerID'].is_unique)

## 10. Missing values
# a) New customers (tenure 0): nothing billed
not_billed = df['TenureMonths'].eq(0) & df['TotalChargesINR'].isna()
print('total -> 0:', not_billed.sum())        # 279
df.loc[not_billed, 'TotalChargesINR'] = 0
print('NA totals left blank:', df['TotalChargesINR'].isna().sum())   # 12

# b) Missing monthly charge, estimate from total / tenure
def charge_from_total(row):
    options = possible_charges(row)
    estimate = row['TotalChargesINR'] / row['TenureMonths']
    return next((p for p in options if p >= estimate - 0.5), options[-1])

usable = df['TotalChargesINR'].notna() & df['TenureMonths'].gt(0)
known = usable & df['MonthlyChargeINR'].notna()
test = df[known].apply(charge_from_total, axis=1)
print('rule accuracy:', (test == df.loc[known, 'MonthlyChargeINR']).mean())   # ~0.9967

gap = usable & df['MonthlyChargeINR'].isna()
df.loc[gap, 'MonthlyChargeINR'] = df[gap].apply(charge_from_total, axis=1)
df['MonthlyChargeFilled'] = np.where(gap, 'Yes', 'No')

# c) New month-to-month customers: price list is certain
new_c = df['MonthlyChargeINR'].isna() & df['TenureMonths'].eq(0)
mtm = new_c & df['ContractType'].eq('Month-to-month')
df.loc[mtm, 'MonthlyChargeINR'] = df[mtm].apply(lambda r: possible_charges(r)[0], axis=1)
df.loc[mtm, 'MonthlyChargeFilled'] = 'Yes'
note(gap | mtm, 'MonthlyChargeINR was blank, filled from price list / total')
print('filled:', (gap | mtm).sum(), '| still blank:', df['MonthlyChargeINR'].isna().sum())  # 23, 2

# Gender, AgeBand, SupportTickets: stay blank (guessing invents facts)
print(df.isna().sum()[df.isna().sum() > 0])

## 11. Checks
ratio = df['TotalChargesINR'] / (df['MonthlyChargeINR'] * df['TenureMonths'])
u = df['TenureMonths'].gt(0) & ratio.notna()
print('unique ID:', df['CustomerID'].is_unique)
print('churn/date match:', ((df['Churned'] == 'Yes') == df['ChurnDate'].notna()).all())
print('monthly range ok:', df['MonthlyChargeINR'].dropna().between(399, 2148).all())
print('tenure range ok:', df['TenureMonths'].between(0, 47).all())
print('ratio 0.97-1.00:', ratio[u].between(0.97, 1.0001).sum(), 'of', u.sum())

## 12. Save
final_cols = ['CustomerID','SignupDate','City','State','Gender','AgeBand','Plan','ContractType',
              'PaymentMethod','PaperlessBilling','MonthlyChargeINR','TotalChargesINR','TenureMonths',
              'SupportTickets90d','AvgMonthlyDataGB','StreamingAddOn','Churned','ChurnDate',
              'MonthlyChargeFilled','CleaningNotes']
out = df[final_cols].sort_values('CustomerID').copy()
for c in ['SignupDate', 'ChurnDate']:
    out[c] = out[c].dt.strftime('%Y-%m-%d')
out['TenureMonths'] = out['TenureMonths'].astype('Int64')
out['SupportTickets90d'] = out['SupportTickets90d'].astype('Int64')
out.to_csv(CLEAN_FILE, index=False)
check = pd.read_csv(CLEAN_FILE)
print(check.shape, check['CustomerID'].is_unique)

