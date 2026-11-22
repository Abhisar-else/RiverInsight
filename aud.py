import pandas as pd

path = "data/raw/usa_wqp/wqp_results.csv"
df = pd.read_csv(path, low_memory=False)

print("\nDATASET SHAPE")
print(df.shape)

print("\nIMPORTANT COLUMNS")
keywords = [
    "monitoringlocation",
    "activitystartdate",
    "characteristicname",
    "resultmeasure",
    "resultunit",
    "method",
    "fraction",
    "speciation",
    "sample",
]

selected = [
    col for col in df.columns
    if any(word in col.lower() for word in keywords)
]

for col in selected:
    print(col)

print("\nOBSERVATION COUNTS")
if "CharacteristicName" in df.columns:
    print(df["CharacteristicName"].value_counts(dropna=False))

print("\nPARAMETER, UNIT AND FRACTION DETAILS")
for col in [
    "CharacteristicName",
    "ResultMeasureValue",
    "ResultMeasure/MeasureUnitCode",
    "ResultSampleFractionText",
    "ResultAnalyticalMethod/MethodIdentifier",
    "MonitoringLocationIdentifier",
]:
    if col in df.columns:
        print(f"\n{col}:")
        print(df[col].value_counts(dropna=False).head(20))

print("\nFIRST 5 OBSERVATIONS")
print(df[selected].head().to_string(index=False))