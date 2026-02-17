from ucimlrepo import fetch_ucirepo 

# Fetch the water treatment plant dataset
water_treatment_plant = fetch_ucirepo(id=106) 

# Get the data as pandas dataframes
X = water_treatment_plant.data.features  # Input features (sensor measurements)
y = water_treatment_plant.data.targets   # Target variables (what you're predicting)

# Check the shape and first few rows
print("Features shape:", X.shape)
print("Targets shape:", y.shape)
print("\nFirst few rows of features:")
print(X.head())
print("\nFirst few rows of targets:")
print(y.head())

# Get metadata and variable information
print("\nDataset metadata:")
print(water_treatment_plant.metadata)

print("\nVariable information:")
print(water_treatment_plant.variables)