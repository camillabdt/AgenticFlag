from pathlib import Path

from dataset_loader import load_prompt_injection_dataset

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

SAMPLE_SIZE = 300
RANDOM_SEED = 42

df = load_prompt_injection_dataset(
    sample_size=SAMPLE_SIZE,
    random_seed=RANDOM_SEED,
)

df.to_csv(OUTPUT_DIR / "fixed_sample.csv", index=False)

print("Fixed sample saved to outputs/fixed_sample.csv")
print("\nLabel distribution:")
print(df["gold_label"].value_counts())
print("\nFirst rows:")
print(df.head())
