
from prediction import predict_disaster_category

sample_tweet = (
    "Heavy rainfall has caused severe flooding. "
    "Several families need urgent food and shelter."
)

result = predict_disaster_category(
    sample_tweet,
    embedding_type="CBOW"
)

print("\nWORD2VEC PREDICTION TEST")
print("=" * 50)

for key, value in result.items():
    print(f"{key}: {value}")
