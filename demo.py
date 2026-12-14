from transformers import pipeline

MODEL_PATH = "./Hygielia_1.0"

classifer = pipeline("text-classification",
					model = MODEL_PATH,
					tokenizer = MODEL_PATH,
					truncation = True,
					man_length = 256)

print("Hygielia Game Chat Toxicity Detection Demo")


print("Type \"cs450 test done\" to exit")

while True:

	text = input("Enter message: ").strip()

	if text.lower() == "cs450 test done":
		print("Closing Hygielia Demo.")
		break


	if not text:
		continue

	result = classifer(text)[0]
	label = result["label"]
	confidence = result["score"]

	print(f"Classification: {label}")
	print(f"Confidence: {confidence}") 


