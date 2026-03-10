from datasets import load_dataset,concatenate_datasets

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("ai-hyz/MemoryAgentBench")

splits = [
    "Accurate_Retrieval",
    "Test_Time_Learning",
    "Long_Range_Understanding",
]

data1 = ds["Accurate_Retrieval"]
data2 = ds["Test_Time_Learning"]
data3 = ds["Long_Range_Understanding"]
# data4 = ds["Conflict_Resolution"]

# ['context', 'questions', 'answers', 'metadata']

print(data1.column_names)

datasets_with_domain = []
for s in splits:
    d = ds[s].add_column("domain", [s] * len(ds[s]))
    datasets_with_domain.append(d)

data = concatenate_datasets(datasets_with_domain)

count = 0
res = 0

for i, ex in enumerate(data):
    context = ex["context"]          # str
    questions = ex["questions"]      # list
    answers = ex["answers"]          # list
    metadata = ex.get("metadata")    # dict/any
    domain = ex.get("domain")
    qa_pari_ids = metadata.get("qa_pair_ids")
    print()

    #print(f"\n===== sample {i} =====")
    #print("context:", context[:200], "..." if len(context) > 200 else "")

    # 逐个问题-答案配对
    for j, (q, a) in enumerate(zip(questions, answers)):
        count = count + 1

        # 每 20 个挑一个（20, 40, 60, ...）
        if count % 10 != 0:
            continue
        #print(f"[{j}] Q: {q}")
        #print(f"    A: {a}")
        print(f"    id: {qa_pari_ids[j]} res: {res}")
        #print(f"    domain: {domain}")
        res += 1

print("count: ",count)
print("res: ",res)
    # 如果你还想看 metadata
    # print("metadata:", metadata)