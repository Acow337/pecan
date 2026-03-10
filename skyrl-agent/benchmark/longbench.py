from datasets import load_dataset

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("zai-org/LongBench-v2")
data = ds["train"].filter(lambda x: x["sub_domain"] == "Code repo QA")
data_remove=data.remove_columns(["context"])
print(data.column_names)
print(data.features)

domains = sorted(set(data_remove["domain"]))
sub_domains = sorted(set(data_remove["sub_domain"]))

print("domain values:", domains)
print("sub_domain values:", sub_domains)

#print(data[0])
#print(data.column_names)

for i in range(0,len(data_remove)):
    print(data_remove[i])
print(data_remove[1])




