import hashlib
import json
from pathlib import Path
from collections import defaultdict

dataset = Path("../POP909-CL-Dataset/POP909_chord_annotated")
split_path = Path("artifacts/neural-v2/dataset_split.json")

splits = json.loads(split_path.read_text(encoding="utf-8"))

hash_groups = defaultdict(list)

for split_name in ("train", "validation", "test"):
    for filename in splits[split_name]:
        path = dataset / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        digest = hashlib.sha256(path.read_bytes()).hexdigest()

        hash_groups[digest].append({
            "file": filename,
            "split": split_name,
        })

duplicates = [
    group for group in hash_groups.values()
    if len(group) > 1
]

cross_split_duplicates = [
    group for group in duplicates
    if len({item["split"] for item in group}) > 1
]

report = {
    "total_files": sum(len(files) for files in splits.values()),
    "unique_file_hashes": len(hash_groups),
    "duplicate_groups": len(duplicates),
    "cross_split_duplicate_groups": len(cross_split_duplicates),
    "duplicates": duplicates,
    "cross_split_duplicates": cross_split_duplicates,
}

output = Path("../neural_artifacts/duplicate_audit.json")
output.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print(json.dumps(report, indent=2))
print("Audit saved:", output)
