# Virchow2 model weights

`model.safetensors` (2.5 GB) is over GitHub's 2 GB per-file limit, so it is stored as 3 parts.
Rebuild it inside this folder after cloning:

**Windows (Command Prompt):**
```
copy /b model.safetensors.part1+model.safetensors.part2+model.safetensors.part3 model.safetensors
```

**Linux / macOS:**
```
cat model.safetensors.part* > model.safetensors
```

SHA256 of the rebuilt file: `8d6cea947eb2418c3b0dff48cfb9b238e47744ab0dfca21b2b0637b140769b4b`

Virchow2 is by Paige (https://huggingface.co/paige-ai/Virchow2); see its license there.
