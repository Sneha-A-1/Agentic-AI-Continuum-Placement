# data/

Place the two Azure LLM inference trace files here (they are not redistributed in this repository):

- `AzureLLMInferenceTrace_conv.csv` (19,366 rows, SHA-256 `2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8`)
- `AzureLLMInferenceTrace_code.csv` (8,819 rows, SHA-256 `54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6`)

Source: Azure Public Dataset, https://github.com/Azure/AzurePublicDataset (accessed 1 Dec 2026).
`python scripts/download_inputs.py` downloads and hash-checks them.
