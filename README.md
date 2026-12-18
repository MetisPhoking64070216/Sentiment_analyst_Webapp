# Sentiment Analysis CSV — Render deployment

This package deploys the supplied Streamlit CSV sentiment app using the same Hugging Face model:
`firstmetis/Wisesight_finetune`.

## Deploy
1. Create a **private or public** GitHub repository and upload all files in this folder.
2. In Render, choose **New + → Blueprint** and connect the repository, or create a Docker Web Service.
3. Keep the service plan as `free` for a build/compatibility test.
4. Deploy and inspect the build/runtime logs.

## Important Free-plan limitation
Render Free Web Services have limited RAM/CPU, sleep when idle, and do not provide persistent disks. PyTorch + Transformers + this model may exceed the available 512 MB RAM. The model cache is placed in `/tmp`, so it may need to download again after an instance restart or redeploy. A successful image build does not guarantee the model can load or analyze a CSV on Free.

This deployment uses CPU-only PyTorch and limits CPU threads and inference batch choices to 1/2/4 to reduce resource use. It does **not** change the model name, label mapping, preprocessing, confidence-score calculation, or sentiment classification approach. Batch size changes throughput/memory, not the intended classification logic; numerical results should still be validated against the original app on a sample CSV.

## Local test
Requires Docker:

```bash
docker build -t sentiment-analysis .
docker run --rm -p 10000:10000 sentiment-analysis
```

Open http://localhost:10000.
