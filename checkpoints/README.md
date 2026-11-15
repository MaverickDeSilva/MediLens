# checkpoints/

Trained model weights are written here by the training scripts and are **never committed**.
The app looks for these paths automatically (override in `~/.medilens/settings.json`):

```
checkpoints/tokenizer.json
checkpoints/text/sft/best.pt
checkpoints/ocr/best.pt
checkpoints/xray/best.pt
```
