# Examples

Each script runs on a CPU in about a minute or less, with made-up data:

```bash
pip install -e .
python examples/01_train_classifier.py
```

| Script | What it shows |
| --- | --- |
| `01_train_classifier.py` | A complete run with `fit`: data, augmentation, early stopping, testing, continuing, and `load_run`. **Start here.** |
| `02_own_loss.py` | A new loss as a task with one method, a metric over some of the images, and its own prediction. |
| `03_pretrain_then_finetune.py` | Pretraining without labels with DINO, then a classifier that starts from the pretrained backbone. |
| `04_astronomy_multiband.py` | Five-band images with a high dynamic range, and your own transform (an asinh stretch). |
| `05_custom_backbone.py` | A new backbone in several sizes, used with existing necks and heads. |
| `06_object_detection.py` | Faster R-CNN on images of different sizes, up to the final boxes. |
| `07_detr.py` | DETR for points and for boxes, its three kinds of query, and queries at known positions. |
| `08_multi_gpu.py` | The same script on one or several GPUs: `torchrun --nproc_per_node=2 examples/08_multi_gpu.py`. |

The [guide](../docs/guide.md) explains the same topics in short snippets.
